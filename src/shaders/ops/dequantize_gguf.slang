module dequantize_gguf;

__exported import core.dtype;
__exported import helpers.word_io;
import core.indexing;

// A weight in one of GGUF's block formats -> its values. A block holds 32 or 256 codes of 2 to 8 bits and its scales:
//
//     value = scale * code - low
//
// The K formats give every 16 or 32 codes a scale of their own, a small integer times the block's float16 one, and
// some a `low` in the same way. Each product here fits a float32 exactly, so a value rounds once in the subtraction
// and once more in the conversion to Dst.
//
// A thread unpacks 16 neighbouring codes. They always lie in 16 neighbouring bytes, at the same bits of each byte.

[[vk::constant_id(0)]] public const uint FORMAT = 12; // ggml's number for the type

static const uint Q4_0 = 2;
static const uint Q4_1 = 3;
static const uint Q8_0 = 8;
static const uint Q2_K = 10;
static const uint Q4_K = 12;
static const uint Q5_K = 13;
static const uint Q6_K = 14;

public struct DequantizeGgufPushConstants
{
    public uint64_t blocks;
    public uint64_t out;
    public uint numel; // of out, a multiple of block_values
    public uint block_values; // 32 or 256
    public uint block_bytes;
}

static const uint THREADS = 64;
static const uint CODES = 16; // per thread

float halfAt(uint4 bytes, uint k)
{
    uint bits = (bytes[k >> 2] >> ((k & 2) * 8)) & 0xFFFF;
    return Float16Codec.decode(bits);
}

[shader("compute")]
[numthreads(THREADS, 1, 1)]
void dequantize_gguf_main<Dst : IFloatBits>(
    uint3 li : SV_GroupThreadID,
    uint3 wg : SV_GroupID,
    uniform DequantizeGgufPushConstants pcs)
{
    // blocks hold a multiple of 16 codes, so a thread's codes share a block and are all inside the weight or all past its end
    uint first = (flat_group(wg) * THREADS + li.x) * CODES;
    if (first >= pcs.numel) return;

    uint place = first % pcs.block_values;
    uint64_t block = pcs.blocks + uint64_t(first / pcs.block_values) * pcs.block_bytes;

    uint4 codes;         // a code's low bits, and where they start in its byte
    uint shift = 0;
    uint mask = 15;
    uint4 high = 0;      // the bits above those, if the format keeps them apart
    uint high_shift = 0;
    uint high_mask = 0;
    int zero = 0;        // what's subtracted from a code
    float scale;
    float low = 0;

    if (FORMAT == Q4_0 || FORMAT == Q4_1)
    {
        uint4 head = load16(block);
        scale = halfAt(head, 0);
        if (FORMAT == Q4_1) low = -halfAt(head, 2);
        else zero = 8;
        codes = load16(block + (FORMAT == Q4_1 ? 4 : 2));
        shift = place / 16 * 4;
    }
    else if (FORMAT == Q8_0)
    {
        scale = halfAt(load16(block), 0);
        codes = load16(block + 2 + place) ^ 0x80808080u; // int8, moved into 0..255
        mask = 255;
        zero = 128;
    }
    else if (FORMAT == Q4_K || FORMAT == Q5_K)
    {
        // eight 6-bit scales and eight 6-bit lows, one per 32 codes: the first four of each keep their bits in the
        // low end of a byte, the last four are split between the top of those bytes and a third group of bytes
        uint4 head = load16(block);
        uint part = place / 32;
        uint a = byteOf(head, 4 + part % 4);
        uint b = byteOf(head, 8 + part % 4);
        uint split = byteOf(head, 12 + part % 4);
        scale = halfAt(head, 0) * float(part < 4 ? a & 63 : (split & 15) | ((a >> 2) & 48));
        low = halfAt(head, 2) * float(part < 4 ? b & 63 : (split >> 4) | ((b >> 2) & 48));

        codes = load16(block + (FORMAT == Q5_K ? 48 : 16) + place / 64 * 32 + place % 32);
        shift = part % 2 * 4;
        if (FORMAT == Q5_K)
        {
            high = load16(block + 16 + place % 32);
            high_shift = part;
            high_mask = 1;
        }
    }
    else if (FORMAT == Q6_K)
    {
        // the scales are the last 18 bytes: 16 of int8 and the float16 one
        uint small = byteOf(load16(block + 192), place / 16);
        scale = halfAt(load16(block + 194), 14) * float(int(small << 24) >> 24);

        codes = load16(block + place / 128 * 64 + place % 64);
        shift = place / 64 % 2 * 4;
        high = load16(block + 128 + place / 128 * 32 + place % 32);
        high_shift = place / 32 % 4 * 2;
        high_mask = 3;
        zero = 32;
    }
    else // Q2_K
    {
        uint small = byteOf(load16(block), place / 16);
        uint4 tail = load16(block + 68);
        scale = halfAt(tail, 12) * float(small & 15);
        low = halfAt(tail, 14) * float(small >> 4);
        codes = load16(block + 16 + place / 128 * 32 + place % 32);
        shift = place / 32 % 4 * 2;
        mask = 3;
    }

    float values[CODES];
    [ForceUnroll] for (uint k = 0; k < CODES; k++)
    {
        uint code = (byteOf(codes, k) >> shift) & mask;
        code |= ((byteOf(high, k) >> high_shift) & high_mask) << 4;
        values[k] = scale * float(int(code) - zero) - low;
    }
    storeFloats16<Dst>(pcs.out, first, values);
}
