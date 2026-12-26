module dequantize_hadamard;

__exported import core.dtype;
import core.indexing;

// int8 codes [N, K] of a weight that was rotated before it was quantized ("ConvRot") -> the weight:
// (codes @ H) * scale, where H rotates each run of GROUP codes along K by the regular Hadamard matrix
//
//     h4 x h4 x ... / sqrt(GROUP),  h4 = [1 1 1 -1;  1 1 -1 1;  1 -1 1 1;  -1 1 1 1]
//
// H is symmetric and its own inverse. As a Kronecker product it splits into one hadamard4 per base-4 digit
// of a code's place in its group, so 256 codes take 4 steps of additions instead of a 256x256 product. The sums
// stay below 2^15 in magnitude: only the scale and the conversion to Dst round.
//
// A thread owns 16 neighbouring codes, which holds the two low digits. For the high digits 16 threads
// transpose their 256 codes through shared memory and back, so loads and stores are both contiguous.

[[vk::constant_id(0)]] public const uint GROUP = 256; // 16, 64 or 256
[[vk::constant_id(1)]] public const uint SCALE_PER_ROW = 1;

public struct DequantizeHadamardPushConstants
{
    public uint64_t codes;
    public uint64_t scale;
    public uint64_t out;
    public uint numel;
    public uint columns; // K, a multiple of GROUP
}

static const uint THREADS = 64;
static const uint CODES = 16; // per thread

groupshared int tile[THREADS * CODES];

void hadamard4(inout int a, inout int b, inout int c, inout int d)
{
    int s = a + b, t = a - b, u = c + d, v = c - d;
    a = s + v;
    b = s - v;
    c = u + t;
    d = u - t;
}

// over one base-4 digit of the 16 places, or both
void hadamard16(inout int v[CODES], bool both)
{
    [ForceUnroll] for (uint j = 0; j < 4; j++) hadamard4(v[4 * j], v[4 * j + 1], v[4 * j + 2], v[4 * j + 3]);
    if (both) [ForceUnroll] for (uint j = 0; j < 4; j++) hadamard4(v[j], v[j + 4], v[j + 8], v[j + 12]);
}

[shader("compute")]
[numthreads(THREADS, 1, 1)]
void dequantize_hadamard_main<Src : ITorchVulkan, Dst : ITorchVulkan>(
    uint3 li : SV_GroupThreadID,
    uint3 wg : SV_GroupID,
    uniform DequantizeHadamardPushConstants pcs)
{
    // K is a multiple of 16, so a thread's codes share a row and are all inside the weight or all past its end
    uint first = (flat_group(wg) * THREADS + li.x) * CODES;
    bool inside = first < pcs.numel;

    int v[CODES];
    [ForceUnroll] for (uint k = 0; k < CODES; k++) v[k] = 0;
    if (inside)
    {
        [ForceUnroll] for (uint k = 0; k < CODES; k++) v[k] = castValue<Src, int32_t>(Src.load(pcs.codes, uint64_t(first) + k));
    }

    hadamard16(v, true);

    if (GROUP > 16)
    {
        uint row = li.x * CODES;
        uint block = row & ~255u;
        uint column = block + li.x % 16;

        [ForceUnroll] for (uint k = 0; k < CODES; k++) tile[row + k] = v[k];
        GroupMemoryBarrierWithGroupSync();
        [ForceUnroll] for (uint k = 0; k < CODES; k++) v[k] = tile[column + k * CODES];

        hadamard16(v, GROUP == 256);

        [ForceUnroll] for (uint k = 0; k < CODES; k++) tile[column + k * CODES] = v[k];
        GroupMemoryBarrierWithGroupSync();
        [ForceUnroll] for (uint k = 0; k < CODES; k++) v[k] = tile[row + k];
    }

    if (!inside) return;
    float scale = ((float*)pcs.scale)[SCALE_PER_ROW != 0 ? first / pcs.columns : 0];
    scale *= GROUP == 256 ? 1.0f / 16 : (GROUP == 64 ? 1.0f / 8 : 1.0f / 4);
    // an emulated dtype's storeVec takes up to four 16-bit values
    [ForceUnroll] for (uint k = 0; k < CODES; k += 4)
    {
        Dst values[4];
        [ForceUnroll] for (uint i = 0; i < 4; i++) values[i] = castValue<float, Dst>(float(v[k + i]) * scale);
        Dst.storeVec<4>(pcs.out, uint64_t(first) + k, values, 4);
    }
}
