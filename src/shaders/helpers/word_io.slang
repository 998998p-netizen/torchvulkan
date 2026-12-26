module word_io;

__exported import core.dtype;

// Runs of small elements as whole 32-bit words. Read or written one by one they stay separate 1- and 2-byte accesses,
// which some drivers don't merge

// 16 bytes from any address, read as whole words: the last one read holds the last byte asked for
public uint4 load16(uint64_t address)
{
    uint* words = (uint*)(address & ~3ull);
    uint shift = uint(address & 3ull) * 8;
    uint4 low = uint4(words[0], words[1], words[2], words[3]);
    if (shift == 0) return low;
    return (low >> shift) | (uint4(low.yzw, words[4]) << (32 - shift));
}

public uint byteOf(uint4 bytes, uint k) { return (bytes[k >> 2] >> ((k & 3) * 8)) & 0xFF; }

// a float dtype's elements as bits, rounded from float32
public interface IFloatBits
{
    static uint elementBytes();
    static uint toBits(float value);
}

public extension float : IFloatBits
{
    public static uint elementBytes() { return 4; }
    public static uint toBits(float value) { return asuint(value); }
}

public extension half : IFloatBits
{
    public static uint elementBytes() { return 2; }
    public static uint toBits(float value) { return Float16Codec.encode(value); }
}

public extension BFloat16 : IFloatBits
{
    public static uint elementBytes() { return 2; }
    public static uint toBits(float value) { return BFloat16Codec.encode(value); }
}

public extension<C : IFloatCodec> EmulatedFloat<C> : IFloatBits
{
    public static uint elementBytes() { return C.bytes(); }
    public static uint toBits(float value) { return C.encode(value); }
}

// 16 elements of a 2- or 4-byte dtype from `index`, a multiple of 16, written as whole words. The words must be the
// calling thread's alone
public void storeFloats16<Dst : IFloatBits>(uint64_t address, uint index, float values[16])
{
    uint4* out = (uint4*)(address + uint64_t(index) * Dst.elementBytes());
    if (Dst.elementBytes() == 4)
    {
        [ForceUnroll] for (uint k = 0; k < 4; k++)
            storeAligned<4>(out + k, uint4(Dst.toBits(values[4 * k]), Dst.toBits(values[4 * k + 1]), Dst.toBits(values[4 * k + 2]), Dst.toBits(values[4 * k + 3])));
        return;
    }
    uint words[8];
    [ForceUnroll] for (uint k = 0; k < 8; k++) words[k] = Dst.toBits(values[2 * k]) | (Dst.toBits(values[2 * k + 1]) << 16);
    [ForceUnroll] for (uint k = 0; k < 2; k++) storeAligned<4>(out + k, uint4(words[4 * k], words[4 * k + 1], words[4 * k + 2], words[4 * k + 3]));
}
