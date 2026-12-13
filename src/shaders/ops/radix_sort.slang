module radix_sort;

// A stable LSD radix sort of L lines of n values (sort.cpp, for large sorts). Each value becomes an unsigned key whose
// order is the comparison order: integers by value, floats by their bits with NaN last and -0 equal to +0. The keys
// are reduced to their range (key - min, or max - key descending), and the line index goes above them, so one sort
// of L * n keys sorts every line. A uint32 payload carries each value's flat position; ties keep their input order
// because every pass is stable, as the comparison sort's position tie-break did.
//
// Each pass sorts by 4 bits in three dispatches over tiles of 4096 keys (256 threads x 16):
//   COUNT    each tile's digit counts, to counts[digit][tile]
//   SCAN     one workgroup turns counts into exclusive offsets (digit-major, so a tile's keys follow earlier tiles')
//   SCATTER  each thread ranks a contiguous run of its tile in shared memory, which keeps the input order within a
//            digit, then the tile writes its keys to offset + rank
// REDUCE and REDUCE_TOP find the keys' range first, LOAD builds the keys and FINISH gathers the values.

__exported import core.dtype;

[[vk::constant_id(0)]] public const uint MODE = 0;
[[vk::constant_id(1)]] public const uint KIND = 0;        // 0 signed integer, 1 unsigned integer, 2 floating point
[[vk::constant_id(2)]] public const uint KEY64 = 0;       // keys stored as uint64 (else uint32)
[[vk::constant_id(3)]] public const uint DESCENDING = 0;

static const uint THREADS = 256;
static const uint PER_THREAD = 16;
static const uint TILE = THREADS * PER_THREAD;
static const uint BITS = 4;
static const uint BINS = 1 << BITS;

public struct RadixSortPushConstants
{
    public uint64_t input;        // the values, [L, n] contiguous
    public uint64_t keys_in;
    public uint64_t payload_in;
    public uint64_t keys_out;     // 0 on the last pass: only the payload is needed after it
    public uint64_t payload_out;
    public uint64_t counts;       // COUNT/SCAN/SCATTER: [BINS][tiles] uint32; REDUCE: [tiles][2] uint64 min, max
    public uint64_t range;        // [2] uint64: the keys' min and max
    public uint64_t values;       // FINISH outputs; values 0 when the host gathers them
    public uint64_t indices;
    public uint total;            // L * n
    public uint n;
    public uint tiles;
    public uint shift;            // COUNT/SCATTER: the digit's lowest bit; LOAD: where the line index goes
    public uint grid_x;
    public uint padding;
}

static groupshared uint64_t lo_s[THREADS];
static groupshared uint64_t hi_s[THREADS];
// one padding word per 16 keeps a thread's contiguous run of 16 off a single bank
static groupshared uint digits_s[TILE + TILE / PER_THREAD];
static groupshared uint counts_s[BINS * THREADS + BINS * THREADS / PER_THREAD];
static groupshared uint part_s[THREADS];
static groupshared uint start_s[BINS];
static groupshared uint offset_s[BINS];

uint padded(uint i) { return i + i / PER_THREAD; }

uint64_t loadKey(uint64_t address, uint i)
{
    if (KEY64 != 0) return ((uint64_t*)address)[i];
    return uint64_t(((uint*)address)[i]);
}

void storeKey(uint64_t address, uint i, uint64_t key)
{
    if (KEY64 != 0) ((uint64_t*)address)[i] = key;
    else ((uint*)address)[i] = uint(key);
}

uint digitOf(uint64_t key, uint shift) { return uint(key >> shift) & (BINS - 1); }

// the key's order is the comparison sort's: NaN after +inf, -0 equal to +0. A float's bits, not its value: GPUs that
// flush subnormals (RADV in float32) compare those as zero. An emulated half or bfloat16 holds its value as a float32,
// and so does its 4-byte key
uint64_t orderedKey<T : ITorchVulkan>(T x)
{
    if (KIND == 0) return uint64_t(castValue<T, int64_t>(x)) ^ 0x8000000000000000ull;
    if (KIND == 1) return castValue<T, uint64_t>(x);

    uint64_t sign = 1ull << (sizeof(T) * 8 - 1);
    uint64_t mask = sign | (sign - 1);
    if (T.ext_isnan(x)) return mask;
    uint64_t bits = 0;
    if (sizeof(T) == 8) bits = bit_cast<uint64_t>(x);
    else if (sizeof(T) == 4) bits = uint64_t(asuint(castValue<T, float>(x)));  // no arithmetic: the bits as they are
    else if (sizeof(T) == 2) bits = uint64_t(bit_cast<uint16_t>(x));
    if ((bits & ~sign) == 0) bits = 0;
    return (bits & sign) != 0 ? (~bits & mask) : (bits | sign);
}

// exclusive prefix sums of part_s[0, THREADS) in place
void scanParts(uint t)
{
    uint own = part_s[t];
    for (uint offset = 1; offset < THREADS; offset <<= 1)
    {
        uint before = t >= offset ? part_s[t - offset] : 0;
        GroupMemoryBarrierWithGroupSync();
        part_s[t] += before;
        GroupMemoryBarrierWithGroupSync();
    }
    part_s[t] -= own;
    GroupMemoryBarrierWithGroupSync();
}

void reduceRange(uint t)
{
    for (uint s = THREADS / 2; s > 0; s >>= 1)
    {
        if (t < s)
        {
            lo_s[t] = lo_s[t + s] < lo_s[t] ? lo_s[t + s] : lo_s[t];
            hi_s[t] = hi_s[t + s] > hi_s[t] ? hi_s[t + s] : hi_s[t];
        }
        GroupMemoryBarrierWithGroupSync();
    }
}

public void radixSortKernel<T : ITorchVulkan>(uint t, uint tile, RadixSortPushConstants pcs)
{
    uint64_t* range = (uint64_t*)pcs.range;
    uint* counts = (uint*)pcs.counts;
    uint* payload_in = (uint*)pcs.payload_in;
    uint* payload_out = (uint*)pcs.payload_out;
    uint base = tile * TILE;

    if (MODE == 1)  // REDUCE_TOP, one workgroup
    {
        uint64_t* partial = (uint64_t*)pcs.counts;
        uint64_t lo = ~0ull, hi = 0;
        for (uint j = t; j < pcs.tiles; j += THREADS)
        {
            lo = partial[2 * j] < lo ? partial[2 * j] : lo;
            hi = partial[2 * j + 1] > hi ? partial[2 * j + 1] : hi;
        }
        lo_s[t] = lo;
        hi_s[t] = hi;
        GroupMemoryBarrierWithGroupSync();
        reduceRange(t);
        if (t == 0)
        {
            range[0] = lo_s[0];
            range[1] = hi_s[0];
        }
        return;
    }

    if (MODE == 4)  // SCAN, one workgroup: counts[digit][tile] to exclusive offsets
    {
        uint entries = BINS * pcs.tiles;
        uint chunk = (entries + THREADS - 1) / THREADS;
        uint first = min(t * chunk, entries);
        uint last = min(first + chunk, entries);
        uint sum = 0;
        for (uint j = first; j < last; j++) sum += counts[j];
        part_s[t] = sum;
        GroupMemoryBarrierWithGroupSync();
        scanParts(t);
        uint running = part_s[t];
        for (uint j = first; j < last; j++)
        {
            uint c = counts[j];
            counts[j] = running;
            running += c;
        }
        return;
    }

    if (tile >= pcs.tiles) return;

    if (MODE == 0)  // REDUCE: each tile's min and max key
    {
        uint64_t lo = ~0ull, hi = 0;
        for (uint k = 0; k < PER_THREAD; k++)
        {
            uint i = base + k * THREADS + t;
            if (i >= pcs.total) break;
            uint64_t key = orderedKey<T>(T.load(pcs.input, i));
            lo = key < lo ? key : lo;
            hi = key > hi ? key : hi;
        }
        lo_s[t] = lo;
        hi_s[t] = hi;
        GroupMemoryBarrierWithGroupSync();
        reduceRange(t);
        if (t == 0)
        {
            uint64_t* partial = (uint64_t*)pcs.counts;
            partial[2 * tile] = lo_s[0];
            partial[2 * tile + 1] = hi_s[0];
        }
        return;
    }

    if (MODE == 2)  // LOAD
    {
        uint64_t lo = range[0];
        uint64_t hi = range[1];
        for (uint k = 0; k < PER_THREAD; k++)
        {
            uint i = base + k * THREADS + t;
            if (i >= pcs.total) break;
            uint64_t key = orderedKey<T>(T.load(pcs.input, i));
            key = DESCENDING != 0 ? hi - key : key - lo;
            if (pcs.n < pcs.total) key |= uint64_t(i / pcs.n) << pcs.shift;
            storeKey(pcs.keys_out, i, key);
            payload_out[i] = i;
        }
        return;
    }

    if (MODE == 3)  // COUNT: counts_s[thread][digit], each thread its own row
    {
        for (uint d = 0; d < BINS; d++) counts_s[t * BINS + d] = 0;
        for (uint k = 0; k < PER_THREAD; k++)
        {
            uint i = base + k * THREADS + t;
            if (i >= pcs.total) break;
            counts_s[t * BINS + digitOf(loadKey(pcs.keys_in, i), pcs.shift)] += 1;
        }
        GroupMemoryBarrierWithGroupSync();
        if (t < BINS)
        {
            uint sum = 0;
            for (uint j = 0; j < THREADS; j++) sum += counts_s[j * BINS + t];
            counts[t * pcs.tiles + tile] = sum;
        }
        return;
    }

    if (MODE == 5)  // SCATTER
    {
        // the tile's digits, read coalesced; BINS marks past the end
        for (uint k = 0; k < PER_THREAD; k++)
        {
            uint local = k * THREADS + t;
            uint i = base + local;
            digits_s[padded(local)] = i < pcs.total ? digitOf(loadKey(pcs.keys_in, i), pcs.shift) : BINS;
        }
        // counts_s[digit][thread]: how many of each digit the thread's run of 16 holds
        for (uint d = 0; d < BINS; d++) counts_s[padded(d * THREADS + t)] = 0;
        GroupMemoryBarrierWithGroupSync();
        for (uint k = 0; k < PER_THREAD; k++)
        {
            uint d = digits_s[padded(t * PER_THREAD + k)];
            if (d < BINS) counts_s[padded(d * THREADS + t)] += 1;
        }
        GroupMemoryBarrierWithGroupSync();

        // exclusive prefix sums over counts_s in digit-major order: where each (digit, thread) starts in the tile
        uint sum = 0;
        for (uint j = 0; j < PER_THREAD; j++) sum += counts_s[padded(t * PER_THREAD + j)];
        part_s[t] = sum;
        GroupMemoryBarrierWithGroupSync();
        scanParts(t);
        uint running = part_s[t];
        for (uint j = 0; j < PER_THREAD; j++)
        {
            uint at = padded(t * PER_THREAD + j);
            uint c = counts_s[at];
            counts_s[at] = running;
            running += c;
        }
        GroupMemoryBarrierWithGroupSync();
        if (t < BINS)
        {
            start_s[t] = counts_s[padded(t * THREADS)];
            offset_s[t] = counts[t * pcs.tiles + tile];
        }
        GroupMemoryBarrierWithGroupSync();

        // ranks in input order: each thread walks its own run, so equal digits keep their order
        for (uint k = 0; k < PER_THREAD; k++)
        {
            uint at = padded(t * PER_THREAD + k);
            uint d = digits_s[at];
            if (d >= BINS) continue;
            uint slot = padded(d * THREADS + t);
            uint rank = counts_s[slot];
            counts_s[slot] = rank + 1;
            digits_s[at] = (rank << BITS) | d;
        }
        GroupMemoryBarrierWithGroupSync();

        for (uint k = 0; k < PER_THREAD; k++)
        {
            uint local = k * THREADS + t;
            uint i = base + local;
            if (i >= pcs.total) break;
            uint v = digits_s[padded(local)];
            uint d = v & (BINS - 1);
            uint dest = offset_s[d] + (v >> BITS) - start_s[d];
            if (pcs.keys_out != 0) storeKey(pcs.keys_out, dest, loadKey(pcs.keys_in, i));
            payload_out[dest] = payload_in[i];
        }
        return;
    }

    // FINISH: values gathered by position, and the position within the line
    int64_t* indices = (int64_t*)pcs.indices;
    for (uint k = 0; k < PER_THREAD; k++)
    {
        uint i = base + k * THREADS + t;
        if (i >= pcs.total) break;
        uint p = payload_in[i];
        if (pcs.values != 0) T.store(pcs.values, i, T.load(pcs.input, p));
        indices[i] = int64_t(p % pcs.n);
    }
}

[shader("compute")]
[numthreads(THREADS, 1, 1)]
void radix_sort_main<T : ITorchVulkan>(
    uint3 li : SV_GroupThreadID,
    uint3 wg : SV_GroupID,
    uniform RadixSortPushConstants pcs)
{
    radixSortKernel<T>(li.x, wg.y * pcs.grid_x + wg.x, pcs);
}
