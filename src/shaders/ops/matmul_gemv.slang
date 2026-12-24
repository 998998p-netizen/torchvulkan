module matmul_gemv;

import helpers.gemm_simd;
import helpers.dot2;

// Matrix products with few rows (M <= 8): a language model's token-by-token decoding, F.linear on one or two rows.
// The tiled kernels spend a whole 64- or 128-row tile on them, so they read each weight once per 128 columns at a
// fraction of the memory bandwidth. Here every workgroup streams a slice of the weight (B) once, at 16 bytes per load,
// and keeps all M rows' sums in registers. A is read 16 bytes at a time as well; it is small and stays in the caches.
//
// The workgroup is 256 threads (WG_x), one row of them.
// B K-major (F.linear's w.t(); B_KMAJOR = 1): each subgroup owns GV_COLS columns, its lanes walk K 16 bytes apart
//   and the sums are added up with WaveActiveSum. GV_LANES is the subgroup size the host pinned.
// B N-major (a contiguous [K, N] weight): each thread loads 16 bytes of one K row (8 halves or 4 floats along N);
//   GV_CHUNKS threads cover one workgroup's columns and the other 256 / GV_CHUNKS slices of threads walk K. The slices'
//   sums are added up in shared memory.
// GV_ELEMS is 8 for float16 and bfloat16 and 4 for float32: the elements in 16 bytes. The host checks that every row the kernel
// loads 16 bytes from is 16-byte aligned, and that K (and N, for an N-major B) is a multiple of GV_ELEMS.

[[vk::constant_id(9)]] const uint GV_ROWS = 1;   // M
[[vk::constant_id(10)]] const uint GV_ELEMS = 8;
[[vk::constant_id(11)]] const uint GV_COLS = 2;   // K-major: columns per subgroup
[[vk::constant_id(12)]] const uint GV_LANES = 64; // K-major: the subgroup size
[[vk::constant_id(13)]] const uint GV_CHUNKS = 8; // N-major: threads along N

static const int GV_MAX_ROWS = 8;
static const int GV_MAX_COLS = 4;
static const int GV_THREADS = 256;
// the largest workgroup output: N-major 8 chunks of 8 halves by 8 rows. K-major with small subgroups can ask for more
// (8 lanes: 32 subgroups of up to 4 columns); the host only picks configs whose columns x rows fit (GEMV_MAX_OUT)
static const int GV_MAX_OUT = 64 * GV_MAX_ROWS;

static groupshared float gvOut[GV_MAX_OUT];
static groupshared float4 gvRed[GV_THREADS * 2];

struct GemvPushConstants
{
    uint64_t tensor_a;
    uint64_t tensor_b;
    uint64_t tensor_out;
    uint64_t tensor_bias;
    TensorStrides strides_A;
    TensorStrides strides_B;
    TensorStrides strides_C;
    TensorStrides strides_bias;
    uint M;
    uint N;
    uint K;
    uint padding;
    float alpha;
    float beta;
}

// how the 16-bit elements (GV_ELEMS == 8) are read and written: float16 or bfloat16
interface IGemvHalf
{
    static float2 pair(uint word);
    static float load(uint64_t address, uint offset);
    static void store(uint64_t address, uint offset, float value);
}

struct GemvF16 : IGemvHalf
{
    static float2 pair(uint word) { return float2(bit_cast<half2>(word)); }
    static float load(uint64_t address, uint offset) { return float(((half*)address)[offset]); }
    static void store(uint64_t address, uint offset, float value) { ((half*)address)[offset] = half(value); }
}

// bfloat16 as the upper half of a float32's bits, so it needs neither native bfloat16 nor float16, only 16-bit integers
struct GemvBf16 : IGemvHalf
{
    static float2 pair(uint word) { return float2(asfloat(word << 16), asfloat(word & 0xFFFF0000u)); }
    static float load(uint64_t address, uint offset) { return BFloat16Codec.decode(uint(((uint16_t*)address)[offset])); }
    static void store(uint64_t address, uint offset, float value) { ((uint16_t*)address)[offset] = uint16_t(BFloat16Codec.encode(value)); }
}

struct Dot2Bf16 : IDot2
{
    static float acc(uint a, uint b, float c)
    {
        float2 fa = GemvBf16.pair(a);
        float2 fb = GemvBf16.pair(b);
        return fma(fa.y, fb.y, fma(fa.x, fb.x, c));
    }
}

uint4 load16(uint64_t address, uint offset, uint element_bytes)
{
    return loadAligned<16>((uint4*)(address + uint64_t(offset) * element_bytes));
}

// one K run of 16 bytes of B times the same run of A, added to acc
float dotRun<D : IDot2>(uint4 w, uint4 x, float acc)
{
    if (GV_ELEMS == 8)
    {
        acc = D.acc(w.x, x.x, acc);
        acc = D.acc(w.y, x.y, acc);
        acc = D.acc(w.z, x.z, acc);
        acc = D.acc(w.w, x.w, acc);
        return acc;
    }
    float4 fw = asfloat(w);
    float4 fx = asfloat(x);
    acc = fma(fw.x, fx.x, acc);
    acc = fma(fw.y, fx.y, acc);
    acc = fma(fw.z, fx.z, acc);
    return fma(fw.w, fx.w, acc);
}

float unpackRun<H : IGemvHalf>(uint4 w, int i)
{
    if (GV_ELEMS == 8)
    {
        uint word = i < 2 ? w.x : i < 4 ? w.y : i < 6 ? w.z : w.w;
        float2 pair = H.pair(word);
        return (i % 2) == 0 ? pair.x : pair.y;
    }
    uint word = i == 0 ? w.x : i == 1 ? w.y : i == 2 ? w.z : w.w;
    return asfloat(word);
}

float loadElem<H : IGemvHalf>(uint64_t address, uint offset)
{
    if (GV_ELEMS == 8) return H.load(address, offset);
    return ((float*)address)[offset];
}

void storeElem<H : IGemvHalf>(uint64_t address, uint offset, float value)
{
    if (GV_ELEMS == 8) H.store(address, offset, value);
    else ((float*)address)[offset] = value;
}

float loadA<H : IGemvHalf>(GemvPushConstants pcs, uint batch, uint m, uint k)
{
    return loadElem<H>(pcs.tensor_a, batch * pcs.strides_A.batch + m * pcs.strides_A.row + k);
}

// gvOut[m * columns + c] := row m, column n_first + c of the product, for this workgroup's columns
void gemvKMajor<D : IDot2>(uint t, uint batch, uint n_first, GemvPushConstants pcs)
{
    uint lane = t % GV_LANES;
    uint sub = t / GV_LANES;
    uint columns = (GV_THREADS / GV_LANES) * GV_COLS;
    uint n0 = n_first + sub * GV_COLS;
    uint bytes = 16 / GV_ELEMS;
    uint runs = pcs.K / GV_ELEMS;

    float acc[GV_MAX_COLS][GV_MAX_ROWS];
    [ForceUnroll] for (int j = 0; j < GV_MAX_COLS; j++)
    {
        [ForceUnroll] for (int m = 0; m < GV_MAX_ROWS; m++) acc[j][m] = 0.0;
    }

    // a column past N reads column N - 1 and is never stored, so every load is in bounds without a branch
    uint b_col[GV_MAX_COLS];
    [ForceUnroll] for (int j = 0; j < GV_MAX_COLS; j++) b_col[j] = batch * pcs.strides_B.batch + min(n0 + j, pcs.N - 1) * pcs.strides_B.col;
    uint a_row = batch * pcs.strides_A.batch;

    for (uint r = lane; r < runs; r += GV_LANES)
    {
        uint k = r * GV_ELEMS;
        uint4 x[GV_MAX_ROWS];
        [ForceUnroll] for (int m = 0; m < GV_MAX_ROWS; m++)
        {
            if (m < GV_ROWS) x[m] = load16(pcs.tensor_a, a_row + m * pcs.strides_A.row + k, bytes);
        }
        [ForceUnroll] for (int j = 0; j < GV_MAX_COLS; j++)
        {
            if (j < GV_COLS)
            {
                uint4 w = load16(pcs.tensor_b, b_col[j] + k, bytes);
                [ForceUnroll] for (int m = 0; m < GV_MAX_ROWS; m++)
                {
                    if (m < GV_ROWS) acc[j][m] = dotRun<D>(w, x[m], acc[j][m]);
                }
            }
        }
    }

    [ForceUnroll] for (int j = 0; j < GV_MAX_COLS; j++)
    {
        [ForceUnroll] for (int m = 0; m < GV_MAX_ROWS; m++)
        {
            if (j < GV_COLS && m < GV_ROWS)
            {
                float s = WaveActiveSum(acc[j][m]);
                if (lane == 0) gvOut[m * columns + sub * GV_COLS + j] = s;
            }
        }
    }
}

void gemvNMajor<H : IGemvHalf>(uint t, uint batch, uint n_first, GemvPushConstants pcs)
{
    uint chunk = t % GV_CHUNKS;
    uint slice = t / GV_CHUNKS;
    uint slices = GV_THREADS / GV_CHUNKS;
    uint columns = GV_CHUNKS * GV_ELEMS;
    uint bytes = 16 / GV_ELEMS;
    // a chunk past N reads the last one and is never stored
    uint n = min(n_first + chunk * GV_ELEMS, pcs.N - GV_ELEMS);

    float acc[8][GV_MAX_ROWS];
    [ForceUnroll] for (int i = 0; i < 8; i++)
    {
        [ForceUnroll] for (int m = 0; m < GV_MAX_ROWS; m++) acc[i][m] = 0.0;
    }

    uint b_base = batch * pcs.strides_B.batch + n;
    for (uint k = slice; k < pcs.K; k += slices)
    {
        uint4 w = load16(pcs.tensor_b, b_base + k * pcs.strides_B.row, bytes);
        float wv[8];
        [ForceUnroll] for (int i = 0; i < 8; i++) wv[i] = i < GV_ELEMS ? unpackRun<H>(w, i) : 0.0;
        [ForceUnroll] for (int m = 0; m < GV_MAX_ROWS; m++)
        {
            if (m < GV_ROWS)
            {
                float xv = loadA<H>(pcs, batch, m, k);
                [ForceUnroll] for (int i = 0; i < 8; i++)
                {
                    if (i < GV_ELEMS) acc[i][m] = fma(wv[i], xv, acc[i][m]);
                }
            }
        }
    }

    // per row: every thread's 8 sums to shared memory, then GV_CHUNKS * GV_ELEMS columns times 256 / columns parts,
    // each part adding up its share of the slices, then one thread per column adds the parts
    uint parts = GV_THREADS / columns;
    [ForceUnroll] for (int m = 0; m < GV_MAX_ROWS; m++)
    {
        if (m < GV_ROWS)
        {
            gvRed[t * 2] = float4(acc[0][m], acc[1][m], acc[2][m], acc[3][m]);
            gvRed[t * 2 + 1] = float4(acc[4][m], acc[5][m], acc[6][m], acc[7][m]);
            GroupMemoryBarrierWithGroupSync();
            uint col = t % columns;
            uint part = t / columns;
            uint c_chunk = col / GV_ELEMS;
            uint c_elem = col % GV_ELEMS;
            float s = 0.0;
            for (uint sl = part; sl < slices; sl += parts)
            {
                uint thread = sl * GV_CHUNKS + c_chunk;
                s += gvRed[thread * 2 + c_elem / 4][c_elem % 4];
            }
            GroupMemoryBarrierWithGroupSync();
            gvRed[t * 2].x = s;
            GroupMemoryBarrierWithGroupSync();
            if (t < columns)
            {
                float total = 0.0;
                for (uint p = 0; p < parts; p++) total += gvRed[(p * columns + t) * 2].x;
                gvOut[m * columns + t] = total;
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }
}

void gemv<D : IDot2, H : IGemvHalf>(uint t, uint3 wg, GemvPushConstants pcs)
{
    uint batch = wg.z;
    uint columns = B_KMAJOR == 1 ? (GV_THREADS / GV_LANES) * GV_COLS : GV_CHUNKS * GV_ELEMS;
    uint n_first = wg.x * columns;
    if (B_KMAJOR == 1) gemvKMajor<D>(t, batch, n_first, pcs);
    else gemvNMajor<H>(t, batch, n_first, pcs);
    GroupMemoryBarrierWithGroupSync();

    for (uint o = t; o < columns * GV_ROWS; o += GV_THREADS)
    {
        uint m = o / columns;
        uint n = n_first + o % columns;
        if (n >= pcs.N) continue;
        float value = gvOut[o] * pcs.alpha;
        if (HAS_BIAS == 1)
        {
            uint b = batch * pcs.strides_bias.batch + m * pcs.strides_bias.row + n * pcs.strides_bias.col;
            value += loadElem<H>(pcs.tensor_bias, b) * pcs.beta;
        }
        storeElem<H>(pcs.tensor_out, batch * pcs.strides_C.batch + m * pcs.strides_C.row + n * pcs.strides_C.col, Activation<float>.eval(value));
    }
}

[shader("compute")]
[numthreads(WG_x, 1, 1)]
void matmul_gemv_main<T : ITorchVulkan>(
    uint3 li : SV_GroupThreadID,
    uint3 wg : SV_GroupID,
    uniform GemvPushConstants pcs)
{
    gemv<Dot2Plain, GemvF16>(li.x, wg, pcs);
}

// float16 only, where VK_VALVE_shader_mixed_float_dot_product is exposed
[shader("compute")]
[numthreads(WG_x, 1, 1)]
void matmul_gemv_valve_main<T : ITorchVulkan>(
    uint3 li : SV_GroupThreadID,
    uint3 wg : SV_GroupID,
    uniform GemvPushConstants pcs)
{
    gemv<Dot2Valve, GemvF16>(li.x, wg, pcs);
}

// bfloat16, native or emulated
[shader("compute")]
[numthreads(WG_x, 1, 1)]
void matmul_gemv_bf16_main<T : ITorchVulkan>(
    uint3 li : SV_GroupThreadID,
    uint3 wg : SV_GroupID,
    uniform GemvPushConstants pcs)
{
    gemv<Dot2Bf16, GemvBf16>(li.x, wg, pcs);
}
