#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-fastdiv.cuh"
#include "common-float.cuh"
#include "common-math.cuh"
#include "convert.cuh"
#include "dequantize.cuh"

#include <cstdint>
#include <type_traits>

#define CUDA_Q8_0_NE_ALIGN 2048

template <int qk, int qr, dequantize_kernel_t dequantize_kernel, typename dst_t>
static __global__ void dequantize_block(const void * __restrict__ vx, dst_t * __restrict__ y,
        const int64_t ne00, const int64_t ne01,
        const int64_t ne0203, const uint3 ne02,
        const int64_t s01, const int64_t s02, const int64_t s03) {
    const int64_t i00 = 2 * (int64_t(blockDim.x)*blockIdx.x + threadIdx.x);

    if (i00 >= ne00) {
        return;
    }

    for (int64_t i01 = blockIdx.y; i01 < ne01; i01 += gridDim.y) {
        for (int64_t i0203 = blockIdx.z; i0203 < ne0203; i0203 += gridDim.z) {
            const uint2 dm = fast_div_modulo((uint32_t)i0203, ne02);
            const int64_t i02 = dm.y;
            const int64_t i03 = dm.x;

            const int64_t ibx0 = i03*s03 + i02*s02 + i01*s01;

            const int64_t ib = ibx0 + i00/qk; // block index
            const int64_t iqs = (i00%qk)/qr; // quant index
            const int64_t iybs = i00 - i00%qk; // y block start index
            const int64_t y_offset = qr == 1 ? 1 : qk/2;

            // dequantize
            float2 v;
            dequantize_kernel(vx, ib, iqs, v);

            const int64_t iy0 = (i0203*ne01 + i01)*ne00 + iybs + iqs;
            y[iy0 + 0]        = ggml_cuda_cast<dst_t>(v.x);
            y[iy0 + y_offset] = ggml_cuda_cast<dst_t>(v.y);
        }
    }
}

// has_rows: rows of k elements, block (x, y) converts part y of row rows[x] (row 0 for x == n_rows, nothing for negative entries)
template <bool need_check, bool has_rows>
static __global__ void dequantize_block_q8_0_f16(const void * __restrict__ vx, half * __restrict__ y, const int64_t k,
        const int32_t * __restrict__ rows, const int64_t n_rows) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL
    constexpr int nint = CUDA_Q8_0_NE_ALIGN/sizeof(int) + WARP_SIZE;

    const int64_t i01   = has_rows && blockIdx.x < n_rows ? rows[blockIdx.x] : 0;
    const int64_t ipart = has_rows ? blockIdx.y : blockIdx.x;

    if (i01 < 0) {
        return; // padding
    }

    const int64_t   i0 = CUDA_Q8_0_NE_ALIGN*ipart;
    const int * x0 = ((const int *) vx) + i01*(k/QK8_0)*sizeof(block_q8_0)/sizeof(int) + ipart * nint;
    half2 * y2 = (half2 *) (y + i01*k + i0);

    __shared__ int vals[nint];

#pragma unroll
    for (int ix0 = 0; ix0 < nint; ix0 += WARP_SIZE) {
        if (need_check && i0*sizeof(block_q8_0)/QK8_0 + sizeof(int)*(ix0 + threadIdx.x) >= k*sizeof(block_q8_0)/QK8_0) {
            break;
        }

        const int ix = ix0 + threadIdx.x;
        vals[ix] = x0[ix];
    }

    __syncthreads();

#pragma unroll
    for (int iy = 0; iy < CUDA_Q8_0_NE_ALIGN; iy += 2*WARP_SIZE) {
        if (need_check && i0 + iy + 2*threadIdx.x >= k) {
            return;
        }

        const half * b0 = ((const half  *) vals) + (sizeof(block_q8_0)/sizeof(half)) * ((iy + 2*threadIdx.x)/QK8_0);
        const half    d = *b0;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
        const uint16_t q16 = ((const uint16_t *) (b0 + 1))[threadIdx.x % (QK8_0/2)];
        const uint32_t q_u = (uint32_t) q16 ^ 0x00008080u;
        const uint32_t p   = __byte_perm(q_u, 0x64006400u, 0x7170);
        const half2    h   = __hadd2(reinterpret_cast<const half2 &>(p), __float2half2_rn(-1152.0f));
        y2[iy/2 + threadIdx.x] = __hmul2(h, __half2half2(d));
#else
        struct alignas(2) i8x2 { int8_t x, y; };
        i8x2 qs;
        ggml_cuda_memcpy_1<2>(&qs, (const int8_t *) (b0 + 1) + 2*(threadIdx.x % (QK8_0/2)));

        y2[iy/2 + threadIdx.x] = __hmul2(make_half2(qs.x, qs.y), __half2half2(d));
#endif
    }
#else
    GGML_UNUSED_VARS(vx, y, k, rows, n_rows);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL
}

template<typename dst_t>
static __global__ void dequantize_block_q4_0(const void * __restrict__ vx, dst_t * __restrict__ yy, int nb32) {

    const int64_t i = blockIdx.x;

    // assume 32 threads
    const int64_t tid = threadIdx.x;
    const int64_t il  = tid/8;
    const int64_t ir  = tid%8;
    const int64_t ib = 8*i + ir;
    if (ib >= nb32) {
        return;
    }

    dst_t * y = yy + 256*i + 32*ir + 4*il;

    const block_q4_0 * x = (const block_q4_0 *)vx + ib;
    const float d = __half2float(x->d);
    const float dm = -8*d;

    const uint8_t * q = x->qs + 4*il;

    for (int l = 0; l < 4; ++l) {
        y[l+ 0] = ggml_cuda_cast<dst_t>(d * (q[l] & 0xF) + dm);
        y[l+16] = ggml_cuda_cast<dst_t>(d * (q[l] >>  4) + dm);
    }
}

template<typename dst_t>
static __global__ void dequantize_block_q4_1(const void * __restrict__ vx, dst_t * __restrict__ yy, int nb32) {

    const int64_t i = blockIdx.x;

    // assume 32 threads
    const int64_t tid = threadIdx.x;
    const int64_t il  = tid/8;
    const int64_t ir  = tid%8;
    const int64_t ib = 8*i + ir;
    if (ib >= nb32) {
        return;
    }

    dst_t * y = yy + 256*i + 32*ir + 4*il;

    const block_q4_1 * x = (const block_q4_1 *)vx + ib;
    const float2 d = __half22float2(x->dm);

    const uint8_t * q = x->qs + 4*il;

    for (int l = 0; l < 4; ++l) {
        y[l+ 0] = ggml_cuda_cast<dst_t>(d.x * (q[l] & 0xF) + d.y);
        y[l+16] = ggml_cuda_cast<dst_t>(d.x * (q[l] >>  4) + d.y);
    }
}

#if !defined(GGML_USE_HIP)
template <typename dst_t>
static __device__
__forceinline__ void dequantize_ptq1_0_qs4(uint32_t packed, float d, dst_t * __restrict__ y, int base, int stride) {
    uint32_t v_lo = __byte_perm(packed, 0, 0x4140);
    uint32_t v_hi = __byte_perm(packed, 0, 0x4342);

#    pragma unroll
    for (int t = 0; t < 5; ++t) {
        const uint32_t w_lo = v_lo * 3;
        const uint32_t w_hi = v_hi * 3;
        v_lo                = w_lo & 0x00FF00FF;
        v_hi                = w_hi & 0x00FF00FF;

        const uint32_t q = __vsub4(__byte_perm(w_lo, w_hi, 0x7531), 0x01010101);
#    pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int trit           = (int8_t) (q >> (8 * b));
            y[base + t * stride + b] = ggml_cuda_cast<dst_t>(d * trit);
        }
    }
}

template <typename dst_t>
static __global__ void dequantize_block_ptq1_0(const block_ptq1_0 * __restrict__ x,
                                               dst_t * __restrict__ y,
                                               int64_t nb) {
    constexpr int    threads_per_quant_block     = 8;
    constexpr int    quant_blocks_per_cuda_block = CUDA_DEQUANTIZE_BLOCK_SIZE / threads_per_quant_block;
    // The shared transpose keeps packed-byte ownership while making the CTA stores contiguous.
    __shared__ dst_t dequantized[quant_blocks_per_cuda_block * QK_PTQ1_0];

    const int64_t ib0   = int64_t(blockIdx.x) * quant_blocks_per_cuda_block;
    const int64_t ib    = ib0 + threadIdx.x / threads_per_quant_block;
    const int     lane  = threadIdx.x % threads_per_quant_block;
    const bool    valid = ib < nb;

    const block_ptq1_0 * bq = valid ? x + ib : x;
    float                d  = valid && lane == 7 ? (float) bq->d : 0.0f;
    d                       = __shfl_sync(__activemask(), d, 7, threads_per_quant_block);

    dst_t * out = dequantized + (threadIdx.x / threads_per_quant_block) * QK_PTQ1_0;
    if (valid && lane < 4) {
        const uint32_t packed = ((const uint32_t *) bq->qs)[lane];
        dequantize_ptq1_0_qs4(packed, d, out, 4 * lane, 16);
    } else if (valid && lane < 6) {
        const int      g      = lane - 4;
        const uint32_t packed = ((const uint32_t *) (bq->qs + 16))[g];
        dequantize_ptq1_0_qs4(packed, d, out, 80 + 4 * g, 8);
    } else if (valid && lane == 6) {
        uint32_t v = (uint32_t) bq->qh[0] | ((uint32_t) bq->qh[1] << 16);
#    pragma unroll
        for (int t = 0; t < 4; ++t) {
            const uint32_t w     = v * 3;
            v                    = w & 0x00FF00FF;
            out[120 + 2 * t + 0] = ggml_cuda_cast<dst_t>(d * ((int) ((w >> 8) & 0xFF) - 1));
            out[120 + 2 * t + 1] = ggml_cuda_cast<dst_t>(d * ((int) ((w >> 24) & 0xFF) - 1));
        }
    }

    __syncthreads();
    const int nblocks   = nb - ib0 < quant_blocks_per_cuda_block ? nb - ib0 : quant_blocks_per_cuda_block;
    const int nelements = nblocks * QK_PTQ1_0;
    for (int i = threadIdx.x; i < nelements; i += CUDA_DEQUANTIZE_BLOCK_SIZE) {
        y[ib0 * QK_PTQ1_0 + i] = dequantized[i];
    }
}

template <typename dst_t>
static void dequantize_row_ptq1_0_cuda(const void * __restrict__ vx,
                                       dst_t * __restrict__ y,
                                       const int64_t k,
                                       cudaStream_t  stream) {
    GGML_ASSERT(k % QK_PTQ1_0 == 0);
    constexpr int quant_blocks_per_cuda_block = CUDA_DEQUANTIZE_BLOCK_SIZE / 8;
    const int64_t nb                          = k / QK_PTQ1_0;
    const int     num_blocks                  = (nb + quant_blocks_per_cuda_block - 1) / quant_blocks_per_cuda_block;
    dequantize_block_ptq1_0<<<num_blocks, CUDA_DEQUANTIZE_BLOCK_SIZE, 0, stream>>>((const block_ptq1_0 *) vx, y, nb);
}
#endif

//================================== k-quants

template<typename dst_t>
static __global__ void dequantize_block_q2_K(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_q2_K(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_q3_K(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_q3_K(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_q4_K(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_q4_K(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_q5_K(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_q5_K(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_q6_K(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_q6_K(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq2_xxs(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq2_xxs(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq2_xs(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq2_xs(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq2_s(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq2_s(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq3_xxs(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq3_xxs(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq3_s(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq3_s(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq1_s(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq1_s(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq1_m(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq1_m(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq4_nl(const void * __restrict__ vx, dst_t * __restrict__ yy, int nb32) {
    const int64_t i = blockIdx.x;

    const int64_t ib = 8*i + threadIdx.x%8;
    if (ib >= nb32) {
        return;
    }

    dequantize_iq4_nl(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq4_nl_nc(
        const void * __restrict__ vx, dst_t * __restrict__ yy,
        const int64_t ne00, const int64_t ne01, const int64_t ne0203, const uint3 ne02,
        const int64_t s01, const int64_t s02, const int64_t s03) {
    const int64_t i00 = int64_t(blockIdx.x)*QK_K;
    const int64_t tid = threadIdx.x;
    const int64_t il  = tid/8; // 0...3
    const int64_t ib  = tid%8; // 0...7 blocks of 32 values in a QK_K tile

    if (i00 + ib*QK4_NL >= ne00) {
        return;
    }

    for (int64_t i01 = blockIdx.y; i01 < ne01; i01 += gridDim.y) {
        for (int64_t i0203 = blockIdx.z; i0203 < ne0203; i0203 += gridDim.z) {
            const uint2 dm = fast_div_modulo((uint32_t) i0203, ne02);
            const int64_t i02 = dm.y;
            const int64_t i03 = dm.x;

            const block_iq4_nl * x = (const block_iq4_nl *) vx
                + i03*s03 + i02*s02 + i01*s01 + i00/QK4_NL + ib;
            dst_t * y = yy + (i0203*ne01 + i01)*ne00 + i00 + ib*QK4_NL + 4*il;
            const uint8_t * q4 = x->qs + 4*il;
            const float d = (float) x->d;

#pragma unroll
            for (int j = 0; j < 4; ++j) {
                y[j +  0] = ggml_cuda_cast<dst_t>(d * kvalues_iq4nl[q4[j] & 0xf]);
                y[j + 16] = ggml_cuda_cast<dst_t>(d * kvalues_iq4nl[q4[j] >>  4]);
            }
        }
    }
}

template<typename dst_t>
static __global__ void dequantize_block_iq4_xs(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq4_xs(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_mxfp4(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_mxfp4(vx, i, yy + i*QK_K, threadIdx.x);
}

// ---------------------------------------------------------------------------
// Coalesced half-precision dequantization for the cuBLAS prefill path.
//
// The generic block kernels above hand thread `t` the strided window
// [32*(t%8) + 8*(t/8), +8), so every warp store instruction only covers 1/8 of
// the sectors it addresses and each thread issues 8 native-width stores. These
// kernels keep one warp per 256-value block but remap the thread to the
// contiguous window [8*t, 8*t+7] and emit a single 16 B store per thread, so a
// warp writes one fully coalesced 512 B segment. Grid/sign table entries are
// also read 4 or 8 bytes at a time instead of one byte each.
//
// Used only when the destination is half (the cuBLAS F16 path on Volta and
// newer); every other dtype keeps the generic kernels.
// ---------------------------------------------------------------------------

static __device__ __forceinline__ uint32_t dequant_pack_half2(float a, float b) {
    const half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t *>(&h);
}

// 8 values per thread, 32 threads per 256-value block.
#define DEQUANT_FAST_8V(BPB, iblk, t, il, ib)                     \
    const int64_t iblk = (int64_t) blockIdx.x * BPB + (threadIdx.x / 32); \
    if (iblk >= nb) {                                             \
        return;                                                   \
    }                                                             \
    const int t  = threadIdx.x % 32;                              \
    const int il = t % 4;                                         \
    const int ib = t / 4;

template <int BPB>
static __global__ void dequantize_block_iq3_s_f16(const void * __restrict__ vx, half * __restrict__ yy, const int64_t nb) {
    DEQUANT_FAST_8V(BPB, iblk, t, il, ib)

    const block_iq3_s * x = (const block_iq3_s *) vx + iblk;
    const uint8_t * qs = x->qs + 8*ib;

    const uint32_t g1 = iq3s_grid[qs[2*il + 0] | ((x->qh[ib] << (8 - 2*il)) & 256)];
    const uint32_t g2 = iq3s_grid[qs[2*il + 1] | ((x->qh[ib] << (7 - 2*il)) & 256)];
    const float d = (float) x->d * (1 + 2*((x->scales[ib/2] >> 4*(ib%2)) & 0xf));
    const uint8_t signs = x->signs[4*ib + il];

    uint4 o;
    o.x = dequant_pack_half2((signs &   1) ? -d*(g1 & 0xff)         : d*(g1 & 0xff),
                             (signs &   2) ? -d*((g1 >>  8) & 0xff) : d*((g1 >>  8) & 0xff));
    o.y = dequant_pack_half2((signs &   4) ? -d*((g1 >> 16) & 0xff) : d*((g1 >> 16) & 0xff),
                             (signs &   8) ? -d*((g1 >> 24) & 0xff) : d*((g1 >> 24) & 0xff));
    o.z = dequant_pack_half2((signs &  16) ? -d*(g2 & 0xff)         : d*(g2 & 0xff),
                             (signs &  32) ? -d*((g2 >>  8) & 0xff) : d*((g2 >>  8) & 0xff));
    o.w = dequant_pack_half2((signs &  64) ? -d*((g2 >> 16) & 0xff) : d*((g2 >> 16) & 0xff),
                             (signs & 128) ? -d*((g2 >> 24) & 0xff) : d*((g2 >> 24) & 0xff));

    *reinterpret_cast<uint4 *>(yy + iblk*QK_K + 8*t) = o;
}

template <int BPB>
static __global__ void dequantize_block_iq3_xxs_f16(const void * __restrict__ vx, half * __restrict__ yy, const int64_t nb) {
    DEQUANT_FAST_8V(BPB, iblk, t, il, ib)

    const block_iq3_xxs * x = (const block_iq3_xxs *) vx + iblk;
    const uint8_t  * q3  = x->qs + 8*ib;
    const uint16_t * gas = (const uint16_t *)(x->qs + QK_K/4) + 2*ib;

    const uint32_t g1 = iq3xxs_grid[q3[2*il + 0]];
    const uint32_t g2 = iq3xxs_grid[q3[2*il + 1]];
    const uint32_t aux32 = gas[0] | (gas[1] << 16);
    const float d = (float) x->d * (0.5f + (aux32 >> 28)) * 0.5f;
    const uint8_t signs = ksigns_iq2xs[(aux32 >> 7*il) & 127];

    uint4 o;
    o.x = dequant_pack_half2((signs &   1) ? -d*(g1 & 0xff)         : d*(g1 & 0xff),
                             (signs &   2) ? -d*((g1 >>  8) & 0xff) : d*((g1 >>  8) & 0xff));
    o.y = dequant_pack_half2((signs &   4) ? -d*((g1 >> 16) & 0xff) : d*((g1 >> 16) & 0xff),
                             (signs &   8) ? -d*((g1 >> 24) & 0xff) : d*((g1 >> 24) & 0xff));
    o.z = dequant_pack_half2((signs &  16) ? -d*(g2 & 0xff)         : d*(g2 & 0xff),
                             (signs &  32) ? -d*((g2 >>  8) & 0xff) : d*((g2 >>  8) & 0xff));
    o.w = dequant_pack_half2((signs &  64) ? -d*((g2 >> 16) & 0xff) : d*((g2 >> 16) & 0xff),
                             (signs & 128) ? -d*((g2 >> 24) & 0xff) : d*((g2 >> 24) & 0xff));

    *reinterpret_cast<uint4 *>(yy + iblk*QK_K + 8*t) = o;
}

template <int BPB>
static __global__ void dequantize_block_iq2_s_f16(const void * __restrict__ vx, half * __restrict__ yy, const int64_t nb) {
    DEQUANT_FAST_8V(BPB, iblk, t, il, ib)

    const block_iq2_s * x = (const block_iq2_s *) vx + iblk;
    const uint2 g = *reinterpret_cast<const uint2 *>(
        iq2s_grid + (x->qs[4*ib + il] | ((x->qh[ib] << (8 - 2*il)) & 0x300)));
    const float d = (float) x->d * (0.5f + ((x->scales[ib] >> 4*(il/2)) & 0xf)) * 0.25f;
    const uint8_t signs = x->qs[QK_K/8 + 4*ib + il];

    uint4 o;
    o.x = dequant_pack_half2((signs &   1) ? -d*(g.x & 0xff)         : d*(g.x & 0xff),
                             (signs &   2) ? -d*((g.x >>  8) & 0xff) : d*((g.x >>  8) & 0xff));
    o.y = dequant_pack_half2((signs &   4) ? -d*((g.x >> 16) & 0xff) : d*((g.x >> 16) & 0xff),
                             (signs &   8) ? -d*((g.x >> 24) & 0xff) : d*((g.x >> 24) & 0xff));
    o.z = dequant_pack_half2((signs &  16) ? -d*(g.y & 0xff)         : d*(g.y & 0xff),
                             (signs &  32) ? -d*((g.y >>  8) & 0xff) : d*((g.y >>  8) & 0xff));
    o.w = dequant_pack_half2((signs &  64) ? -d*((g.y >> 16) & 0xff) : d*((g.y >> 16) & 0xff),
                             (signs & 128) ? -d*((g.y >> 24) & 0xff) : d*((g.y >> 24) & 0xff));

    *reinterpret_cast<uint4 *>(yy + iblk*QK_K + 8*t) = o;
}

static __device__ __forceinline__ uint32_t load_uint32_b2(const void * p) {
    const uint16_t * p16 = reinterpret_cast<const uint16_t *>(p);
    return static_cast<uint32_t>(p16[0]) | (static_cast<uint32_t>(p16[1]) << 16);
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
static __device__ __forceinline__ uint32_t dequant_iq4nl_pair_f16_volta(
        uint8_t i0, uint8_t i1, const half2 d_h2, const half2 neg_1152) {
    const uint32_t u = ((uint32_t) (uint8_t) (kvalues_iq4nl[i0] ^ (int8_t) 0x80)) |
                       (((uint32_t) (uint8_t) (kvalues_iq4nl[i1] ^ (int8_t) 0x80)) << 8);
    const uint32_t p = __byte_perm(u, 0x64006400u, 0x7170);
    const half2    h = __hmul2(d_h2, __hadd2(reinterpret_cast<const half2 &>(p), neg_1152));
    return reinterpret_cast<const uint32_t &>(h);
}
#endif

// 16 values per thread, 16 threads per 256-value block: two 16 B stores.
template <int BPB>
static __global__ void dequantize_block_iq4_xs_f16(const void * __restrict__ vx, half * __restrict__ yy, const int64_t nb) {
    const int64_t iblk = (int64_t) blockIdx.x * BPB + (threadIdx.x / 16);
    if (iblk >= nb) {
        return;
    }
    const int t     = threadIdx.x % 16;
    const int ib    = t / 2;
    const int half_ = t % 2;

    const block_iq4_xs * x = (const block_iq4_xs *) vx + iblk;
    const uint8_t * q4 = x->qs + 16*ib + 8*half_;
    const float d = (float) x->d * ((((x->scales_l[ib/2] >> 4*(ib%2)) & 0xf) |
        (((x->scales_h >> 2*ib) & 3) << 4)) - 32);

    uint4 lo, hi;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    const uint32_t w0 = load_uint32_b2(q4 + 0);
    const uint32_t w1 = load_uint32_b2(q4 + 4);
    const half2 d_h2     = __float2half2_rn(d);
    const half2 neg_1152 = __float2half2_rn(-1152.0f);
    lo.x = dequant_iq4nl_pair_f16_volta((w0 >>  0) & 0xf, (w0 >>  8) & 0xf, d_h2, neg_1152);
    lo.y = dequant_iq4nl_pair_f16_volta((w0 >> 16) & 0xf, (w0 >> 24) & 0xf, d_h2, neg_1152);
    lo.z = dequant_iq4nl_pair_f16_volta((w1 >>  0) & 0xf, (w1 >>  8) & 0xf, d_h2, neg_1152);
    lo.w = dequant_iq4nl_pair_f16_volta((w1 >> 16) & 0xf, (w1 >> 24) & 0xf, d_h2, neg_1152);
    hi.x = dequant_iq4nl_pair_f16_volta((w0 >>  4) & 0xf, (w0 >> 12) & 0xf, d_h2, neg_1152);
    hi.y = dequant_iq4nl_pair_f16_volta((w0 >> 20) & 0xf, (w0 >> 28) & 0xf, d_h2, neg_1152);
    hi.z = dequant_iq4nl_pair_f16_volta((w1 >>  4) & 0xf, (w1 >> 12) & 0xf, d_h2, neg_1152);
    hi.w = dequant_iq4nl_pair_f16_volta((w1 >> 20) & 0xf, (w1 >> 28) & 0xf, d_h2, neg_1152);
#else
    lo.x = dequant_pack_half2(d*kvalues_iq4nl[q4[0] & 0xf], d*kvalues_iq4nl[q4[1] & 0xf]);
    lo.y = dequant_pack_half2(d*kvalues_iq4nl[q4[2] & 0xf], d*kvalues_iq4nl[q4[3] & 0xf]);
    lo.z = dequant_pack_half2(d*kvalues_iq4nl[q4[4] & 0xf], d*kvalues_iq4nl[q4[5] & 0xf]);
    lo.w = dequant_pack_half2(d*kvalues_iq4nl[q4[6] & 0xf], d*kvalues_iq4nl[q4[7] & 0xf]);
    hi.x = dequant_pack_half2(d*kvalues_iq4nl[q4[0] >>  4], d*kvalues_iq4nl[q4[1] >>  4]);
    hi.y = dequant_pack_half2(d*kvalues_iq4nl[q4[2] >>  4], d*kvalues_iq4nl[q4[3] >>  4]);
    hi.z = dequant_pack_half2(d*kvalues_iq4nl[q4[4] >>  4], d*kvalues_iq4nl[q4[5] >>  4]);
    hi.w = dequant_pack_half2(d*kvalues_iq4nl[q4[6] >>  4], d*kvalues_iq4nl[q4[7] >>  4]);
#endif

    half * dst = yy + iblk*QK_K + 32*ib + 8*half_;
    *reinterpret_cast<uint4 *>(dst)      = lo;
    *reinterpret_cast<uint4 *>(dst + 16) = hi;
}

#define DEQUANT_FAST_8V_SIMPLE(BPB, iblk, t)                     \
    const int64_t iblk = (int64_t) blockIdx.x * BPB + (threadIdx.x / 32); \
    if (iblk >= nb) {                                             \
        return;                                                   \
    }                                                             \
    const int t  = threadIdx.x % 32;

template <int BPB>
static __global__ void dequantize_block_q4_K_f16(const void * __restrict__ vx, half * __restrict__ yy, const int64_t nb) {
    DEQUANT_FAST_8V_SIMPLE(BPB, iblk, t)

    const block_q4_K * x = (const block_q4_K *) vx + iblk;
    const float dall = __low2float(x->dm);
    const float dmin = __high2float(x->dm);

    const int is = t / 4; // 0..7
    uint8_t sc, m;
    get_scale_min_k4(is, x->scales, sc, m);
    const float d = dall * (float)sc;
    const float min_val = dmin * (float)m;

    const int q_base = (is / 2) * 32;
    const int sub = t % 4; // 0..3
    const int l = sub * 8; // 0, 8, 16, 24
    const uint8_t * q_ptr = x->qs + q_base + l;
    const int shift = (is & 1) ? 4 : 0;

    const uint32_t q0 = *reinterpret_cast<const uint32_t *>(q_ptr + 0);
    const uint32_t q1 = *reinterpret_cast<const uint32_t *>(q_ptr + 4);

    uint4 o;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    // Volta/post-Volta fast in-register 4-bit nibble -> half2 dequantizer using
    // prmt.b32 (__byte_perm) + lop3.b32 with IEEE-754 FP16 magic constant 0x64006400u (1024.0h).
    const uint32_t s0 = q0 >> shift;
    const uint32_t s1 = q1 >> shift;
    const uint32_t magic = 0x64006400u;

    uint32_t p0 = __byte_perm(s0, magic, 0x7170);
    uint32_t p1 = __byte_perm(s0, magic, 0x7372);
    uint32_t p2 = __byte_perm(s1, magic, 0x7170);
    uint32_t p3 = __byte_perm(s1, magic, 0x7372);
    asm("lop3.b32 %0, %0, 0x000f000f, 0x64006400, 0xea;" : "+r"(p0));
    asm("lop3.b32 %0, %0, 0x000f000f, 0x64006400, 0xea;" : "+r"(p1));
    asm("lop3.b32 %0, %0, 0x000f000f, 0x64006400, 0xea;" : "+r"(p2));
    asm("lop3.b32 %0, %0, 0x000f000f, 0x64006400, 0xea;" : "+r"(p3));

    const half2 neg_1024 = __float2half2_rn(-1024.0f);
    const half2 d_h2     = __float2half2_rn(d);
    const half2 neg_m_h2 = __float2half2_rn(-min_val);

    const half2 h0 = __hfma2(d_h2, __hadd2(reinterpret_cast<const half2 &>(p0), neg_1024), neg_m_h2);
    const half2 h1 = __hfma2(d_h2, __hadd2(reinterpret_cast<const half2 &>(p1), neg_1024), neg_m_h2);
    const half2 h2 = __hfma2(d_h2, __hadd2(reinterpret_cast<const half2 &>(p2), neg_1024), neg_m_h2);
    const half2 h3 = __hfma2(d_h2, __hadd2(reinterpret_cast<const half2 &>(p3), neg_1024), neg_m_h2);

    o.x = reinterpret_cast<const uint32_t &>(h0);
    o.y = reinterpret_cast<const uint32_t &>(h1);
    o.z = reinterpret_cast<const uint32_t &>(h2);
    o.w = reinterpret_cast<const uint32_t &>(h3);
#else
    o.x = dequant_pack_half2(d * (float)((q0 >> (shift +  0)) & 0x0F) - min_val,
                             d * (float)((q0 >> (shift +  8)) & 0x0F) - min_val);
    o.y = dequant_pack_half2(d * (float)((q0 >> (shift + 16)) & 0x0F) - min_val,
                             d * (float)((q0 >> (shift + 24)) & 0x0F) - min_val);
    o.z = dequant_pack_half2(d * (float)((q1 >> (shift +  0)) & 0x0F) - min_val,
                             d * (float)((q1 >> (shift +  8)) & 0x0F) - min_val);
    o.w = dequant_pack_half2(d * (float)((q1 >> (shift + 16)) & 0x0F) - min_val,
                             d * (float)((q1 >> (shift + 24)) & 0x0F) - min_val);
#endif

    *reinterpret_cast<uint4 *>(yy + iblk*QK_K + 8*t) = o;
}

template <int BPB>
static __global__ void dequantize_block_q5_K_f16(const void * __restrict__ vx, half * __restrict__ yy, const int64_t nb) {
    DEQUANT_FAST_8V_SIMPLE(BPB, iblk, t)

    const block_q5_K * x = (const block_q5_K *) vx + iblk;
    const float dall = __low2float(x->dm);
    const float dmin = __high2float(x->dm);

    const int is = t / 4; // 0..7
    uint8_t sc, m;
    get_scale_min_k4(is, x->scales, sc, m);
    const float d = dall * (float)sc;
    const float min_val = dmin * (float)m;

    const int q_base = (is / 2) * 32;
    const int sub = t % 4; // 0..3
    const int l = sub * 8; // 0, 8, 16, 24
    const uint8_t * ql_ptr = x->qs + q_base + l;
    const uint8_t * qh_ptr = x->qh + l;
    const int shift = (is & 1) ? 4 : 0;
    const uint8_t hm = 1 << is;

    const uint32_t q0 = *reinterpret_cast<const uint32_t *>(ql_ptr + 0);
    const uint32_t q1 = *reinterpret_cast<const uint32_t *>(ql_ptr + 4);
    const uint32_t qh0 = *reinterpret_cast<const uint32_t *>(qh_ptr + 0);
    const uint32_t qh1 = *reinterpret_cast<const uint32_t *>(qh_ptr + 4);

    uint4 o;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    const uint32_t v0    = ((q0 >> shift) & 0x0F0F0F0Fu) | (((qh0 >> is) & 0x01010101u) << 4);
    const uint32_t v1    = ((q1 >> shift) & 0x0F0F0F0Fu) | (((qh1 >> is) & 0x01010101u) << 4);
    const uint32_t magic = 0x64006400u;

    const uint32_t p0 = __byte_perm(v0, magic, 0x7170);
    const uint32_t p1 = __byte_perm(v0, magic, 0x7372);
    const uint32_t p2 = __byte_perm(v1, magic, 0x7170);
    const uint32_t p3 = __byte_perm(v1, magic, 0x7372);

    const half2 neg_1024 = __float2half2_rn(-1024.0f);
    const half2 d_h2     = __float2half2_rn(d);
    const half2 neg_m_h2 = __float2half2_rn(-min_val);

    const half2 h0 = __hfma2(d_h2, __hadd2(reinterpret_cast<const half2 &>(p0), neg_1024), neg_m_h2);
    const half2 h1 = __hfma2(d_h2, __hadd2(reinterpret_cast<const half2 &>(p1), neg_1024), neg_m_h2);
    const half2 h2 = __hfma2(d_h2, __hadd2(reinterpret_cast<const half2 &>(p2), neg_1024), neg_m_h2);
    const half2 h3 = __hfma2(d_h2, __hadd2(reinterpret_cast<const half2 &>(p3), neg_1024), neg_m_h2);

    o.x = reinterpret_cast<const uint32_t &>(h0);
    o.y = reinterpret_cast<const uint32_t &>(h1);
    o.z = reinterpret_cast<const uint32_t &>(h2);
    o.w = reinterpret_cast<const uint32_t &>(h3);
#else
    float val[8];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint8_t ql_val0 = (q0 >> (k * 8)) & 0xFF;
        const uint8_t qh_val0 = (qh0 >> (k * 8)) & 0xFF;
        const int q_val0 = ((ql_val0 >> shift) & 0x0F) + (qh_val0 & hm ? 16 : 0);
        val[k] = d * (float) q_val0 - min_val;

        const uint8_t ql_val1 = (q1 >> (k * 8)) & 0xFF;
        const uint8_t qh_val1 = (qh1 >> (k * 8)) & 0xFF;
        const int q_val1 = ((ql_val1 >> shift) & 0x0F) + (qh_val1 & hm ? 16 : 0);
        val[k + 4] = d * (float) q_val1 - min_val;
    }

    o.x = dequant_pack_half2(val[0], val[1]);
    o.y = dequant_pack_half2(val[2], val[3]);
    o.z = dequant_pack_half2(val[4], val[5]);
    o.w = dequant_pack_half2(val[6], val[7]);
#endif

    *reinterpret_cast<uint4 *>(yy + iblk*QK_K + 8*t) = o;
}

template <int BPB>
static __global__ void dequantize_block_q6_K_f16(const void * __restrict__ vx, half * __restrict__ yy, const int64_t nb) {
    DEQUANT_FAST_8V_SIMPLE(BPB, iblk, t)

    const block_q6_K * x = (const block_q6_K *) vx + iblk;
    const float d = x->d;

    const int half_idx  = t / 16;        // 0 or 1
    const int t_in_half = t % 16;        // 0..15
    const int chunk     = t_in_half / 4; // 0..3
    const int sub       = t_in_half % 4; // 0..3
    const int l         = sub * 8;       // 0, 8, 16, 24

    const uint8_t * ql_half = x->ql + half_idx * 64;
    const uint8_t * qh_half = x->qh + half_idx * 32;

    const int ql_base  = (chunk & 1) ? 32 : 0;
    const int ql_shift = (chunk & 2) ? 4 : 0;
    const int qh_shift = chunk * 2;

    const uint8_t * ql_ptr = ql_half + ql_base + l;
    const uint8_t * qh_ptr = qh_half + l;

    const float d_sc = d * (float) x->scales[t / 2];

    const uint32_t ql_w0 = load_uint32_b2(ql_ptr + 0);
    const uint32_t ql_w1 = load_uint32_b2(ql_ptr + 4);
    const uint32_t qh_w0 = load_uint32_b2(qh_ptr + 0);
    const uint32_t qh_w1 = load_uint32_b2(qh_ptr + 4);

    uint4 o;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    const uint32_t v0    = ((ql_w0 >> ql_shift) & 0x0F0F0F0Fu) | (((qh_w0 >> qh_shift) & 0x03030303u) << 4);
    const uint32_t v1    = ((ql_w1 >> ql_shift) & 0x0F0F0F0Fu) | (((qh_w1 >> qh_shift) & 0x03030303u) << 4);
    const uint32_t magic = 0x64006400u;

    const uint32_t p0 = __byte_perm(v0, magic, 0x7170);
    const uint32_t p1 = __byte_perm(v0, magic, 0x7372);
    const uint32_t p2 = __byte_perm(v1, magic, 0x7170);
    const uint32_t p3 = __byte_perm(v1, magic, 0x7372);

    const half2 neg_1056 = __float2half2_rn(-1056.0f);
    const half2 d_h2     = __float2half2_rn(d_sc);

    const half2 h0 = __hmul2(d_h2, __hadd2(reinterpret_cast<const half2 &>(p0), neg_1056));
    const half2 h1 = __hmul2(d_h2, __hadd2(reinterpret_cast<const half2 &>(p1), neg_1056));
    const half2 h2 = __hmul2(d_h2, __hadd2(reinterpret_cast<const half2 &>(p2), neg_1056));
    const half2 h3 = __hmul2(d_h2, __hadd2(reinterpret_cast<const half2 &>(p3), neg_1056));

    o.x = reinterpret_cast<const uint32_t &>(h0);
    o.y = reinterpret_cast<const uint32_t &>(h1);
    o.z = reinterpret_cast<const uint32_t &>(h2);
    o.w = reinterpret_cast<const uint32_t &>(h3);
#else
    float val[8];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint8_t ql0 = (ql_w0 >> (k * 8)) & 0xFF;
        const uint8_t qh0 = (qh_w0 >> (k * 8)) & 0xFF;
        const int8_t q_val0 = (int8_t)(((ql0 >> ql_shift) & 0x0F) | (((qh0 >> qh_shift) & 3) << 4)) - 32;
        val[k] = d_sc * (float) q_val0;

        const uint8_t ql1 = (ql_w1 >> (k * 8)) & 0xFF;
        const uint8_t qh1 = (qh_w1 >> (k * 8)) & 0xFF;
        const int8_t q_val1 = (int8_t)(((ql1 >> ql_shift) & 0x0F) | (((qh1 >> qh_shift) & 3) << 4)) - 32;
        val[k + 4] = d_sc * (float) q_val1;
    }

    o.x = dequant_pack_half2(val[0], val[1]);
    o.y = dequant_pack_half2(val[2], val[3]);
    o.z = dequant_pack_half2(val[4], val[5]);
    o.w = dequant_pack_half2(val[6], val[7]);
#endif

    *reinterpret_cast<uint4 *>(yy + iblk*QK_K + 8*t) = o;
}

template <int BPB>
static __global__ void dequantize_block_q2_K_f16(const void * __restrict__ vx, half * __restrict__ yy, const int64_t nb) {
    DEQUANT_FAST_8V_SIMPLE(BPB, iblk, t)

    const block_q2_K * x = (const block_q2_K *) vx + iblk;
    const float dall = __low2float(x->dm);
    const float dmin = __high2float(x->dm);

    const int n         = t / 16;        // 0 or 1
    const int t_in_half = t % 16;        // 0..15
    const int chunk     = t_in_half / 4; // 0..3
    const int sub       = t_in_half % 4; // 0..3
    const int l         = sub * 8;       // 0, 8, 16, 24

    const int is    = 8 * n + 2 * chunk + (l / 16);
    const int shift = 2 * chunk;
    const uint8_t sc_byte = x->scales[is];
    const float d       = dall * (float) (sc_byte & 0x0F);
    const float min_val = dmin * (float) (sc_byte >> 4);

    const uint8_t * q_ptr = x->qs + 32 * n + l;
    const uint32_t q0 = *reinterpret_cast<const uint32_t *>(q_ptr + 0);
    const uint32_t q1 = *reinterpret_cast<const uint32_t *>(q_ptr + 4);

    uint4 o;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    const uint32_t v0    = (q0 >> shift) & 0x03030303u;
    const uint32_t v1    = (q1 >> shift) & 0x03030303u;
    const uint32_t magic = 0x64006400u;

    const uint32_t p0 = __byte_perm(v0, magic, 0x7170);
    const uint32_t p1 = __byte_perm(v0, magic, 0x7372);
    const uint32_t p2 = __byte_perm(v1, magic, 0x7170);
    const uint32_t p3 = __byte_perm(v1, magic, 0x7372);

    const half2 neg_1024 = __float2half2_rn(-1024.0f);
    const half2 d_h2     = __float2half2_rn(d);
    const half2 neg_m_h2 = __float2half2_rn(-min_val);

    const half2 h0 = __hfma2(d_h2, __hadd2(reinterpret_cast<const half2 &>(p0), neg_1024), neg_m_h2);
    const half2 h1 = __hfma2(d_h2, __hadd2(reinterpret_cast<const half2 &>(p1), neg_1024), neg_m_h2);
    const half2 h2 = __hfma2(d_h2, __hadd2(reinterpret_cast<const half2 &>(p2), neg_1024), neg_m_h2);
    const half2 h3 = __hfma2(d_h2, __hadd2(reinterpret_cast<const half2 &>(p3), neg_1024), neg_m_h2);

    o.x = reinterpret_cast<const uint32_t &>(h0);
    o.y = reinterpret_cast<const uint32_t &>(h1);
    o.z = reinterpret_cast<const uint32_t &>(h2);
    o.w = reinterpret_cast<const uint32_t &>(h3);
#else
    float val[8];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint8_t qv0 = (q0 >> (k * 8)) & 0xFF;
        val[k + 0] = d * (float) ((qv0 >> shift) & 3) - min_val;

        const uint8_t qv1 = (q1 >> (k * 8)) & 0xFF;
        val[k + 4] = d * (float) ((qv1 >> shift) & 3) - min_val;
    }

    o.x = dequant_pack_half2(val[0], val[1]);
    o.y = dequant_pack_half2(val[2], val[3]);
    o.z = dequant_pack_half2(val[4], val[5]);
    o.w = dequant_pack_half2(val[6], val[7]);
#endif

    *reinterpret_cast<uint4 *>(yy + iblk * QK_K + 8 * t) = o;
}

template <int BPB>
static __global__ void dequantize_block_q3_K_f16(const void * __restrict__ vx, half * __restrict__ yy, const int64_t nb) {
    DEQUANT_FAST_8V_SIMPLE(BPB, iblk, t)

    const block_q3_K * x = (const block_q3_K *) vx + iblk;
    const float d_all = x->d;

    const int n         = t / 16;        // 0 or 1
    const int t_in_half = t % 16;        // 0..15
    const int j         = t_in_half / 4; // 0..3
    const int sub       = t_in_half % 4; // 0..3
    const int l         = sub * 8;       // 0, 8, 16, 24

    const int is    = 8 * n + 2 * j + (l / 16);
    const int shift = 2 * j;
    const int m_shift = 4 * n + j;
    const uint8_t m = 1 << m_shift;

    const int8_t us =
        is <  4 ? (x->scales[is - 0] & 0xF) | (((x->scales[is + 8] >> 0) & 3) << 4) :
        is <  8 ? (x->scales[is - 0] & 0xF) | (((x->scales[is + 4] >> 2) & 3) << 4) :
        is < 12 ? (x->scales[is - 8] >>  4) | (((x->scales[is + 0] >> 4) & 3) << 4) :
                  (x->scales[is - 8] >>  4) | (((x->scales[is - 4] >> 6) & 3) << 4);
    const float dl = d_all * (float) (us - 32);

    const uint8_t * q_ptr  = x->qs + 32 * n + l;
    const uint8_t * hm_ptr = x->hmask + l;
    const uint32_t q0  = load_uint32_b2(q_ptr  + 0);
    const uint32_t q1  = load_uint32_b2(q_ptr  + 4);
    const uint32_t hm0 = load_uint32_b2(hm_ptr + 0);
    const uint32_t hm1 = load_uint32_b2(hm_ptr + 4);

    uint4 o;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    const uint32_t v0    = ((q0 >> shift) & 0x03030303u) | (((hm0 >> m_shift) & 0x01010101u) << 2);
    const uint32_t v1    = ((q1 >> shift) & 0x03030303u) | (((hm1 >> m_shift) & 0x01010101u) << 2);
    const uint32_t magic = 0x64006400u;

    const uint32_t p0 = __byte_perm(v0, magic, 0x7170);
    const uint32_t p1 = __byte_perm(v0, magic, 0x7372);
    const uint32_t p2 = __byte_perm(v1, magic, 0x7170);
    const uint32_t p3 = __byte_perm(v1, magic, 0x7372);

    const half2 neg_1028 = __float2half2_rn(-1028.0f);
    const half2 dl_h2    = __float2half2_rn(dl);

    const half2 h0 = __hmul2(dl_h2, __hadd2(reinterpret_cast<const half2 &>(p0), neg_1028));
    const half2 h1 = __hmul2(dl_h2, __hadd2(reinterpret_cast<const half2 &>(p1), neg_1028));
    const half2 h2 = __hmul2(dl_h2, __hadd2(reinterpret_cast<const half2 &>(p2), neg_1028));
    const half2 h3 = __hmul2(dl_h2, __hadd2(reinterpret_cast<const half2 &>(p3), neg_1028));

    o.x = reinterpret_cast<const uint32_t &>(h0);
    o.y = reinterpret_cast<const uint32_t &>(h1);
    o.z = reinterpret_cast<const uint32_t &>(h2);
    o.w = reinterpret_cast<const uint32_t &>(h3);
#else
    float val[8];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint8_t qv0 = (q0  >> (k * 8)) & 0xFF;
        const uint8_t hv0 = (hm0 >> (k * 8)) & 0xFF;
        val[k + 0] = dl * (float) ((int8_t) ((qv0 >> shift) & 3) - ((hv0 & m) ? 0 : 4));

        const uint8_t qv1 = (q1  >> (k * 8)) & 0xFF;
        const uint8_t hv1 = (hm1 >> (k * 8)) & 0xFF;
        val[k + 4] = dl * (float) ((int8_t) ((qv1 >> shift) & 3) - ((hv1 & m) ? 0 : 4));
    }

    o.x = dequant_pack_half2(val[0], val[1]);
    o.y = dequant_pack_half2(val[2], val[3]);
    o.z = dequant_pack_half2(val[4], val[5]);
    o.w = dequant_pack_half2(val[6], val[7]);
#endif

    *reinterpret_cast<uint4 *>(yy + iblk * QK_K + 8 * t) = o;
}

template <int qk, int qr, dequantize_kernel_t dequantize_kernel, typename dst_t>
static void dequantize_block_cuda(const void * vx, dst_t * y,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t s01, const int64_t s02, const int64_t s03, cudaStream_t stream) {
    const int64_t ne0203 = ne02*ne03;
    const uint3 ne02_fdv = init_fastdiv_values(ne02);
    const dim3 num_blocks((ne00 + 2*CUDA_DEQUANTIZE_BLOCK_SIZE - 1) / (2*CUDA_DEQUANTIZE_BLOCK_SIZE), (int)std::min(ne01, (int64_t)65535), (int)std::min(ne0203, (int64_t)65535));
    dequantize_block<qk, qr, dequantize_kernel><<<num_blocks, CUDA_DEQUANTIZE_BLOCK_SIZE, 0, stream>>>
        (vx, y, ne00, ne01, ne0203, ne02_fdv, s01, s02, s03);
}

template<typename dst_t>
static void dequantize_block_iq4_nl_nc_cuda(const void * vx, dst_t * y,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t s01, const int64_t s02, const int64_t s03, cudaStream_t stream) {
    const int64_t ne0203 = ne02*ne03;
    const uint3 ne02_fdv = init_fastdiv_values(ne02);
    const dim3 num_blocks(
        (unsigned int) ((ne00 + QK_K - 1) / QK_K),
        (unsigned int) std::min(ne01, (int64_t) 65535),
        (unsigned int) std::min(ne0203, (int64_t) 65535));
    dequantize_block_iq4_nl_nc<<<num_blocks, 32, 0, stream>>>(
        vx, y, ne00, ne01, ne0203, ne02_fdv, s01, s02, s03);
}

template <int qk, int qr, dequantize_kernel_t dequantize_kernel, typename dst_t>
static void dequantize_block_cont_cuda(const void * __restrict__ vx, dst_t * __restrict__ y, const int64_t k, cudaStream_t stream) {
    dequantize_block_cuda<qk, qr, dequantize_kernel, dst_t>(vx, y, k, 1, 1, 1, k/qk, k/qk, k/qk, stream);
}

static void dequantize_block_q8_0_f16_cuda(const void * __restrict__ vx, half * __restrict__ y, const int64_t k, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_Q8_0_NE_ALIGN - 1) / CUDA_Q8_0_NE_ALIGN;
    if (k % CUDA_Q8_0_NE_ALIGN == 0) {
        const bool need_check = false;
        dequantize_block_q8_0_f16<need_check, false><<<num_blocks, WARP_SIZE, 0, stream>>>(vx, y, k, nullptr, 0);
    } else {
        const bool need_check = true;
        dequantize_block_q8_0_f16<need_check, false><<<num_blocks, WARP_SIZE, 0, stream>>>(vx, y, k, nullptr, 0);
    }
}

// for ne01 contiguous rows of ne00 elements, converts only the rows in rows[0..n_rows) and row 0
static void dequantize_block_q8_0_f16_rows_cuda(const void * vx, half * y, const int64_t ne00, const int64_t ne01,
        const int32_t * rows, const int64_t n_rows, cudaStream_t stream) {
    const int64_t nparts     = (ne00 + CUDA_Q8_0_NE_ALIGN - 1) / CUDA_Q8_0_NE_ALIGN;
    const int64_t nparts_all = (ne00*ne01 + CUDA_Q8_0_NE_ALIGN - 1) / CUDA_Q8_0_NE_ALIGN;
    // convert all of the data if that needs fewer blocks (not elements), so this never launches more blocks than the full conversion
    // the kernel reads int so a row has to start at a multiple of sizeof(int)
    if ((n_rows + 1)*nparts >= nparts_all || nparts > 65535 || (ne00/QK8_0*sizeof(block_q8_0)) % sizeof(int) != 0) {
        dequantize_block_q8_0_f16_cuda(vx, y, ne00*ne01, stream);
        return;
    }
    const dim3 num_blocks(n_rows + 1, nparts, 1);
    if (ne00 % CUDA_Q8_0_NE_ALIGN == 0) {
        const bool need_check = false;
        dequantize_block_q8_0_f16<need_check, true><<<num_blocks, WARP_SIZE, 0, stream>>>(vx, y, ne00, rows, n_rows);
    } else {
        const bool need_check = true;
        dequantize_block_q8_0_f16<need_check, true><<<num_blocks, WARP_SIZE, 0, stream>>>(vx, y, ne00, rows, n_rows);
    }
}

template<typename dst_t>
static void dequantize_row_q2_K_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    if constexpr (std::is_same_v<dst_t, half>) {
        if (nb > 0 && k % QK_K == 0 && (reinterpret_cast<uintptr_t>(y) & 15) == 0 && (reinterpret_cast<uintptr_t>(vx) & 3) == 0) {
            constexpr int BPB = 8;
            dequantize_block_q2_K_f16<BPB><<<(nb + BPB - 1)/BPB, 32*BPB, 0, stream>>>(vx, (half *) y, nb);
            return;
        }
    }
    dequantize_block_q2_K<<<nb, 64, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_q3_K_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    if constexpr (std::is_same_v<dst_t, half>) {
        if (nb > 0 && k % QK_K == 0 && (reinterpret_cast<uintptr_t>(y) & 15) == 0 && (reinterpret_cast<uintptr_t>(vx) & 1) == 0) {
            constexpr int BPB = 8;
            dequantize_block_q3_K_f16<BPB><<<(nb + BPB - 1)/BPB, 32*BPB, 0, stream>>>(vx, (half *) y, nb);
            return;
        }
    }
    dequantize_block_q3_K<<<nb, 64, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_q4_0_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb32 = k / 32;
    const int nb = (k + 255) / 256;
    dequantize_block_q4_0<<<nb, 32, 0, stream>>>(vx, y, nb32);
}

template<typename dst_t>
static void dequantize_row_q4_1_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb32 = k / 32;
    const int nb = (k + 255) / 256;
    dequantize_block_q4_1<<<nb, 32, 0, stream>>>(vx, y, nb32);
}

template<typename dst_t>
static void dequantize_row_q4_K_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    if constexpr (std::is_same_v<dst_t, half>) {
        if (nb > 0 && k % QK_K == 0 && (reinterpret_cast<uintptr_t>(y) & 15) == 0) {
            constexpr int BPB = 8;
            dequantize_block_q4_K_f16<BPB><<<(nb + BPB - 1)/BPB, 32*BPB, 0, stream>>>(vx, (half *) y, nb);
            return;
        }
    }
    dequantize_block_q4_K<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_q5_K_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    if constexpr (std::is_same_v<dst_t, half>) {
        if (nb > 0 && k % QK_K == 0 && (reinterpret_cast<uintptr_t>(y) & 15) == 0) {
            constexpr int BPB = 8;
            dequantize_block_q5_K_f16<BPB><<<(nb + BPB - 1)/BPB, 32*BPB, 0, stream>>>(vx, (half *) y, nb);
            return;
        }
    }
    dequantize_block_q5_K<<<nb, 64, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_q6_K_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    if constexpr (std::is_same_v<dst_t, half>) {
        if (nb > 0 && k % QK_K == 0 && (reinterpret_cast<uintptr_t>(y) & 15) == 0) {
            constexpr int BPB = 8;
            dequantize_block_q6_K_f16<BPB><<<(nb + BPB - 1)/BPB, 32*BPB, 0, stream>>>(vx, (half *) y, nb);
            return;
        }
    }
    dequantize_block_q6_K<<<nb, 64, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq2_xxs_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_iq2_xxs<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq2_xs_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_iq2_xs<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq2_s_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    if constexpr (std::is_same_v<dst_t, half>) {
        if (nb > 0 && (reinterpret_cast<uintptr_t>(y) & 15) == 0) {
            constexpr int BPB = 8;
            dequantize_block_iq2_s_f16<BPB><<<(nb + BPB - 1)/BPB, 32*BPB, 0, stream>>>(vx, (half *) y, nb);
            return;
        }
    }
    dequantize_block_iq2_s<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq3_xxs_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    if constexpr (std::is_same_v<dst_t, half>) {
        if (nb > 0 && (reinterpret_cast<uintptr_t>(y) & 15) == 0) {
            constexpr int BPB = 8;
            dequantize_block_iq3_xxs_f16<BPB><<<(nb + BPB - 1)/BPB, 32*BPB, 0, stream>>>(vx, (half *) y, nb);
            return;
        }
    }
    dequantize_block_iq3_xxs<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq3_s_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    if constexpr (std::is_same_v<dst_t, half>) {
        if (nb > 0 && (reinterpret_cast<uintptr_t>(y) & 15) == 0) {
            constexpr int BPB = 8;
            dequantize_block_iq3_s_f16<BPB><<<(nb + BPB - 1)/BPB, 32*BPB, 0, stream>>>(vx, (half *) y, nb);
            return;
        }
    }
    dequantize_block_iq3_s<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq1_s_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_iq1_s<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq4_nl_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb32 = k / QK4_NL;
    const int nb = (k + QK_K - 1) / QK_K;
    dequantize_block_iq4_nl<<<nb, 32, 0, stream>>>(vx, y, nb32);
}

template<typename dst_t>
static void dequantize_row_iq1_m_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_iq1_m<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq4_xs_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = (k + QK_K - 1) / QK_K;
    if constexpr (std::is_same_v<dst_t, half>) {
        if (nb > 0 && k % QK_K == 0 && (reinterpret_cast<uintptr_t>(y) & 15) == 0) {
            constexpr int BPB = 8;
            dequantize_block_iq4_xs_f16<BPB><<<(nb + BPB - 1)/BPB, 16*BPB, 0, stream>>>(vx, (half *) y, nb);
            return;
        }
    }
    dequantize_block_iq4_xs<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_mxfp4_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = (k + QK_K - 1) / QK_K;
    dequantize_block_mxfp4<<<nb, 32, 0, stream>>>(vx, y);
}

template <typename dst_t>
static __global__ void dequantize_block_nvfp4(
        const void * __restrict__ vx,
        dst_t * __restrict__ yy,
        const int64_t ne) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.y + threadIdx.y;
    const int     tid = threadIdx.x;

    const int64_t base = i * QK_NVFP4;
    if (base >= ne) {
        return;
    }

    const block_nvfp4 * x = (const block_nvfp4 *) vx;
    const block_nvfp4 & xb = x[i];

    const int sub = tid / (QK_NVFP4_SUB / 2);
    const int j = tid % (QK_NVFP4_SUB / 2);

    const float d = ggml_cuda_ue4m3_to_fp32(xb.d[sub]);
    const uint8_t q = xb.qs[sub * (QK_NVFP4_SUB / 2) + j];

    const int64_t y0 = base + sub * QK_NVFP4_SUB + j;
    const int64_t y1 = y0 + QK_NVFP4_SUB / 2;

    yy[y0] = ggml_cuda_cast<dst_t>(d * kvalues_mxfp4[q & 0x0F]);
    yy[y1] = ggml_cuda_cast<dst_t>(d * kvalues_mxfp4[q >> 4]);
}

template <typename dst_t>
static void dequantize_row_nvfp4_cuda(
        const void * vx,
        dst_t * y,
        const int64_t k,
        cudaStream_t stream) {
    GGML_ASSERT(k % QK_NVFP4 == 0);
    const int nb = k / QK_NVFP4;
    dequantize_block_nvfp4<<<(nb + 7)/8, dim3(32, 8), 0, stream>>>(vx, y, k);
}
template <typename src_t, typename dst_t>
static __global__ void convert_unary(
        const void * __restrict__ vx, dst_t * __restrict__ y, const int64_t ne00, const int64_t ne01,
        const int64_t ne0203, const uint3 ne02,
        const int64_t s01, const int64_t s02, const int64_t s03) {
    const int64_t i00 = (int64_t)blockDim.x*blockIdx.x + threadIdx.x;

    if (i00 >= ne00) {
        return;
    }

    const src_t * x = (const src_t *) vx;

    for (int64_t i01 = blockIdx.y; i01 < ne01; i01 += gridDim.y) {
        for (int64_t i0203 = blockIdx.z; i0203 < ne0203; i0203 += gridDim.z) {
            const uint2 dm = fast_div_modulo((uint32_t)i0203, ne02);
            const int64_t i02 = dm.y;
            const int64_t i03 = dm.x;

            const int64_t ix = i03*s03 + i02*s02 + i01*s01 + i00;
            const int64_t iy = (i0203*ne01 + i01)*ne00 + i00;
            y[iy] = ggml_cuda_cast<dst_t>(x[ix]);
        }
    }
}

template <typename T> struct alignas(sizeof(T)*4) cvt_vec4 { T v[4]; };

// four elements per thread, so a warp moves 512B (RDNA) / 1k (CDNA) per load
template <typename src_t, typename dst_t>
static __global__ void convert_unary_cont_vec4(
        const void * __restrict__ vx, dst_t * __restrict__ y, const int64_t k4) {
    const int64_t i = (int64_t)blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k4) {
        return;
    }

    const cvt_vec4<src_t> xv = ((const cvt_vec4<src_t> *) vx)[i];

    cvt_vec4<dst_t> yv;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        yv.v[j] = ggml_cuda_cast<dst_t>(xv.v[j]);
    }

    ((cvt_vec4<dst_t> *) y)[i] = yv;
}

template <typename src_t, typename dst_t>
static void convert_unary_cuda(const void * vx, dst_t * y,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t s01, const int64_t s02, const int64_t s03, cudaStream_t stream) {
    const int64_t ne0203 = ne02*ne03;
    const uint3 ne02_fdv = init_fastdiv_values(ne02);
    const dim3 num_blocks((ne00 + CUDA_DEQUANTIZE_BLOCK_SIZE - 1) / CUDA_DEQUANTIZE_BLOCK_SIZE, (int)std::min(ne01, (int64_t)65535), (int)std::min(ne0203, (int64_t)65535));
    convert_unary<src_t><<<num_blocks, CUDA_DEQUANTIZE_BLOCK_SIZE, 0, stream>>>
        (vx, y, ne00, ne01, ne0203, ne02_fdv, s01, s02, s03);
}

template <typename src_t, typename dst_t>
static void convert_unary_cont_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    if (k % 4 == 0 &&
        (uintptr_t) vx % alignof(cvt_vec4<src_t>) == 0 &&
        (uintptr_t) y  % alignof(cvt_vec4<dst_t>) == 0) {
        const int64_t k4 = k/4;
        const int64_t num_blocks = (k4 + CUDA_DEQUANTIZE_BLOCK_SIZE - 1) / CUDA_DEQUANTIZE_BLOCK_SIZE;
        convert_unary_cont_vec4<src_t, dst_t><<<num_blocks, CUDA_DEQUANTIZE_BLOCK_SIZE, 0, stream>>>(vx, y, k4);
        return;
    }

    convert_unary_cuda<src_t>(vx, y, k, 1, 1, 1, k, k, k, stream);
}

to_bf16_cuda_t ggml_get_to_bf16_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
            return dequantize_block_cont_cuda<QK1_0, QR1_0, dequantize_q1_0>;
        case GGML_TYPE_Q2_0:
            return dequantize_block_cont_cuda<QK2_0, QR2_0, dequantize_q2_0>;
        case GGML_TYPE_PQ2_0:
            return dequantize_block_cont_cuda<QK_PQ2_0, QR_PQ2_0, dequantize_pq2_0>;
        case GGML_TYPE_PTQ1_0:
#if !defined(GGML_USE_HIP)
            return dequantize_row_ptq1_0_cuda;
#else
            return dequantize_block_cont_cuda<QK_PTQ1_0, QR_PTQ1_0, dequantize_ptq1_0>;
#endif
        case GGML_TYPE_TQ1_0:
            return dequantize_block_cont_cuda<QK_K, QR_TQ1_0, dequantize_tq1_0>;
        case GGML_TYPE_TQ2_0:
            return dequantize_block_cont_cuda<QK_K, QR_TQ2_0, dequantize_tq2_0>;
        case GGML_TYPE_Q4_0:
            return dequantize_row_q4_0_cuda;
        case GGML_TYPE_Q4_1:
            return dequantize_row_q4_1_cuda;
        case GGML_TYPE_Q5_0:
            return dequantize_block_cont_cuda<QK5_0, QR5_0, dequantize_q5_0>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_cont_cuda<QK5_1, QR5_1, dequantize_q5_1>;
        case GGML_TYPE_Q8_0:
            return dequantize_block_cont_cuda<QK8_0, QR8_0, dequantize_q8_0>;
        case GGML_TYPE_Q2_K:
            return dequantize_row_q2_K_cuda;
        case GGML_TYPE_Q3_K:
            return dequantize_row_q3_K_cuda;
        case GGML_TYPE_Q4_K:
            return dequantize_row_q4_K_cuda;
        case GGML_TYPE_Q5_K:
            return dequantize_row_q5_K_cuda;
        case GGML_TYPE_Q6_K:
            return dequantize_row_q6_K_cuda;
        case GGML_TYPE_IQ2_XXS:
            return dequantize_row_iq2_xxs_cuda;
        case GGML_TYPE_IQ2_XS:
            return dequantize_row_iq2_xs_cuda;
        case GGML_TYPE_IQ2_S:
            return dequantize_row_iq2_s_cuda;
        case GGML_TYPE_IQ3_XXS:
            return dequantize_row_iq3_xxs_cuda;
        case GGML_TYPE_IQ1_S:
            return dequantize_row_iq1_s_cuda;
        case GGML_TYPE_IQ1_M:
            return dequantize_row_iq1_m_cuda;
        case GGML_TYPE_IQ4_NL:
            return dequantize_row_iq4_nl_cuda;
        case GGML_TYPE_IQ4_XS:
            return dequantize_row_iq4_xs_cuda;
        case GGML_TYPE_IQ3_S:
            return dequantize_row_iq3_s_cuda;
        case GGML_TYPE_MXFP4:
            return dequantize_row_mxfp4_cuda;
        case GGML_TYPE_NVFP4:
            return dequantize_row_nvfp4_cuda;
        case GGML_TYPE_F8_E4M3:
            return convert_unary_cont_cuda<ggml_fp8_e4m3_t>;
        case GGML_TYPE_F32:
            return convert_unary_cont_cuda<float>;
        case GGML_TYPE_F16:
            return convert_unary_cont_cuda<half>;
        default:
            return nullptr;
    }
}

to_fp16_cuda_t ggml_get_to_fp16_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
            return dequantize_block_cont_cuda<QK1_0, QR1_0, dequantize_q1_0>;
        case GGML_TYPE_Q2_0:
            return dequantize_block_cont_cuda<QK2_0, QR2_0, dequantize_q2_0>;
        case GGML_TYPE_PQ2_0:
            return dequantize_block_cont_cuda<QK_PQ2_0, QR_PQ2_0, dequantize_pq2_0>;
        case GGML_TYPE_PTQ1_0:
#if !defined(GGML_USE_HIP)
            return dequantize_row_ptq1_0_cuda;
#else
            return dequantize_block_cont_cuda<QK_PTQ1_0, QR_PTQ1_0, dequantize_ptq1_0>;
#endif
        case GGML_TYPE_TQ1_0:
            return dequantize_block_cont_cuda<QK_K, QR_TQ1_0, dequantize_tq1_0>;
        case GGML_TYPE_TQ2_0:
            return dequantize_block_cont_cuda<QK_K, QR_TQ2_0, dequantize_tq2_0>;
        case GGML_TYPE_Q4_0:
            return dequantize_row_q4_0_cuda;
        case GGML_TYPE_Q4_1:
            return dequantize_row_q4_1_cuda;
        case GGML_TYPE_Q5_0:
            return dequantize_block_cont_cuda<QK5_0, QR5_0, dequantize_q5_0>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_cont_cuda<QK5_1, QR5_1, dequantize_q5_1>;
        case GGML_TYPE_Q6_0:
            return dequantize_block_cont_cuda<QK6_0, QR6_0, dequantize_q6_0>;
        case GGML_TYPE_Q6_1:
            return dequantize_block_cont_cuda<QK6_1, QR6_1, dequantize_q6_1>;
        case GGML_TYPE_Q3_0: // 2-bit-plane layout: float2 dequant covers (iqs, iqs+16), so ratio 2
            return dequantize_block_cont_cuda<QK3_0, 2, dequantize_q3_0>;
        case GGML_TYPE_Q3_1:
            return dequantize_block_cont_cuda<QK3_1, 2, dequantize_q3_1>;
        case GGML_TYPE_Q2_0S:
            return dequantize_block_cont_cuda<QK2_0S, 2, dequantize_q2_0s>;
        case GGML_TYPE_Q2_1:
            return dequantize_block_cont_cuda<QK2_1, 2, dequantize_q2_1>;
        case GGML_TYPE_Q8_0:
            if (fp16_available(ggml_cuda_info().devices[ggml_cuda_get_device()].cc)) {
                return dequantize_block_q8_0_f16_cuda;
            }
            return dequantize_block_cont_cuda<QK8_0, QR8_0, dequantize_q8_0>;
        case GGML_TYPE_Q2_K:
            return dequantize_row_q2_K_cuda;
        case GGML_TYPE_Q3_K:
            return dequantize_row_q3_K_cuda;
        case GGML_TYPE_Q4_K:
            return dequantize_row_q4_K_cuda;
        case GGML_TYPE_Q5_K:
            return dequantize_row_q5_K_cuda;
        case GGML_TYPE_Q6_K:
            return dequantize_row_q6_K_cuda;
        case GGML_TYPE_IQ2_XXS:
            return dequantize_row_iq2_xxs_cuda;
        case GGML_TYPE_IQ2_XS:
            return dequantize_row_iq2_xs_cuda;
        case GGML_TYPE_IQ2_S:
            return dequantize_row_iq2_s_cuda;
        case GGML_TYPE_IQ3_XXS:
            return dequantize_row_iq3_xxs_cuda;
        case GGML_TYPE_IQ1_S:
            return dequantize_row_iq1_s_cuda;
        case GGML_TYPE_IQ1_M:
            return dequantize_row_iq1_m_cuda;
        case GGML_TYPE_IQ4_NL:
            return dequantize_row_iq4_nl_cuda;
        case GGML_TYPE_IQ4_XS:
            return dequantize_row_iq4_xs_cuda;
        case GGML_TYPE_IQ3_S:
            return dequantize_row_iq3_s_cuda;
        case GGML_TYPE_MXFP4:
            return dequantize_row_mxfp4_cuda;
        case GGML_TYPE_NVFP4:
            return dequantize_row_nvfp4_cuda;
        case GGML_TYPE_F8_E4M3:
            return convert_unary_cont_cuda<ggml_fp8_e4m3_t>;
        case GGML_TYPE_F32:
            return convert_unary_cont_cuda<float>;
        case GGML_TYPE_BF16:
            return convert_unary_cont_cuda<nv_bfloat16>;
        default:
            return nullptr;
    }
}

to_fp32_cuda_t ggml_get_to_fp32_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
            return dequantize_block_cont_cuda<QK1_0, QR1_0, dequantize_q1_0>;
        case GGML_TYPE_Q2_0:
            return dequantize_block_cont_cuda<QK2_0, QR2_0, dequantize_q2_0>;
        case GGML_TYPE_PQ2_0:
            return dequantize_block_cont_cuda<QK_PQ2_0, QR_PQ2_0, dequantize_pq2_0>;
        case GGML_TYPE_PTQ1_0:
#if !defined(GGML_USE_HIP)
            return dequantize_row_ptq1_0_cuda;
#else
            return dequantize_block_cont_cuda<QK_PTQ1_0, QR_PTQ1_0, dequantize_ptq1_0>;
#endif
        case GGML_TYPE_TQ1_0:
            return dequantize_block_cont_cuda<QK_K, QR_TQ1_0, dequantize_tq1_0>;
        case GGML_TYPE_TQ2_0:
            return dequantize_block_cont_cuda<QK_K, QR_TQ2_0, dequantize_tq2_0>;
        case GGML_TYPE_Q4_0:
            return dequantize_row_q4_0_cuda;
        case GGML_TYPE_Q4_1:
            return dequantize_row_q4_1_cuda;
        case GGML_TYPE_Q5_0:
            return dequantize_block_cont_cuda<QK5_0, QR5_0, dequantize_q5_0>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_cont_cuda<QK5_1, QR5_1, dequantize_q5_1>;
        case GGML_TYPE_Q6_0:
            return dequantize_block_cont_cuda<QK6_0, QR6_0, dequantize_q6_0>;
        case GGML_TYPE_Q6_1:
            return dequantize_block_cont_cuda<QK6_1, QR6_1, dequantize_q6_1>;
        case GGML_TYPE_Q3_0: // 2-bit-plane layout: float2 dequant covers (iqs, iqs+16), so ratio 2
            return dequantize_block_cont_cuda<QK3_0, 2, dequantize_q3_0>;
        case GGML_TYPE_Q3_1:
            return dequantize_block_cont_cuda<QK3_1, 2, dequantize_q3_1>;
        case GGML_TYPE_Q2_0S:
            return dequantize_block_cont_cuda<QK2_0S, 2, dequantize_q2_0s>;
        case GGML_TYPE_Q2_1:
            return dequantize_block_cont_cuda<QK2_1, 2, dequantize_q2_1>;
        case GGML_TYPE_Q8_0:
            return dequantize_block_cont_cuda<QK8_0, QR8_0, dequantize_q8_0>;
        case GGML_TYPE_Q2_K:
            return dequantize_row_q2_K_cuda;
        case GGML_TYPE_Q3_K:
            return dequantize_row_q3_K_cuda;
        case GGML_TYPE_Q4_K:
            return dequantize_row_q4_K_cuda;
        case GGML_TYPE_Q5_K:
            return dequantize_row_q5_K_cuda;
        case GGML_TYPE_Q6_K:
            return dequantize_row_q6_K_cuda;
        case GGML_TYPE_IQ2_XXS:
            return dequantize_row_iq2_xxs_cuda;
        case GGML_TYPE_IQ2_XS:
            return dequantize_row_iq2_xs_cuda;
        case GGML_TYPE_IQ2_S:
            return dequantize_row_iq2_s_cuda;
        case GGML_TYPE_IQ3_XXS:
            return dequantize_row_iq3_xxs_cuda;
        case GGML_TYPE_IQ1_S:
            return dequantize_row_iq1_s_cuda;
        case GGML_TYPE_IQ1_M:
            return dequantize_row_iq1_m_cuda;
        case GGML_TYPE_IQ4_NL:
            return dequantize_row_iq4_nl_cuda;
        case GGML_TYPE_IQ4_XS:
            return dequantize_row_iq4_xs_cuda;
        case GGML_TYPE_IQ3_S:
            return dequantize_row_iq3_s_cuda;
        case GGML_TYPE_MXFP4:
            return dequantize_row_mxfp4_cuda;
        case GGML_TYPE_NVFP4:
            return dequantize_row_nvfp4_cuda;
        case GGML_TYPE_F8_E4M3:
            return convert_unary_cont_cuda<ggml_fp8_e4m3_t>;
        case GGML_TYPE_F16:
            return convert_unary_cont_cuda<half>;
        case GGML_TYPE_BF16:
            return convert_unary_cont_cuda<nv_bfloat16>;
        default:
            return nullptr;
    }
}

to_fp16_rows_cuda_t ggml_get_to_fp16_rows_cuda(ggml_type type) {
    if (type == GGML_TYPE_Q8_0 && fp16_available(ggml_cuda_info().devices[ggml_cuda_get_device()].cc)) {
        return dequantize_block_q8_0_f16_rows_cuda;
    }
    return nullptr;
}

to_fp16_nc_cuda_t ggml_get_to_fp16_nc_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
            return convert_unary_cuda<float>;
        case GGML_TYPE_Q1_0:
            return dequantize_block_cuda<QK1_0, QR1_0, dequantize_q1_0>;
        case GGML_TYPE_Q2_0:
            return dequantize_block_cuda<QK2_0, QR2_0, dequantize_q2_0>;
        case GGML_TYPE_PQ2_0:
            return dequantize_block_cuda<QK_PQ2_0, QR_PQ2_0, dequantize_pq2_0>;
        case GGML_TYPE_PTQ1_0:
            return dequantize_block_cuda<QK_PTQ1_0, QR_PTQ1_0, dequantize_ptq1_0>;
        case GGML_TYPE_TQ1_0:
            return dequantize_block_cuda<QK_K, QR_TQ1_0, dequantize_tq1_0>;
        case GGML_TYPE_TQ2_0:
            return dequantize_block_cuda<QK_K, QR_TQ2_0, dequantize_tq2_0>;
        case GGML_TYPE_Q4_0:
            return dequantize_block_cuda<QK4_0, QR4_0, dequantize_q4_0>;
        case GGML_TYPE_Q4_1:
            return dequantize_block_cuda<QK4_1, QR4_1, dequantize_q4_1>;
        case GGML_TYPE_Q5_0:
            return dequantize_block_cuda<QK5_0, QR5_0, dequantize_q5_0>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_cuda<QK5_1, QR5_1, dequantize_q5_1>;
        case GGML_TYPE_Q6_0:
            return dequantize_block_cuda<QK6_0, QR6_0, dequantize_q6_0>;
        case GGML_TYPE_Q6_1:
            return dequantize_block_cuda<QK6_1, QR6_1, dequantize_q6_1>;
        case GGML_TYPE_Q3_0: // 2-bit-plane layout: float2 dequant covers (iqs, iqs+16), so ratio 2
            return dequantize_block_cuda<QK3_0, 2, dequantize_q3_0>;
        case GGML_TYPE_Q3_1:
            return dequantize_block_cuda<QK3_1, 2, dequantize_q3_1>;
        case GGML_TYPE_Q2_0S:
            return dequantize_block_cuda<QK2_0S, 2, dequantize_q2_0s>;
        case GGML_TYPE_Q2_1:
            return dequantize_block_cuda<QK2_1, 2, dequantize_q2_1>;
        case GGML_TYPE_Q8_0:
            return dequantize_block_cuda<QK8_0, QR8_0, dequantize_q8_0>;
        case GGML_TYPE_IQ4_NL:
            return dequantize_block_iq4_nl_nc_cuda;
        case GGML_TYPE_F8_E4M3:
            return convert_unary_cuda<ggml_fp8_e4m3_t>;
        case GGML_TYPE_BF16:
            return convert_unary_cuda<nv_bfloat16>;
        default:
            return nullptr;
    }
}

to_bf16_nc_cuda_t ggml_get_to_bf16_nc_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
            return convert_unary_cuda<float, nv_bfloat16>;
        case GGML_TYPE_Q1_0:
            return dequantize_block_cuda<QK1_0, QR1_0, dequantize_q1_0>;
        case GGML_TYPE_Q2_0:
            return dequantize_block_cuda<QK2_0, QR2_0, dequantize_q2_0>;
        case GGML_TYPE_PQ2_0:
            return dequantize_block_cuda<QK_PQ2_0, QR_PQ2_0, dequantize_pq2_0>;
        case GGML_TYPE_PTQ1_0:
            return dequantize_block_cuda<QK_PTQ1_0, QR_PTQ1_0, dequantize_ptq1_0>;
        case GGML_TYPE_TQ1_0:
            return dequantize_block_cuda<QK_K, QR_TQ1_0, dequantize_tq1_0>;
        case GGML_TYPE_TQ2_0:
            return dequantize_block_cuda<QK_K, QR_TQ2_0, dequantize_tq2_0>;
        case GGML_TYPE_Q4_0:
            return dequantize_block_cuda<QK4_0, QR4_0, dequantize_q4_0>;
        case GGML_TYPE_Q4_1:
            return dequantize_block_cuda<QK4_1, QR4_1, dequantize_q4_1>;
        case GGML_TYPE_Q5_0:
            return dequantize_block_cuda<QK5_0, QR5_0, dequantize_q5_0>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_cuda<QK5_1, QR5_1, dequantize_q5_1>;
        case GGML_TYPE_Q6_0:
            return dequantize_block_cuda<QK6_0, QR6_0, dequantize_q6_0>;
        case GGML_TYPE_Q6_1:
            return dequantize_block_cuda<QK6_1, QR6_1, dequantize_q6_1>;
        case GGML_TYPE_Q3_0: // 2-bit-plane layout: float2 dequant covers (iqs, iqs+16), so ratio 2
            return dequantize_block_cuda<QK3_0, 2, dequantize_q3_0>;
        case GGML_TYPE_Q3_1:
            return dequantize_block_cuda<QK3_1, 2, dequantize_q3_1>;
        case GGML_TYPE_Q2_0S:
            return dequantize_block_cuda<QK2_0S, 2, dequantize_q2_0s>;
        case GGML_TYPE_Q2_1:
            return dequantize_block_cuda<QK2_1, 2, dequantize_q2_1>;
        case GGML_TYPE_Q8_0:
            return dequantize_block_cuda<QK8_0, QR8_0, dequantize_q8_0>;
        case GGML_TYPE_F8_E4M3:
            return convert_unary_cuda<ggml_fp8_e4m3_t>;
        case GGML_TYPE_F16:
            return convert_unary_cuda<half, nv_bfloat16>;
        default:
            return nullptr;
    }
}

to_fp32_nc_cuda_t ggml_get_to_fp32_nc_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F16:
            return convert_unary_cuda<half, float>;
        case GGML_TYPE_Q1_0:
            return dequantize_block_cuda<QK1_0, QR1_0, dequantize_q1_0>;
        case GGML_TYPE_Q2_0:
            return dequantize_block_cuda<QK2_0, QR2_0, dequantize_q2_0>;
        case GGML_TYPE_PQ2_0:
            return dequantize_block_cuda<QK_PQ2_0, QR_PQ2_0, dequantize_pq2_0>;
        case GGML_TYPE_PTQ1_0:
            return dequantize_block_cuda<QK_PTQ1_0, QR_PTQ1_0, dequantize_ptq1_0>;
        case GGML_TYPE_TQ1_0:
            return dequantize_block_cuda<QK_K, QR_TQ1_0, dequantize_tq1_0>;
        case GGML_TYPE_TQ2_0:
            return dequantize_block_cuda<QK_K, QR_TQ2_0, dequantize_tq2_0>;
        case GGML_TYPE_Q4_0:
            return dequantize_block_cuda<QK4_0, QR4_0, dequantize_q4_0>;
        case GGML_TYPE_Q4_1:
            return dequantize_block_cuda<QK4_1, QR4_1, dequantize_q4_1>;
        case GGML_TYPE_Q5_0:
            return dequantize_block_cuda<QK5_0, QR5_0, dequantize_q5_0>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_cuda<QK5_1, QR5_1, dequantize_q5_1>;
        case GGML_TYPE_Q6_0:
            return dequantize_block_cuda<QK6_0, QR6_0, dequantize_q6_0>;
        case GGML_TYPE_Q6_1:
            return dequantize_block_cuda<QK6_1, QR6_1, dequantize_q6_1>;
        case GGML_TYPE_Q3_0: // 2-bit-plane layout: float2 dequant covers (iqs, iqs+16), so ratio 2
            return dequantize_block_cuda<QK3_0, 2, dequantize_q3_0>;
        case GGML_TYPE_Q3_1:
            return dequantize_block_cuda<QK3_1, 2, dequantize_q3_1>;
        case GGML_TYPE_Q2_0S:
            return dequantize_block_cuda<QK2_0S, 2, dequantize_q2_0s>;
        case GGML_TYPE_Q2_1:
            return dequantize_block_cuda<QK2_1, 2, dequantize_q2_1>;
        case GGML_TYPE_Q8_0:
            return dequantize_block_cuda<QK8_0, QR8_0, dequantize_q8_0>;
        case GGML_TYPE_F8_E4M3:
            return convert_unary_cuda<ggml_fp8_e4m3_t>;
        case GGML_TYPE_BF16:
            return convert_unary_cuda<nv_bfloat16, float>;
        default:
            return nullptr;
    }
}
