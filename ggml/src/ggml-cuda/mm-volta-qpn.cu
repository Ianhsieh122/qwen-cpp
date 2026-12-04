// MIT License
//
// Copyright (c) 2024-2026 The ggml/llama.cpp authors
// Copyright (c) 2025 dnv2003 (https://github.com/dnv2003/v100-skinny)
// Copyright (c) 2025 geoffwatts (https://github.com/geoffwatts/ninfer-v100)
// Copyright (c) 2025 huangserva (https://github.com/huangserva/ninfer-v100-tpx)
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// Volta (sm_70) in-place QPN weight repacking, QPN-aware fallback dequantization and the
// bit-exact round-trip self test. See mm-volta-qpn.cuh for the design contract.
//
// Panel layout derivations (bit-compatible with the reference engines):
//
//   GGML_TYPE_NVFP4   (block_nvfp4 = { uint8_t d[4]; uint8_t qs[32]; }, 36 B / 64 elems)
//     The native tensor is row major, so a [K, N] tensor occupies
//         N * (K/64) * 36 == N*K/2 + N*K/16  bytes.
//     QPN2 stores two contiguous planes inside that same allocation:
//         code plane  bytes [0 .. N*K/2)                 : [N/32 tile][K/16 group][lane32][8 B]
//         scale plane bytes [N*K/2 .. N*K/2 + N*K/16)    : [N/32 tile][K/16 group][lane32][1 B]
//     The scale plane keeps the raw UE4M3 byte, so all 256 byte values survive the round
//     trip unchanged.
//
//   GGML_TYPE_F8_E4M3 (raw uint8_t[N * K])
//     QPN8 stores [N/32 tile][K/128 block][8 sixteen-byte slices][lane32] uint4 entries,
//     which is exactly N*K bytes.
//
// Both row permutations use the same sm_70 tensor-core panel mapping
//     row = tile*32 + ((lane >> 2) & 3)*8 + (lane & 3) + ((lane & 16) ? 4 : 0)

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 700
#define GGML_CUDA_VOLTA_QPN_ARCH_GUARD 1
#endif // !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 700

#include "mm-volta-qpn.cuh"
#include "convert.cuh"

#include <atomic>
#include <cmath>
#include <cinttypes>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <type_traits>
#include <utility>
namespace {

// ---------------------------------------------------------------------------------------
// environment
// ---------------------------------------------------------------------------------------

bool qpn_env_is_set_to(const char * name, const char * value) {
    const char * env = std::getenv(name);
    return env != nullptr && std::strcmp(env, value) == 0;
}

// ---------------------------------------------------------------------------------------
// route census storage (Phase 5)
// ---------------------------------------------------------------------------------------
//
// One relaxed atomic per census field. Every write happens on the MUL_MAT / load path, so the
// counters are never serialized beyond the atomic RMW itself, and reads only happen when the
// summary is printed (process exit or an explicit ggml_cuda_volta_qpn_print_census()).

enum qpn_census_slot : int {
    QPN_C_REPACKED_NVFP4 = 0,
    QPN_C_REPACKED_FP8,
    QPN_C_REPACKED_BYTES_NVFP4,
    QPN_C_REPACKED_BYTES_FP8,
    QPN_C_SKIPPED_UNALIGNED,
    QPN_C_SKIPPED_3D_OR_NONCONTIG,
    QPN_C_SKIPPED_EMBD,
    QPN_C_SKIPPED_OOM,
    QPN_C_CALLS_QPN2_SKINNY,
    QPN_C_CALLS_QPN8_SKINNY,
    QPN_C_CALLS_FUSED_NVFP4,
    QPN_C_CALLS_FUSED_FP8,
    QPN_C_CALLS_CUBLAS_NVFP4,
    QPN_C_CALLS_CUBLAS_FP8,
    QPN_C_CALLS_FALLBACK_NVFP4,
    QPN_C_CALLS_FALLBACK_FP8,
    QPN_C_SLOT_COUNT,
};

struct qpn_census_storage_t {
    std::atomic<uint64_t> slot[QPN_C_SLOT_COUNT];

    qpn_census_storage_t() {
        for (int i = 0; i < QPN_C_SLOT_COUNT; ++i) {
            slot[i].store(0, std::memory_order_relaxed);
        }
    }
};

qpn_census_storage_t & qpn_census_storage() {
    static qpn_census_storage_t storage;
    return storage;
}

void qpn_census_add(int slot, uint64_t value) {
    qpn_census_storage().slot[slot].fetch_add(value, std::memory_order_relaxed);
}

uint64_t qpn_census_get(int slot) {
    return qpn_census_storage().slot[slot].load(std::memory_order_relaxed);
}

// True for the two formats the QPN repack / GEMM kernels exist for.
bool qpn_is_qpn_type(ggml_type type) {
    return type == GGML_TYPE_NVFP4 || type == GGML_TYPE_F8_E4M3;
}

// ---------------------------------------------------------------------------------------
// registry
// ---------------------------------------------------------------------------------------

// Key: (device, tensor data pointer). Multiple devices can hold the same virtual address,
// so the device index is part of the key.
using qpn_key_t = std::pair<int, const void *>;
using qpn_map_t = std::map<qpn_key_t, ggml_cuda_volta_qpn_entry>;

std::mutex & qpn_mutex() {
    static std::mutex mutex;
    return mutex;
}

qpn_map_t & qpn_map() {
    static qpn_map_t map;
    return map;
}

bool qpn_lookup_locked(int device, const void * data, ggml_cuda_volta_qpn_entry & out) {
    const auto it = qpn_map().find(qpn_key_t(device, data));
    if (it == qpn_map().end()) {
        return false;
    }
    out = it->second;
    return true;
}

void qpn_clear_device_locked(int device) {
    auto & map = qpn_map();
    for (auto it = map.begin(); it != map.end();) {
        if (it->first.first == device) {
            it = map.erase(it);
        } else {
            ++it;
        }
    }
}

// ---------------------------------------------------------------------------------------
// shared panel helpers
// ---------------------------------------------------------------------------------------

// sm_70 panel row for a given (tile, lane).
__device__ __forceinline__ int qpn_panel_row(int tile, int lane) {
    return tile * 32 + ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
}

// Inverse of qpn_panel_row: the lane that owns `row_in_tile` (row % 32).
__host__ __device__ __forceinline__ int qpn_panel_lane(int row_in_tile) {
    const int lo = row_in_tile & 3;             // lane & 3
    const int hi = (row_in_tile >> 3) & 3;      // (lane >> 2) & 3
    const int top = (row_in_tile & 4) ? 16 : 0; // lane & 16
    return hi * 4 + lo + top;
}

// ---------------------------------------------------------------------------------------
// codec primitives (pure ALU: compiled for every architecture, used by the dequantizers and
// by the sm_70 tensor-core GEMMs alike)
// ---------------------------------------------------------------------------------------

// NVFP4 E2M1 -> half2 by shift+rebias: the sign lands on fp16 bit 15 and the three exponent /
// mantissa bits on fp16 bits 9..11, which reproduces the value scaled by 2^-14. `rebias16384`
// (2^14, hoisted by the caller) maps it back to the true 0..6 magnitude. The 2^-14 correction has
// to land here and not in the group scale: the scale can be as large as 448, and gscale * 2^14
// overflows fp16 long before the actual weight value ever could.
//
// One 32-bit word carries eight codes, and the register this decoder emits for index j holds
// codes (j, j+4) of the word. The Phase 2 QPN2 repack nibble order
// {0,2,4,6,1,3,5,7,8,10,12,14,9,11,13,15} is exactly the permutation that turns that structural
// (j, j+4) grouping back into adjacent k (word 0 covers k 0..7, word 1 covers k 8..15), so both
// the dequantizer and the GEMM get strictly sequential adjacents and no permutation is needed.
__device__ __forceinline__ void qpn_nvfp4_decode_e2m1_quad(uint32_t q, half2 rebias16384, half2 (&out)[4]) {
    constexpr uint32_t kSign = 0x80008000u;
    constexpr uint32_t kExpM = 0x0E000E00u;

    uint32_t v0 = ((q << 12) & kSign) | ((q << 9) & kExpM);
    uint32_t v1 = ((q <<  8) & kSign) | ((q << 5) & kExpM);
    uint32_t v2 = ((q <<  4) & kSign) | ((q << 1) & kExpM);
    uint32_t v3 = (q        & kSign) | ((q >> 3) & kExpM);

    out[0] = __hmul2(*reinterpret_cast<const half2 *>(&v0), rebias16384);
    out[1] = __hmul2(*reinterpret_cast<const half2 *>(&v1), rebias16384);
    out[2] = __hmul2(*reinterpret_cast<const half2 *>(&v2), rebias16384);
    out[3] = __hmul2(*reinterpret_cast<const half2 *>(&v3), rebias16384);
}

// UE4M3 group scale -> half2, reproducing the value scaled by 2^-8 (fp16's exponent bias 15 sits
// eight above E4M3's 7). Placing the sign at fp16 bit 15 and the seven exponent+mantissa bits at
// bits 7..13 is exact for every finite E4M3 value including all 14 denormals (an E4M3 denormal
// lands in the fp16 denormal range and rescales exactly by 2^8). 0x7F/0xFF are NaN encodings that
// ggml_cuda_ue4m3_to_fp32 maps to 0.0, so they are sanitised here as well.
__device__ __forceinline__ half2 qpn_nvfp4_decode_e4m3_scale(uint8_t b) {
    const uint8_t clean = (b == 0x7Fu || b == 0xFFu) ? (uint8_t) 0u : b;
    const uint16_t hb = (uint16_t) ((((uint32_t) clean & 0x80u) << 8) | (((uint32_t) clean & 0x7Fu) << 7));
    return __half2half2(__ushort_as_half(hb));
}

// Four adjacent E4M3 codes -> two half2 of adjacent k, each carrying a 2^-8 factor that the caller
// folds away (see qpn_fp8_scale256). kExpM is 0x3F80, not 0x7F80: with the wider mask bit 14
// catches the sign, which lands in the fp16 exponent and turns every negative weight into inf.
__device__ __forceinline__ void qpn_fp8_decode_quad(uint32_t word, half2 & lo, half2 & hi) {
    constexpr uint32_t kSign = 0x80008000u;
    constexpr uint32_t kExpM = 0x3F803F80u;

    const uint32_t p0 = __byte_perm(word, word, 0x0110); // [b0, b1, b1, b0]
    const uint32_t p1 = __byte_perm(word, word, 0x2332); // [b2, b3, b3, b2]
    uint32_t v0 = ((p0 << 8) & kSign) | ((p0 << 7) & kExpM);
    uint32_t v1 = ((p1 << 8) & kSign) | ((p1 << 7) & kExpM);

    lo = *reinterpret_cast<const half2 *>(&v0);
    hi = *reinterpret_cast<const half2 *>(&v1);
}

// The 2^-8 that qpn_fp8_decode_quad leaves in the value, as a half2. Multiplying by it is an
// exponent-only operation, so it is exact for every finite E4M3 value (max 448 * 2^-8, min
// denormal 2^-9 * 2^-8 = 2^-17, both representable in fp16).
__device__ __forceinline__ half2 qpn_fp8_scale256() {
    return __float2half2_rn(256.0f);
}

// E4M3's two NaN encodings (magnitude 0x7F) have to stay NaN: ggml_f8_e4m3_to_fp32 returns NAN for
// them, and the shift+rebias decode above would instead produce 480. Detecting them is the standard
// "has a zero byte" test on (magnitude ^ 0x7F), so the fixup costs one branch that real quantized
// weights never take.
__device__ __forceinline__ void qpn_fp8_fix_nan(uint32_t word, half2 & lo, half2 & hi) {
    const uint32_t mag = word & 0x7F7F7F7Fu;
    const uint32_t t   = mag ^ 0x7F7F7F7Fu;
    if (((t - 0x01010101u) & ~t & 0x80808080u) == 0u) {
        return;
    }
    constexpr uint32_t kNan16 = 0x7E00u; // fp16 quiet NaN
    uint32_t l = *reinterpret_cast<const uint32_t *>(&lo);
    uint32_t h = *reinterpret_cast<const uint32_t *>(&hi);
    if ((uint8_t) (mag)        == 0x7Fu) { l = (l & 0xFFFF0000u) | kNan16; }
    if ((uint8_t) (mag >>  8)  == 0x7Fu) { l = (l & 0x0000FFFFu) | (kNan16 << 16); }
    if ((uint8_t) (mag >> 16)  == 0x7Fu) { h = (h & 0xFFFF0000u) | kNan16; }
    if ((uint8_t) (mag >> 24)  == 0x7Fu) { h = (h & 0x0000FFFFu) | (kNan16 << 16); }
    lo = *reinterpret_cast<const half2 *>(&l);
    hi = *reinterpret_cast<const half2 *>(&h);
}

// Writes 16 adjacent-k values (held as eight half2) as aligned 16-byte stores. dst_t is only ever
// float, half or nv_bfloat16 for this file; both 16-bit formats store 8 elements per uint4 and fp32
// stores 4, so the whole 32/64-byte unit leaves as two/four vector stores with no scatter.
template <typename dst_t>
__device__ __forceinline__ void qpn_store16(dst_t * __restrict__ dst, const half2 (&v)[8]) {
    uint4 * out = reinterpret_cast<uint4 *>(dst);
    if constexpr (std::is_same<dst_t, float>::value) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f0 = __half22float2(v[2 * i + 0]);
            const float2 f1 = __half22float2(v[2 * i + 1]);
            uint4 w;
            w.x = __float_as_uint(f0.x);
            w.y = __float_as_uint(f0.y);
            w.z = __float_as_uint(f1.x);
            w.w = __float_as_uint(f1.y);
            out[i] = w;
        }
    } else if constexpr (std::is_same<dst_t, half>::value) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            uint4 w;
            w.x = *reinterpret_cast<const uint32_t *>(&v[4 * i + 0]);
            w.y = *reinterpret_cast<const uint32_t *>(&v[4 * i + 1]);
            w.z = *reinterpret_cast<const uint32_t *>(&v[4 * i + 2]);
            w.w = *reinterpret_cast<const uint32_t *>(&v[4 * i + 3]);
            out[i] = w;
        }
    } else { // nv_bfloat16
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float2 f0 = __half22float2(v[4 * i + 0]);
            const float2 f1 = __half22float2(v[4 * i + 1]);
            const float2 f2 = __half22float2(v[4 * i + 2]);
            const float2 f3 = __half22float2(v[4 * i + 3]);
            const nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
            const nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x, f1.y);
            const nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x, f2.y);
            const nv_bfloat162 b3 = __floats2bfloat162_rn(f3.x, f3.y);
            uint4 w;
            w.x = *reinterpret_cast<const uint32_t *>(&b0);
            w.y = *reinterpret_cast<const uint32_t *>(&b1);
            w.z = *reinterpret_cast<const uint32_t *>(&b2);
            w.w = *reinterpret_cast<const uint32_t *>(&b3);
            out[i] = w;
        }
    }
}

// ---------------------------------------------------------------------------------------
// NVFP4 repack: native row-major block_nvfp4 -> QPN2 split planes
// ---------------------------------------------------------------------------------------

// One thread per (tile, group, lane) tuple. `groups == k/16`.
__global__ void nvfp4_repack_qpn_kernel(
        const uint8_t * __restrict__ src,
        uint8_t       * __restrict__ dst_codes,
        uint8_t       * __restrict__ dst_scales,
        const int n,
        const int k) {
    const int64_t index = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int groups = k / 16;
    const int64_t count = (int64_t) (n / 32) * groups * 32;
    if (index >= count) {
        return;
    }

    const int lane  = (int) (index % 32);
    const int group = (int) ((index / 32) % groups);
    const int tile  = (int) (index / ((int64_t) groups * 32));

    const int row = qpn_panel_row(tile, lane);

    // Native block_nvfp4 for element k-offset `group*16 + p` lives at
    //   block = group >> 2, sub = group & 3
    //   scale      : block*36 + sub
    //   qs byte p  : block*36 + 4 + sub*8 + (p & 7)
    //   nibble     : p < 8 ? low : high
    const int64_t row_bytes = (int64_t) (k / 64) * 36;
    const uint8_t * blk_ptr = src + (int64_t) row * row_bytes + (int64_t) (group >> 2) * 36;
    const uint8_t * qs_ptr  = blk_ptr + 4 + (group & 3) * 8;

    constexpr int order[16] = {0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15};

    uint2 out;
    uint8_t * ob = (uint8_t *) &out;
#pragma unroll
    for (int byte = 0; byte < 8; ++byte) {
        const int pos_lo = order[2 * byte + 0];
        const int pos_hi = order[2 * byte + 1];
        const uint8_t lo = pos_lo < 8 ? (uint8_t) (qs_ptr[pos_lo] & 0x0F) : (uint8_t) (qs_ptr[pos_lo - 8] >> 4);
        const uint8_t hi = pos_hi < 8 ? (uint8_t) (qs_ptr[pos_hi] & 0x0F) : (uint8_t) (qs_ptr[pos_hi - 8] >> 4);
        ob[byte] = (uint8_t) (lo | (hi << 4));
    }

    *(uint2 *) (dst_codes + index * 8) = out;
    dst_scales[index] = blk_ptr[group & 3];
}

// ---------------------------------------------------------------------------------------
// NVFP4 unpack: QPN2 split planes -> native row-major block_nvfp4 (byte exact inverse)
// ---------------------------------------------------------------------------------------

// One thread per (row, native block) pair; each thread rebuilds a whole 36-byte block from
// the four 16-element groups that cover it, so no nibble is written twice.
__global__ void nvfp4_unpack_qpn_kernel(
        const uint8_t * __restrict__ src_codes,
        const uint8_t * __restrict__ src_scales,
        uint8_t       * __restrict__ dst,
        const int n,
        const int k) {
    const int64_t blocks_per_row = k / 64;
    const int64_t count = (int64_t) n * blocks_per_row;
    const int64_t index = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }

    const int64_t row = index / blocks_per_row;
    const int     blk = (int) (index % blocks_per_row);

    const int64_t groups = k / 16;
    const int lane = qpn_panel_lane((int) (row % 32));
    const int64_t tile = row / 32;

    constexpr int order[16] = {0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15};

    uint8_t out[36] = {0};
    for (int g = 0; g < 4; ++g) {
        const int64_t tuple = ((tile * groups + (int64_t) blk * 4 + g) * 32 + lane);
        const uint8_t * codes = src_codes + tuple * 8;

        out[g] = src_scales[tuple];

        // One native qs byte carries a low nibble (position p in 0..7) and a high nibble
        // (position p+8) that come from two different packed bytes, so the halves have to be
        // combined instead of overwritten.
        uint8_t * qs = out + 4 + g * 8;
#pragma unroll
        for (int byte = 0; byte < 8; ++byte) {
            const uint8_t packed = codes[byte];
            const int pos_lo = order[2 * byte + 0];
            const int pos_hi = order[2 * byte + 1];
            const uint8_t lo = (uint8_t) (packed & 0x0F);
            const uint8_t hi = (uint8_t) (packed >> 4);
            if (pos_lo < 8) {
                qs[pos_lo] |= lo;
            } else {
                qs[pos_lo - 8] |= (uint8_t) (lo << 4);
            }
            if (pos_hi < 8) {
                qs[pos_hi] |= hi;
            } else {
                qs[pos_hi - 8] |= (uint8_t) (hi << 4);
            }
        }
    }

    uint8_t * dst_blk = dst + index * 36;
#pragma unroll
    for (int i = 0; i < 36; ++i) {
        dst_blk[i] = out[i];
    }
}

// ---------------------------------------------------------------------------------------
// NVFP4 QPN dequant: QPN2 split planes -> row major [N, K] dst_t
// ---------------------------------------------------------------------------------------

// Matches dequantize_block_nvfp4 in convert.cu (and dequantize_row_nvfp4 in ggml-quants.c)
// element for element: scale = ggml_cuda_ue4m3_to_fp32(raw byte), value = scale * kvalues_mxfp4[nibble].
//
// One lane owns a whole 16-element group, and the Phase 2 nibble order makes the decoded words
// come out in natural adjacent-k order (see qpn_nvfp4_decode_e2m1_quad), so the unit decodes in
// registers and leaves as two aligned 16-byte stores along K. The scale is folded in with one
// half2 multiply, which is bit exact: ggml_cuda_ue4m3_to_fp32(b) == E4M3(b)/2 and
// kvalues_mxfp4[q] == 2 * E2M1(q), and every product of a four-significant-bit value with an
// integer in [-12, 12] is representable in fp16, so the fp16 result is the exact value the
// reference computes in fp32 -- no FP32 round trip, no per-element 2-byte stores.
template <typename dst_t>
__global__ void nvfp4_qpn_dequant_kernel(
        const uint8_t * __restrict__ src_codes,
        const uint8_t * __restrict__ src_scales,
        dst_t         * __restrict__ dst,
        const int n,
        const int k) {
    const int64_t index = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int groups = k / 16;
    const int64_t count = (int64_t) (n / 32) * groups * 32;
    if (index >= count) {
        return;
    }

    const int lane  = (int) (index % 32);
    const int group = (int) ((index / 32) % groups);
    const int tile  = (int) (index / ((int64_t) groups * 32));
    const int row   = qpn_panel_row(tile, lane);

    const uint2 packed = __ldg(reinterpret_cast<const uint2 *>(src_codes) + index);

    half2 v[8];
    qpn_nvfp4_decode_e2m1_quad(packed.x, __float2half2_rn(16384.0f), *reinterpret_cast<half2 (*)[4]>(&v[0]));
    qpn_nvfp4_decode_e2m1_quad(packed.y, __float2half2_rn(16384.0f), *reinterpret_cast<half2 (*)[4]>(&v[4]));

    // The reference computes d * kvalues_mxfp4[q] with d == E4M3(b)/2 and kvalues_mxfp4[q] ==
    // 2 * E2M1(q), i.e. the product is E4M3 * E2M1. The decode above already yields the bare
    // E2M1 magnitude (its 2^-14 is cancelled by the rebias), and qpn_nvfp4_decode_e4m3_scale
    // yields E4M3(b) * 2^-8, so multiplying that by 2^8 gives exactly E4M3(b).
    const half2 sc = __hmul2(qpn_nvfp4_decode_e4m3_scale(__ldg(src_scales + index)), qpn_fp8_scale256());
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = __hmul2(v[j], sc);
    }

    qpn_store16(dst + (int64_t) row * k + (int64_t) group * 16, v);
}

// ---------------------------------------------------------------------------------------
// FP8-E4M3 repack / unpack (QPN8)
// ---------------------------------------------------------------------------------------

// Destination is [N/32 tile][K/128 block][8 sixteen-byte slices][lane]. At consumption one
// warp issues one coalesced 512-byte transaction sequence per slice while every lane still
// receives the same 128 adjacent K values as the portable row-major layout.
__global__ void fp8_repack_qpn_kernel(
        const uint8_t * __restrict__ src,
        uint8_t       * __restrict__ dst,
        const int n,
        const int k) {
    const int64_t index = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int blocks = k / 128;
    const int64_t count = (int64_t) (n / 32) * blocks * 8 * 32;
    if (index >= count) {
        return;
    }

    const int lane  = (int) (index % 32);
    const int slice = (int) ((index / 32) % 8);
    const int block = (int) ((index / (32 * 8)) % blocks);
    const int tile  = (int) (index / ((int64_t) blocks * 8 * 32));
    const int row   = qpn_panel_row(tile, lane);

    const uint4 * source = (const uint4 *) (src + (int64_t) row * k + block * 128 + slice * 16);
    ((uint4 *) dst)[index] = *source;
}

__global__ void fp8_unpack_qpn_kernel(
        const uint8_t * __restrict__ src,
        uint8_t       * __restrict__ dst,
        const int n,
        const int k) {
    const int64_t index = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int blocks = k / 128;
    const int64_t count = (int64_t) (n / 32) * blocks * 8 * 32;
    if (index >= count) {
        return;
    }

    const int lane  = (int) (index % 32);
    const int slice = (int) ((index / 32) % 8);
    const int block = (int) ((index / (32 * 8)) % blocks);
    const int tile  = (int) (index / ((int64_t) blocks * 8 * 32));
    const int row   = qpn_panel_row(tile, lane);

    const uint4 value = ((const uint4 *) src)[index];
    *(uint4 *) (dst + (int64_t) row * k + block * 128 + slice * 16) = value;
}

// ---------------------------------------------------------------------------------------
// FP8-E4M3 QPN dequant: QPN8 -> row major [N, K] dst_t
// ---------------------------------------------------------------------------------------

// Matches convert_unary_cont_cuda<ggml_fp8_e4m3_t> in convert.cu element for element. The QPN8
// panel hands each lane 16 contiguous K bytes (one uint4), so four qpn_fp8_decode_quad calls
// decode the whole unit in registers and it leaves as two aligned 16-byte stores along K.
template <typename dst_t>
__global__ void fp8_qpn_dequant_kernel(
        const uint8_t * __restrict__ src,
        dst_t         * __restrict__ dst,
        const int n,
        const int k) {
    const int64_t index = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int blocks = k / 128;
    const int64_t count = (int64_t) (n / 32) * blocks * 8 * 32;
    if (index >= count) {
        return;
    }

    const int lane  = (int) (index % 32);
    const int slice = (int) ((index / 32) % 8);
    const int block = (int) ((index / (32 * 8)) % blocks);
    const int tile  = (int) (index / ((int64_t) blocks * 8 * 32));
    const int row   = qpn_panel_row(tile, lane);

    const uint4 packed = __ldg(reinterpret_cast<const uint4 *>(src) + index);
    const uint32_t words[4] = { packed.x, packed.y, packed.z, packed.w };

    half2 v[8];
    const half2 fix = qpn_fp8_scale256();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        qpn_fp8_decode_quad(words[i], v[2 * i + 0], v[2 * i + 1]);
        qpn_fp8_fix_nan(words[i], v[2 * i + 0], v[2 * i + 1]);
        v[2 * i + 0] = __hmul2(v[2 * i + 0], fix);
        v[2 * i + 1] = __hmul2(v[2 * i + 1], fix);
    }

    qpn_store16(dst + (int64_t) row * k + block * 128 + slice * 16, v);
}

// ---------------------------------------------------------------------------------------
// Tile-transposing dequantizer for the 16-bit destinations
// ---------------------------------------------------------------------------------------
//
// The per-unit kernels above are already vectorised, but a lane still owns 16 adjacent k of one row,
// so a warp's 32 stores land in 32 different rows: two 16-byte stores per lane, 32 sectors per
// store instruction, and only half of each 32-byte sector used. That costs about 2x the write
// traffic and roughly halves the achievable bandwidth.
//
// This variant adds the one transpose that fixes it and nothing else. A CTA owns one QPN tile
// (32 rows) x one 128-k window, so the packed reads stay perfectly coalesced (warp w decodes unit
// w, 32 consecutive lanes = 32 consecutive bytes) and the decoded tile goes to shared memory.
// The write-back then assigns 16 consecutive lanes to one output row's 256-byte window, which is
// eight fully used sectors per instruction.
//
// `kFp8` selects the QPN8 (16 contiguous k bytes per unit) or QPN2 (code word + UE4M3 scale) panel.
// Only used for 2-byte destinations; f32 keeps the per-unit kernel (its 64-byte unit already fills
// whole sectors).
template <typename dst_t, bool kFp8>
__global__ void qpn_dequant_tile_kernel(
        const uint8_t * __restrict__ codes,
        const uint8_t * __restrict__ scales,
        dst_t         * __restrict__ dst,
        const int n,
        const int k) {
    constexpr int kWin    = 128;           // k per CTA = one QPN8 block / eight NVFP4 groups
    constexpr int kStride = kWin + 8;      // 16-byte aligned row stride with a conflict-breaking pad

    __shared__ __align__(16) dst_t tile[32][kStride];

    const int lane = (int) (threadIdx.x & 31);
    const int warp = (int) (threadIdx.x >> 5);      // 8 warps, one 16-k unit each
    const int t    = (int) blockIdx.x;              // QPN tile == 32 weight rows
    const int kw   = (int) blockIdx.y * kWin;       // K window

    const int row = qpn_panel_row(0, lane);         // row inside the tile owned by this lane

    half2 v[8];
    if constexpr (kFp8) {
        const int64_t qi = ((int64_t) (t * (k / 128) + kw / 128) * 8 + warp) * 32 + lane;
        const uint4 p = __ldg(reinterpret_cast<const uint4 *>(codes) + qi);
        const uint32_t words[4] = { p.x, p.y, p.z, p.w };
        const half2 fix = qpn_fp8_scale256();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            qpn_fp8_decode_quad(words[i], v[2 * i + 0], v[2 * i + 1]);
            qpn_fp8_fix_nan(words[i], v[2 * i + 0], v[2 * i + 1]);
            v[2 * i + 0] = __hmul2(v[2 * i + 0], fix);
            v[2 * i + 1] = __hmul2(v[2 * i + 1], fix);
        }
    } else {
        const int64_t pi = ((int64_t) t * (k / 16) + (kw / 16 + warp)) * 32 + lane;
        const uint2 p = __ldg(reinterpret_cast<const uint2 *>(codes) + pi);
        qpn_nvfp4_decode_e2m1_quad(p.x, __float2half2_rn(16384.0f), *reinterpret_cast<half2 (*)[4]>(&v[0]));
        qpn_nvfp4_decode_e2m1_quad(p.y, __float2half2_rn(16384.0f), *reinterpret_cast<half2 (*)[4]>(&v[4]));
        const half2 sc = __hmul2(qpn_nvfp4_decode_e4m3_scale(__ldg(scales + pi)), qpn_fp8_scale256());
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = __hmul2(v[j], sc);
        }
    }
    qpn_store16(&tile[row][warp * 16], v);

    __syncthreads();

    constexpr int kElems  = 16 / (int) sizeof(dst_t); // dst_t values per 16-byte store
    constexpr int kChunks = kWin / kElems;            // 16-byte chunks per staged row
    dst_t * base = dst + (int64_t) t * 32 * k + kw;
    for (int c = (int) threadIdx.x; c < 32 * kChunks; c += (int) blockDim.x) {
        const int r = c / kChunks;
        const int s = (c % kChunks) * kElems;
        *reinterpret_cast<uint4 *>(base + (int64_t) r * k + s) =
            *reinterpret_cast<const uint4 *>(&tile[r][s]);
    }
}

// ---------------------------------------------------------------------------------------
// launch helpers
// ---------------------------------------------------------------------------------------

constexpr int QPN_BLOCK_SIZE = 256;

int64_t qpn_blocks(int64_t count) {
    return (count + QPN_BLOCK_SIZE - 1) / QPN_BLOCK_SIZE;
}

size_t qpn_nvfp4_nbytes(int64_t n, int64_t k) {
    return (size_t) n * (size_t) (k / 64) * sizeof(block_nvfp4);
}

size_t qpn_fp8_nbytes(int64_t n, int64_t k) {
    return (size_t) n * (size_t) k;
}

// Returns false when the layout preconditions are not satisfied (N%32, K%128, int range).
bool qpn_shape_ok(ggml_type type, int64_t n, int64_t k) {
    if (n < 32 || (n % 32) != 0 || k < 128 || (k % 128) != 0) {
        return false;
    }
    if (n > INT32_MAX || k > INT32_MAX) {
        return false;
    }
    return type == GGML_TYPE_NVFP4 || type == GGML_TYPE_F8_E4M3;
}

void qpn_launch_repack(ggml_type type, const void * src, void * dst, int64_t n, int64_t k, cudaStream_t stream) {
    const int ni = (int) n;
    const int ki = (int) k;

    if (type == GGML_TYPE_NVFP4) {
        uint8_t * dst_codes  = (uint8_t *) dst;
        uint8_t * dst_scales = dst_codes + (size_t) n * (size_t) k / 2;

        const int64_t count = (int64_t) (ni / 32) * (ki / 16) * 32;
        nvfp4_repack_qpn_kernel<<<(unsigned int) qpn_blocks(count), QPN_BLOCK_SIZE, 0, stream>>>(
            (const uint8_t *) src, dst_codes, dst_scales, ni, ki);
    } else {
        const int64_t count = (int64_t) (ni / 32) * (ki / 128) * 8 * 32;
        fp8_repack_qpn_kernel<<<(unsigned int) qpn_blocks(count), QPN_BLOCK_SIZE, 0, stream>>>(
            (const uint8_t *) src, (uint8_t *) dst, ni, ki);
    }
    CUDA_CHECK(cudaGetLastError());
}

void qpn_launch_unpack(ggml_type type, const void * src, void * dst, int64_t n, int64_t k, cudaStream_t stream) {
    const int ni = (int) n;
    const int ki = (int) k;

    if (type == GGML_TYPE_NVFP4) {
        const uint8_t * src_codes  = (const uint8_t *) src;
        const uint8_t * src_scales = src_codes + (size_t) n * (size_t) k / 2;

        const int64_t count = n * (k / 64);
        nvfp4_unpack_qpn_kernel<<<(unsigned int) qpn_blocks(count), QPN_BLOCK_SIZE, 0, stream>>>(
            src_codes, src_scales, (uint8_t *) dst, ni, ki);
    } else {
        const int64_t count = (int64_t) (ni / 32) * (ki / 128) * 8 * 32;
        fp8_unpack_qpn_kernel<<<(unsigned int) qpn_blocks(count), QPN_BLOCK_SIZE, 0, stream>>>(
            (const uint8_t *) src, (uint8_t *) dst, ni, ki);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <typename dst_t>
void qpn_launch_dequant(ggml_type type, const void * src, dst_t * dst, int64_t n, int64_t k, cudaStream_t stream) {
    const int ni = (int) n;
    const int ki = (int) k;

    // 16-bit destinations take the tile-transposing kernel: the same decode, but the writes come out
    // one whole 256-byte output window per 16 lanes instead of 16 bytes per lane in 32 rows.
    if constexpr (sizeof(dst_t) == 2) {
        const dim3 grid((unsigned) (ni / 32), (unsigned) (ki / 128));
        const uint8_t * sc = type == GGML_TYPE_NVFP4
                           ? (const uint8_t *) src + (size_t) ni * (size_t) ki / 2
                           : nullptr;
        if (type == GGML_TYPE_NVFP4) {
            qpn_dequant_tile_kernel<dst_t, false><<<grid, 256, 0, stream>>>(
                (const uint8_t *) src, sc, dst, ni, ki);
        } else {
            qpn_dequant_tile_kernel<dst_t, true><<<grid, 256, 0, stream>>>(
                (const uint8_t *) src, sc, dst, ni, ki);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (type == GGML_TYPE_NVFP4) {
        const uint8_t * src_codes  = (const uint8_t *) src;
        const uint8_t * src_scales = src_codes + (size_t) n * (size_t) k / 2;

        const int64_t count = (int64_t) (ni / 32) * (ki / 16) * 32;
        nvfp4_qpn_dequant_kernel<dst_t><<<(unsigned int) qpn_blocks(count), QPN_BLOCK_SIZE, 0, stream>>>(
            src_codes, src_scales, dst, ni, ki);
    } else {
        const int64_t count = (int64_t) (ni / 32) * (ki / 128) * 8 * 32;
        fp8_qpn_dequant_kernel<dst_t><<<(unsigned int) qpn_blocks(count), QPN_BLOCK_SIZE, 0, stream>>>(
            (const uint8_t *) src, dst, ni, ki);
    }
    CUDA_CHECK(cudaGetLastError());
}

void qpn_register(int device, const void * data, ggml_type type, int64_t n, int64_t k, size_t nbytes) {
    std::lock_guard<std::mutex> lock(qpn_mutex());

    ggml_cuda_volta_qpn_entry entry;
    entry.type   = type;
    entry.n      = n;
    entry.k      = k;
    entry.nbytes = nbytes;
    qpn_map()[qpn_key_t(device, data)] = entry;
}

// Why a tensor is (or is not) repacked. The predicate below is the single decision point for the
// in-place repack; the census only needs to know which gate rejected a candidate weight.
enum qpn_eligibility_t {
    QPN_ELIGIBILITY_OK = 0,
    QPN_ELIGIBILITY_NOT_CANDIDATE, // not sm_70, feature disabled, or not an NVFP4 / F8_E4M3 tensor
    QPN_ELIGIBILITY_UNALIGNED,     // K % 128, N % 32 or 16 B data pointer alignment
    QPN_ELIGIBILITY_3D_OR_NONCONTIG,
    QPN_ELIGIBILITY_EMBD,
    QPN_ELIGIBILITY_OTHER,         // views / null data
};

qpn_eligibility_t qpn_eligibility_reason(int cc, const ggml_tensor * tensor) {
    // Strict runtime gating: only sm_70 ever sees a repacked weight buffer.
    if (cc != GGML_CUDA_CC_VOLTA) {
        return QPN_ELIGIBILITY_NOT_CANDIDATE;
    }
    if (!ggml_cuda_volta_qpn_enabled()) {
        return QPN_ELIGIBILITY_NOT_CANDIDATE;
    }
    if (tensor == nullptr || tensor->data == nullptr || tensor->view_src != nullptr) {
        return QPN_ELIGIBILITY_OTHER;
    }
    if (!qpn_is_qpn_type(tensor->type)) {
        return QPN_ELIGIBILITY_NOT_CANDIDATE;
    }
    if (tensor->ne[2] != 1 || tensor->ne[3] != 1) {
        return QPN_ELIGIBILITY_3D_OR_NONCONTIG;
    }
    if (!ggml_is_contiguous(tensor)) {
        return QPN_ELIGIBILITY_3D_OR_NONCONTIG;
    }
    if (tensor->ne[0] < 128 || (tensor->ne[0] % 128) != 0) {
        return QPN_ELIGIBILITY_UNALIGNED;
    }
    if (tensor->ne[1] < 32 || (tensor->ne[1] % 32) != 0) {
        return QPN_ELIGIBILITY_UNALIGNED;
    }
    if (std::strstr(tensor->name, "embd") != nullptr) {
        // Embedding weights are read with GET_ROWS, which must keep seeing the native layout.
        return QPN_ELIGIBILITY_EMBD;
    }
    if ((uintptr_t) tensor->data % 16 != 0) {
        return QPN_ELIGIBILITY_UNALIGNED;
    }
    return QPN_ELIGIBILITY_OK;
}

} // namespace

// ---------------------------------------------------------------------------------------
// environment
// ---------------------------------------------------------------------------------------

bool ggml_cuda_volta_qpn_enabled() {
    static const bool enabled = []() {
        const bool value = !qpn_env_is_set_to("GGML_CUDA_VOLTA_QPN", "0");
        if (!value) {
            GGML_LOG_INFO("%s: Volta QPN in-place repacking disabled by GGML_CUDA_VOLTA_QPN=0\n", __func__);
        }
        return value;
    }();
    return enabled;
}

int ggml_cuda_volta_qpn_log_level() {
    static const int level = []() {
        const char * raw = std::getenv("GGML_CUDA_VOLTA_QPN_LOG");
        int value = 0;
        if (raw != nullptr && raw[0] != '\0' && std::strcmp(raw, "0") != 0) {
            char *     end    = nullptr;
            const long parsed = std::strtol(raw, &end, 10);
            const bool numeric = end != nullptr && end != raw && *end == '\0';
            // "2" (or higher) enables the per-op trace; anything else truthy means census only.
            value = numeric ? (parsed >= 2 ? 2 : (parsed <= 0 ? 0 : 1)) : 1;
        }
        if (value >= 1) {
            // One crisp summary block at process exit, installed exactly once (this lambda runs
            // once per process thanks to the static initializer).
            std::atexit(ggml_cuda_volta_qpn_print_census);
        }
        return value;
    }();
    return level;
}

bool ggml_cuda_volta_qpn_log_enabled() {
    return ggml_cuda_volta_qpn_log_level() >= 1;
}

bool ggml_cuda_volta_qpn_trace_enabled() {
    return ggml_cuda_volta_qpn_log_level() >= 2;
}

// ---------------------------------------------------------------------------------------
// route census (Phase 5)
// ---------------------------------------------------------------------------------------

void ggml_cuda_volta_qpn_census_note(ggml_type type, ggml_cuda_volta_qpn_census_route route) {
    if (!ggml_cuda_volta_qpn_log_enabled() || !qpn_is_qpn_type(type)) {
        return;
    }
    const bool nvfp4 = type == GGML_TYPE_NVFP4;
    switch (route) {
        case GGML_CUDA_VOLTA_QPN_ROUTE_QPN2_SKINNY:
            if (nvfp4) {
                qpn_census_add(QPN_C_CALLS_QPN2_SKINNY, 1);
            }
            break;
        case GGML_CUDA_VOLTA_QPN_ROUTE_QPN8_SKINNY:
            if (!nvfp4) {
                qpn_census_add(QPN_C_CALLS_QPN8_SKINNY, 1);
            }
            break;
        case GGML_CUDA_VOLTA_QPN_ROUTE_FUSED:
            qpn_census_add(nvfp4 ? QPN_C_CALLS_FUSED_NVFP4 : QPN_C_CALLS_FUSED_FP8, 1);
            break;
        case GGML_CUDA_VOLTA_QPN_ROUTE_CUBLAS_QPN:
            qpn_census_add(nvfp4 ? QPN_C_CALLS_CUBLAS_NVFP4 : QPN_C_CALLS_CUBLAS_FP8, 1);
            break;
        case GGML_CUDA_VOLTA_QPN_ROUTE_FALLBACK:
            qpn_census_add(nvfp4 ? QPN_C_CALLS_FALLBACK_NVFP4 : QPN_C_CALLS_FALLBACK_FP8, 1);
            break;
    }
}

void ggml_cuda_volta_qpn_census_note_skip(ggml_cuda_volta_qpn_census_skip skip) {
    if (!ggml_cuda_volta_qpn_log_enabled()) {
        return;
    }
    switch (skip) {
        case GGML_CUDA_VOLTA_QPN_SKIP_UNALIGNED:         qpn_census_add(QPN_C_SKIPPED_UNALIGNED, 1); break;
        case GGML_CUDA_VOLTA_QPN_SKIP_3D_OR_NONCONTIG:   qpn_census_add(QPN_C_SKIPPED_3D_OR_NONCONTIG, 1); break;
        case GGML_CUDA_VOLTA_QPN_SKIP_EMBD:              qpn_census_add(QPN_C_SKIPPED_EMBD, 1); break;
        case GGML_CUDA_VOLTA_QPN_SKIP_OOM:               qpn_census_add(QPN_C_SKIPPED_OOM, 1); break;
    }
}

ggml_cuda_volta_qpn_census ggml_cuda_volta_qpn_get_census() {
    ggml_cuda_volta_qpn_census c;
    c.repacked_nvfp4         = qpn_census_get(QPN_C_REPACKED_NVFP4);
    c.repacked_fp8           = qpn_census_get(QPN_C_REPACKED_FP8);
    c.repacked_bytes_nvfp4   = qpn_census_get(QPN_C_REPACKED_BYTES_NVFP4);
    c.repacked_bytes_fp8     = qpn_census_get(QPN_C_REPACKED_BYTES_FP8);
    c.skipped_unaligned      = qpn_census_get(QPN_C_SKIPPED_UNALIGNED);
    c.skipped_3d_or_noncontig = qpn_census_get(QPN_C_SKIPPED_3D_OR_NONCONTIG);
    c.skipped_embd           = qpn_census_get(QPN_C_SKIPPED_EMBD);
    c.skipped_oom            = qpn_census_get(QPN_C_SKIPPED_OOM);
    c.calls_qpn2_skinny      = qpn_census_get(QPN_C_CALLS_QPN2_SKINNY);
    c.calls_qpn8_skinny      = qpn_census_get(QPN_C_CALLS_QPN8_SKINNY);
    c.calls_fused_nvfp4      = qpn_census_get(QPN_C_CALLS_FUSED_NVFP4);
    c.calls_fused_fp8        = qpn_census_get(QPN_C_CALLS_FUSED_FP8);
    c.calls_cublas_qpn_nvfp4 = qpn_census_get(QPN_C_CALLS_CUBLAS_NVFP4);
    c.calls_cublas_qpn_fp8   = qpn_census_get(QPN_C_CALLS_CUBLAS_FP8);
    c.calls_fallback_nvfp4   = qpn_census_get(QPN_C_CALLS_FALLBACK_NVFP4);
    c.calls_fallback_fp8     = qpn_census_get(QPN_C_CALLS_FALLBACK_FP8);
    return c;
}

void ggml_cuda_volta_qpn_reset_census() {
    qpn_census_storage_t & storage = qpn_census_storage();
    for (int i = 0; i < QPN_C_SLOT_COUNT; ++i) {
        storage.slot[i].store(0, std::memory_order_relaxed);
    }
}

// "1.42 GiB" / "512.00 MiB" / "4096 B": the repack size in the unit a human reads fastest.
static void qpn_format_bytes(uint64_t bytes, char * out, size_t out_size) {
    constexpr double kMib = 1024.0 * 1024.0;
    constexpr double kGib = 1024.0 * 1024.0 * 1024.0;
    if ((double) bytes >= kGib) {
        std::snprintf(out, out_size, "%.2f GiB", (double) bytes / kGib);
    } else if ((double) bytes >= kMib) {
        std::snprintf(out, out_size, "%.2f MiB", (double) bytes / kMib);
    } else {
        std::snprintf(out, out_size, "%" PRIu64 " B", bytes);
    }
}

void ggml_cuda_volta_qpn_print_census() {
    const ggml_cuda_volta_qpn_census c = ggml_cuda_volta_qpn_get_census();
    if (!c.any()) {
        return;
    }

    // Written straight to stderr instead of GGML_LOG_INFO: this runs from an atexit handler, by
    // which point llama.cpp may already have torn its log callback (or the module that owns it)
    // down, so the census must not depend on it. llama.cpp's own log target is stderr, so the
    // block lands next to the rest of the diagnostic output.
    auto emit = [](const char * fmt, ...) {
        va_list args;
        va_start(args, fmt);
        std::vfprintf(stderr, fmt, args);
        va_end(args);
    };

    char repacked_nvfp4[32];
    char repacked_fp8[32];
    qpn_format_bytes(c.repacked_bytes_nvfp4, repacked_nvfp4, sizeof(repacked_nvfp4));
    qpn_format_bytes(c.repacked_bytes_fp8,   repacked_fp8,   sizeof(repacked_fp8));

    const uint64_t routed    = c.routed();
    const uint64_t fallbacks = c.fallbacks();
    const double   coverage  = routed + fallbacks == 0
                             ? 0.0
                             : 100.0 * (double) routed / (double) (routed + fallbacks);

    emit("=== ggml_cuda_volta_qpn route census (GGML_CUDA_VOLTA_QPN_LOG=%d) ===\n",
         ggml_cuda_volta_qpn_log_level());
    emit("load-time repack : NVFP4 %" PRIu64 " (%s)  F8_E4M3 %" PRIu64 " (%s)  registered %zu\n",
         c.repacked_nvfp4, repacked_nvfp4, c.repacked_fp8, repacked_fp8,
         ggml_cuda_volta_qpn_count());
    emit("load-time skipped: unaligned %" PRIu64 "  3d/noncontig %" PRIu64 "  embd %" PRIu64
         "  oom %" PRIu64 "\n",
         c.skipped_unaligned, c.skipped_3d_or_noncontig, c.skipped_embd, c.skipped_oom);
    emit("MUL_MAT sm_70   : skinny qpn2 %" PRIu64 "  qpn8 %" PRIu64 "  |  fused nvfp4 %" PRIu64
         "  fp8 %" PRIu64 "  |  cublas_qpn nvfp4 %" PRIu64 "  fp8 %" PRIu64 "\n",
         c.calls_qpn2_skinny, c.calls_qpn8_skinny, c.calls_fused_nvfp4, c.calls_fused_fp8,
         c.calls_cublas_qpn_nvfp4, c.calls_cublas_qpn_fp8);
    emit("MUL_MAT fallback : nvfp4 %" PRIu64 "  fp8 %" PRIu64 "%s\n",
         c.calls_fallback_nvfp4, c.calls_fallback_fp8,
         fallbacks == 0 ? "   (none: every sm_70 NVFP4/F8_E4M3 MUL_MAT stayed on QPN)" : "");
    emit("QPN coverage     : %.2f%%  (%" PRIu64 " of %" PRIu64 " NVFP4/F8_E4M3 MUL_MAT on sm_70)\n",
         coverage, routed, routed + fallbacks);
    emit("=== end ggml_cuda_volta_qpn route census ===\n");
    std::fflush(stderr);
}

// ---------------------------------------------------------------------------------------
// registry
// ---------------------------------------------------------------------------------------

bool ggml_cuda_volta_qpn_is_eligible(int cc, const ggml_tensor * tensor) {
    return qpn_eligibility_reason(cc, tensor) == QPN_ELIGIBILITY_OK;
}

bool ggml_cuda_volta_qpn_maybe_repack_upload(int device, ggml_tensor * tensor, bool full_upload,
                                             cudaStream_t stream) {
    if (tensor == nullptr || tensor->data == nullptr) {
        return false;
    }
    if (device < 0 || device >= ggml_cuda_info().device_count) {
        return false;
    }

    if (full_upload) {
        const int cc = ggml_cuda_info().devices[device].cc;
        const qpn_eligibility_t reason = qpn_eligibility_reason(cc, tensor);
        if (reason == QPN_ELIGIBILITY_OK) {
            return ggml_cuda_volta_qpn_repack_tensor(device, tensor, stream);
        }
        // Only candidate weights (NVFP4 / F8_E4M3) are interesting to the census: Q4_K, F16, ...
        // are supposed to stay native and are not "skipped".
        if (qpn_is_qpn_type(tensor->type)) {
            switch (reason) {
                case QPN_ELIGIBILITY_UNALIGNED:
                    ggml_cuda_volta_qpn_census_note_skip(GGML_CUDA_VOLTA_QPN_SKIP_UNALIGNED);
                    break;
                case QPN_ELIGIBILITY_3D_OR_NONCONTIG:
                    ggml_cuda_volta_qpn_census_note_skip(GGML_CUDA_VOLTA_QPN_SKIP_3D_OR_NONCONTIG);
                    break;
                case QPN_ELIGIBILITY_EMBD:
                    ggml_cuda_volta_qpn_census_note_skip(GGML_CUDA_VOLTA_QPN_SKIP_EMBD);
                    break;
                default:
                    break;
            }
        }
    }

    // Partial upload or ineligible tensor: whatever was registered for this pointer is stale.
    ggml_cuda_volta_qpn_unregister_ptr(device, tensor->data);
    return false;
}

bool ggml_cuda_volta_qpn_lookup(int device, const void * data, ggml_cuda_volta_qpn_entry & out) {
    std::lock_guard<std::mutex> lock(qpn_mutex());
    return qpn_lookup_locked(device, data, out);
}

bool ggml_cuda_volta_qpn_is_repacked(int device, const void * data, ggml_type type, int64_t n, int64_t k) {
    ggml_cuda_volta_qpn_entry entry;
    if (!ggml_cuda_volta_qpn_lookup(device, data, entry)) {
        return false;
    }
    return entry.type == type && entry.n == n && entry.k == k;
}

bool ggml_cuda_volta_qpn_is_repacked_ptr(int device, const void * data) {
    ggml_cuda_volta_qpn_entry entry;
    return ggml_cuda_volta_qpn_lookup(device, data, entry);
}

void ggml_cuda_volta_qpn_unregister_ptr(int device, const void * data) {
    if (data == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(qpn_mutex());
    qpn_map().erase(qpn_key_t(device, data));
}

void ggml_cuda_volta_qpn_unregister_range(int device, const void * base, size_t size) {
    if (base == nullptr || size == 0) {
        return;
    }
    const uintptr_t lo = (uintptr_t) base;
    const uintptr_t hi = lo + size;

    std::lock_guard<std::mutex> lock(qpn_mutex());
    auto & map = qpn_map();
    for (auto it = map.begin(); it != map.end();) {
        const uintptr_t ptr = (uintptr_t) it->first.second;
        const bool in_range = it->first.first == device && ptr >= lo && ptr < hi;
        if (in_range) {
            it = map.erase(it);
        } else {
            ++it;
        }
    }
}

void ggml_cuda_volta_qpn_unregister_device(int device) {
    std::lock_guard<std::mutex> lock(qpn_mutex());
    qpn_clear_device_locked(device);
}

size_t ggml_cuda_volta_qpn_count() {
    std::lock_guard<std::mutex> lock(qpn_mutex());
    return qpn_map().size();
}

// ---------------------------------------------------------------------------------------
// in-place repack / unpack
// ---------------------------------------------------------------------------------------

bool ggml_cuda_volta_qpn_repack_raw(int device, ggml_type type, int64_t n, int64_t k, void * data,
                                    cudaStream_t stream) {
    if (data == nullptr || !qpn_shape_ok(type, n, k)) {
        return false;
    }

    const size_t nbytes = type == GGML_TYPE_NVFP4 ? qpn_nvfp4_nbytes(n, k) : qpn_fp8_nbytes(n, k);

    ggml_cuda_set_device(device);

    // A stale registration must never survive a (possibly failing) repack attempt.
    ggml_cuda_volta_qpn_unregister_ptr(device, data);

    void * scratch = nullptr;
    if (cudaMalloc(&scratch, nbytes) != cudaSuccess) {
        // Clean fallback: keep the native layout, drop the error, do not register.
        (void) cudaGetLastError();
        ggml_cuda_volta_qpn_census_note_skip(GGML_CUDA_VOLTA_QPN_SKIP_OOM);
        if (ggml_cuda_volta_qpn_log_enabled()) {
            GGML_LOG_INFO("%s: cudaMalloc(%zu B) failed, keeping native layout\n", __func__, nbytes);
        }
        return false;
    }

    qpn_launch_repack(type, data, scratch, n, k, stream);
    CUDA_CHECK(cudaMemcpyAsync(data, scratch, nbytes, cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(scratch));

    qpn_register(device, data, type, n, k, nbytes);

    // Load-time census: one atomic add per size column for a repack that actually happened.
    if (ggml_cuda_volta_qpn_log_enabled()) {
        const bool nvfp4 = type == GGML_TYPE_NVFP4;
        qpn_census_add(nvfp4 ? QPN_C_REPACKED_NVFP4 : QPN_C_REPACKED_FP8, 1);
        qpn_census_add(nvfp4 ? QPN_C_REPACKED_BYTES_NVFP4 : QPN_C_REPACKED_BYTES_FP8, (uint64_t) nbytes);
    }

    if (ggml_cuda_volta_qpn_trace_enabled()) {
        GGML_LOG_INFO("%s: repacked %s [K=%" PRId64 ", N=%" PRId64 "] (%zu B, %zu registered)\n",
                      __func__, ggml_type_name(type), k, n, nbytes, ggml_cuda_volta_qpn_count());
    }
    return true;
}

bool ggml_cuda_volta_qpn_repack_tensor(int device, ggml_tensor * tensor, cudaStream_t stream) {
    if (tensor == nullptr || tensor->data == nullptr) {
        return false;
    }

    // Strict runtime gating: this entry point refuses to repack on anything but sm_70, so a
    // caller that forgets ggml_cuda_volta_qpn_is_eligible() still cannot corrupt an sm_86
    // buffer that the shared convert/mmvq/mmq kernels must keep reading as native.
    const ggml_cuda_device_info & info = ggml_cuda_info();
    if (device < 0 || device >= info.device_count || info.devices[device].cc != GGML_CUDA_CC_VOLTA) {
        return false;
    }

    // The eligibility predicate is the only place that decides whether a repack may happen;
    // re-check the layout preconditions so this entry point is safe on its own.
    if (!qpn_shape_ok(tensor->type, tensor->ne[1], tensor->ne[0])) {
        ggml_cuda_volta_qpn_unregister_ptr(device, tensor->data);
        return false;
    }
    if (!ggml_cuda_volta_qpn_enabled()) {
        return false;
    }
    if (tensor->view_src != nullptr || !ggml_is_contiguous(tensor) || tensor->ne[2] != 1 || tensor->ne[3] != 1) {
        ggml_cuda_volta_qpn_unregister_ptr(device, tensor->data);
        return false;
    }
    if (std::strstr(tensor->name, "embd") != nullptr || (uintptr_t) tensor->data % 16 != 0) {
        ggml_cuda_volta_qpn_unregister_ptr(device, tensor->data);
        return false;
    }

    return ggml_cuda_volta_qpn_repack_raw(device, tensor->type, tensor->ne[1], tensor->ne[0], tensor->data, stream);
}

bool ggml_cuda_volta_qpn_unpack_to_scratch(int device, const ggml_tensor * tensor, void * scratch,
                                           size_t scratch_bytes, cudaStream_t stream) {
    if (tensor == nullptr || scratch == nullptr) {
        return false;
    }
    ggml_cuda_volta_qpn_entry entry;
    if (!ggml_cuda_volta_qpn_lookup(device, tensor->data, entry)) {
        return false;
    }
    const size_t nbytes = entry.type == GGML_TYPE_NVFP4 ? qpn_nvfp4_nbytes(entry.n, entry.k)
                                                        : qpn_fp8_nbytes(entry.n, entry.k);
    if (scratch_bytes < nbytes) {
        return false;
    }

    ggml_cuda_set_device(device);
    qpn_launch_unpack(entry.type, tensor->data, scratch, entry.n, entry.k, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return true;
}

void * ggml_cuda_volta_qpn_native_copy(int device, const ggml_tensor * tensor, cudaStream_t stream) {
    if (tensor == nullptr || tensor->data == nullptr) {
        return nullptr;
    }
    ggml_cuda_volta_qpn_entry entry;
    if (!ggml_cuda_volta_qpn_lookup(device, tensor->data, entry)) {
        return nullptr;
    }

    ggml_cuda_set_device(device);

    const size_t nbytes = entry.nbytes;
    void * scratch = nullptr;
    if (cudaMalloc(&scratch, nbytes) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    if (!ggml_cuda_volta_qpn_unpack_to_scratch(device, tensor, scratch, nbytes, stream)) {
        ggml_cuda_volta_qpn_release_native(scratch);
        return nullptr;
    }
    return scratch;
}

void ggml_cuda_volta_qpn_release_native(void * ptr) {
    if (ptr != nullptr) {
        CUDA_CHECK(cudaFree(ptr));
    }
}

// ---------------------------------------------------------------------------------------
// QPN-aware fallback dequantization
// ---------------------------------------------------------------------------------------

template <typename dst_t>
static void qpn_dequant_impl(int device, ggml_type expected, const ggml_tensor * tensor, dst_t * dst,
                             cudaStream_t stream) {
    GGML_ASSERT(tensor != nullptr);
    GGML_ASSERT(dst != nullptr);

    ggml_cuda_volta_qpn_entry entry;
    if (!ggml_cuda_volta_qpn_lookup(device, tensor->data, entry)) {
        GGML_ABORT("ggml_cuda_volta_qpn: dequant requested for a non-repacked tensor (%s)",
                   tensor->name);
    }
    GGML_ASSERT(entry.type == expected);

    ggml_cuda_set_device(device);
    qpn_launch_dequant<dst_t>(entry.type, tensor->data, dst, entry.n, entry.k, stream);
}

void ggml_cuda_volta_qpn_dequant_to_f16(int device, const ggml_tensor * tensor, half * dst, cudaStream_t stream) {
    qpn_dequant_impl<half>(device, tensor->type, tensor, dst, stream);
}

void ggml_cuda_volta_qpn_dequant_to_bf16(int device, const ggml_tensor * tensor, nv_bfloat16 * dst, cudaStream_t stream) {
    qpn_dequant_impl<nv_bfloat16>(device, tensor->type, tensor, dst, stream);
}

void ggml_cuda_volta_qpn_dequant_to_f32(int device, const ggml_tensor * tensor, float * dst, cudaStream_t stream) {
    qpn_dequant_impl<float>(device, tensor->type, tensor, dst, stream);
}

// ---------------------------------------------------------------------------------------
// FP16 activation staging
// ---------------------------------------------------------------------------------------

// The QPN GEMM contracts against an FP16 activation, so src1 is converted exactly once, before
// the kernel launch -- never inside the K loop. The F32 path reuses the identical per-stream
// cuBLAS src1 cache (see ggml_cuda_mul_mat_cublas_impl in ggml-cuda.cu) so consecutive
// projections of the same activation (Q/K/V, ffn_gate/ffn_up) share one converted buffer. That
// cache is invalidated by ggml_cuda_compute_forward on every write that can overlap src1, so
// reusing it here carries the same contract as reusing it for cuBLAS.
const half * ggml_cuda_volta_qpn_stage_f16(ggml_backend_cuda_context & ctx, const ggml_tensor * src1,
                                           ggml_cuda_pool_alloc<half> & pool_alloc, cudaStream_t stream) {
    GGML_ASSERT(src1 != nullptr);

    // Already FP16: the kernel reads the tensor payload directly, no staging at all.
    if (src1->type == GGML_TYPE_F16) {
        return (const half *) src1->data;
    }

    const auto convert = ggml_get_to_fp16_cuda(src1->type);
    if (convert == nullptr) {
        return nullptr;
    }

    const int64_t ne1 = ggml_nelements(src1);

    if (!ctx.is_capturing && src1->type == GGML_TYPE_F32 && ggml_is_contiguously_allocated(src1)) {
        const size_t nbytes = (size_t) ne1 * sizeof(half);
        constexpr size_t QPN_MAX_SRC1_CACHE_BYTES = 32 * 1024 * 1024;

        if (nbytes > 0 && nbytes <= QPN_MAX_SRC1_CACHE_BYTES) {
            auto & entry = ctx.cublas_src1_f16_cache[ctx.curr_stream_no];

            if (entry.src_ptr != src1->data || entry.nelements != ne1 || entry.dev_buf == nullptr) {
                if (entry.dev_buf_bytes < nbytes) {
                    if (entry.dev_buf != nullptr) {
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        CUDA_CHECK(cudaFree(entry.dev_buf));
                        entry.dev_buf        = nullptr;
                        entry.dev_buf_bytes  = 0;
                    }
                    if (cudaMalloc(&entry.dev_buf, nbytes) == cudaSuccess) {
                        entry.dev_buf_bytes = nbytes;
                    } else {
                        (void) cudaGetLastError();
                        entry.dev_buf = nullptr;
                    }
                }
                if (entry.dev_buf != nullptr) {
                    convert(src1->data, (half *) entry.dev_buf, ne1, stream);
                    entry.src_ptr   = src1->data;
                    entry.nelements = ne1;
                } else {
                    // Never leave a registration whose buffer is gone.
                    entry.src_ptr   = nullptr;
                    entry.nelements = 0;
                }
            }
            if (entry.dev_buf != nullptr) {
                return (const half *) entry.dev_buf;
            }
        }
    }

    pool_alloc.alloc((size_t) ne1);
    convert(src1->data, pool_alloc.get(), ne1, stream);
    return pool_alloc.get();
}

// ---------------------------------------------------------------------------------------
// sm_70 QPN GEMM: quadpair-split-N m8n8k4 kernels
// ---------------------------------------------------------------------------------------
//
// Geometry (identical to the reference QPN kernels in ninfer-v100-tpx):
//   * one warp = 4 quadpairs. The quadpair index qp = (lane >> 2) & 3 selects the group of eight
//     output rows (weight columns) and r = (lane & 3) + ((lane & 16) ? 4 : 0) selects the row
//     inside it, which is simultaneously this lane's A row (token) and its B column.
//   * a CTA covers 32 output rows and, via kTiles A tiles of 8 token rows, up to 8 * kTiles
//     tokens. T is therefore at most 16, which is the Phase 3 envelope.
//   * the SPLITK warps of the CTA split K, and each lane keeps its own 8-float accumulator per
//     A tile; the only barrier is the cross-warp K reduction in shared memory at the very end.
//   * every mma is `f32.f16.f16.f32`: FP32 accumulation, never FP16.
//
// Both kernels are compiled only for sm_70. Other architectures in the same translation unit get
// a trap stub that is unreachable because the host dispatch is gated on cc == GGML_CUDA_CC_VOLTA.

namespace {

struct qpn_gemm_schedule {
    static constexpr int k_cols_per_cta  = 32; // output rows per CTA (mma's N axis)
    static constexpr int k_rows_per_tile = 8;  // tokens per A tile (mma's M axis)
    static constexpr int k_group_k       = 16; // k values per NVFP4 block-scale group
    static constexpr int k_k_per_block   = 128; // k values per QPN8 code block
};

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 700

// One m8n8k4 slice (4 real k) with per-quadpair operands. Semantics follow llama.cpp's
// mma.cuh / ninfer's volta_mma.cuh: D[8x8 f32] += A[8x4 f16] * B[4x8 f16].
__device__ __forceinline__ void qpn_mma_qp_n(float (&d)[8], unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
                 "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9}, {%10, %11}, "
                 "{%0, %1, %2, %3, %4, %5, %6, %7};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
                   "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// Per-output-row scale (per-tensor when the scale tensor has one element, per-output-channel when
// it has ne01, or none at all). The reference and ggml_cuda_op_mul_mat_scale both apply it on the
// FP32 sum, so it lands in the epilogue.
__device__ __forceinline__ float qpn_x_scale(const float * __restrict__ x_scale, int x_scale_ne, int ocol) {
    if (x_scale == nullptr) {
        return 1.0f;
    }
    return x_scale_ne == 1 ? x_scale[0] : x_scale[ocol];
}

// ---------------------------------------------------------------------------------------
// m8n8k4 fragment addressing for the fused wide-prefill GEMM
// ---------------------------------------------------------------------------------------
//
// The fused kernel uses the *other* assignment of the same instruction than the skinny kernels
// above: tokens on the mma's 32-row A axis and output columns on its 8-row B axis. One warp then
// owns 8 output columns of a QPN tile and 32 tokens, which is what makes the weight get decoded
// once per CTA instead of once per 8-token launch.
//
//   A (tokens):  32 rows x 8 k, one half2-quad per lane, row == lane.
//   B (weights):  8 rows x 8 k, I-major-mirrored: row ((lane >> 4) * 4) + (lane & 3).
//   D (output):  32 tokens x 8 columns, 8 floats per lane.
//
// All three are taken from llama.cpp's ggml-cuda/mma.cuh through ninfer's volta_mma.cuh.
__device__ __forceinline__ int qpn_d_get_i(int l) {
    return (l & 2) + ((int) (threadIdx.x & 31) & ~2);
}
__device__ __forceinline__ int qpn_d_get_j(int l) {
    return ((int) (threadIdx.x & 31) & 2) + (l & 5);
}
__device__ __forceinline__ int qpn_k_get_i(int lane) {
    return ((lane >> 4) * 4) + (lane & 3);
}

#endif // !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 700

// The kernels themselves are declared for every architecture so that the host-side launches always
// resolve; each body selects the real implementation only on sm_70 and a trap stub elsewhere.

// QPN2: NVFP4 code plane + UE4M3 scale plane, both from the Phase 2 in-place split buffer.
//
// The grid carries `ceil(M / (kTiles*8))` blocks in y, so one instantiation covers a whole M range
// ("skinny" M = 17..64 included) without a second kernel: blockIdx.y selects the token tile.
template <int kTiles, int SPLITK, int NACC>
__global__ __launch_bounds__(SPLITK * 32,
        (kTiles >= 4 ? 8 : (kTiles == 1 ? 32 : 16)) / SPLITK < 1 ? 1
                                                               : (kTiles >= 4 ? 8 : (kTiles == 1 ? 32 : 16)) / SPLITK)
void qpn2_gemm_kernel(const uint8_t * __restrict__ codes,
                      const uint8_t * __restrict__ scales,
                      const half    * __restrict__ x,
                      const int n, const int k, const int m,
                      const float * __restrict__ x_scale, const int x_scale_ne,
                      float * __restrict__ dst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 700
    // m8n8k4 is Volta-only. This stub keeps -DCMAKE_CUDA_ARCHITECTURES=70;86 compiling and is
    // never launched: the host dispatch requires cc == GGML_CUDA_CC_VOLTA.
    (void) codes; (void) scales; (void) x; (void) n; (void) k; (void) m;
    (void) x_scale; (void) x_scale_ne; (void) dst;
    asm volatile("trap;");
#else
    constexpr int kCols = qpn_gemm_schedule::k_cols_per_cta;
    constexpr int kRows = qpn_gemm_schedule::k_rows_per_tile;
    const int m0 = (int) blockIdx.y * (kTiles * kRows); // first token of this CTA's tile

    __shared__ float cs[SPLITK][kTiles * kRows * kCols];

    const int lane = (int) (threadIdx.x & 31);
    const int warp = (int) (threadIdx.x >> 5);
    const int qp   = (lane >> 2) & 3;
    const int r    = (lane & 3) + ((lane & 16) ? 4 : 0);

    const int groups = k / qpn_gemm_schedule::k_group_k;

    // Even split of the K groups over the CTA's warps: g0 = warp * groups / SPLITK keeps the
    // imbalance at one group for every divisor, including groups < SPLITK (where the high warps
    // simply get an empty range and contribute zeros to the cross-warp reduce).
    const int g0   = (warp * groups) / SPLITK;
    const int gend = ((warp + 1) * groups) / SPLITK;

    const int64_t tile_base = (int64_t) blockIdx.x * groups * 32 + lane;

    const half2 rebias    = __float2half2_rn(16384.0f);
    const half2 scale_fix = __float2half2_rn(256.0f);

    float c[kTiles][NACC][8];
#pragma unroll
    for (int tile = 0; tile < kTiles; ++tile) {
#pragma unroll
        for (int a = 0; a < NACC; ++a) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { c[tile][a][i] = 0.0f; }
        }
    }

    auto group_body = [&](int grp, uint2 q2, uint8_t s8) {
        // 8 codes per word -> 8 half2 per decoder call; the pair of words covers the 16 k of one
        // NVFP4 group in strictly sequential k order (see qpn_nvfp4_decode_e2m1_quad).
        half2 b[8];
        qpn_nvfp4_decode_e2m1_quad(q2.x, rebias, *reinterpret_cast<half2 (*)[4]>(&b[0]));
        qpn_nvfp4_decode_e2m1_quad(q2.y, rebias, *reinterpret_cast<half2 (*)[4]>(&b[4]));

        // ggml_ue4m3_to_fp32(b) == E4M3(b) / 2 and kvalues_mxfp4[q] == 2 * E2M1(q), so the
        // product the reference dequantizer computes is exactly E4M3(b) * E2M1(q): the 2^-8 of
        // this decode and the 2^-14 of the code decode are both folded away here.
        const half2 sc2 = __hmul2(qpn_nvfp4_decode_e4m3_scale(s8), scale_fix);
#pragma unroll
        for (int j = 0; j < 8; ++j) { b[j] = __hmul2(b[j], sc2); }
        const unsigned * B = reinterpret_cast<const unsigned *>(b);

        const int kbase = grp * qpn_gemm_schedule::k_group_k;
#pragma unroll
        for (int tile = 0; tile < kTiles; ++tile) {
            // Clamping instead of a divergent `row < m` guard keeps the whole warp on one path:
            // the extra rows read a duplicate (valid) activation row and are simply never stored.
            const int local = m0 + tile * kRows + r;
            const int row   = local < m ? local : m - 1;
            const half * xrow = x + (int64_t) row * k + kbase;
            const uint4 raw0 = *reinterpret_cast<const uint4 *>(xrow);
            const uint4 raw1 = *reinterpret_cast<const uint4 *>(xrow + 8);
            const unsigned A[8] = { raw0.x, raw0.y, raw0.z, raw0.w, raw1.x, raw1.y, raw1.z, raw1.w };
            qpn_mma_qp_n(c[tile][0 % NACC], A[0], A[1], B[0], B[1]);
            qpn_mma_qp_n(c[tile][1 % NACC], A[2], A[3], B[2], B[3]);
            qpn_mma_qp_n(c[tile][2 % NACC], A[4], A[5], B[4], B[5]);
            qpn_mma_qp_n(c[tile][3 % NACC], A[6], A[7], B[6], B[7]);
        }
    };

    // Double-buffered prefetch: eight groups' loads (2 x kUnroll) stay in flight so a lane never
    // drains the load pipe at a batch boundary. Each lane reads only 8 code bytes + 1 scale byte
    // per group, so this is what keeps enough bytes in flight when K per warp is short. kTiles = 4
    // already spends 32 registers on the accumulators, so it keeps a shorter batch in flight to
    // stay inside the same residency budget instead of spilling.
    constexpr int kUnroll = kTiles >= 4 ? 2 : 4;
    int grp = g0;
    uint2      qq[kUnroll];
    uint8_t    ss[kUnroll];
    auto load_batch = [&](int base, uint2 (&q)[kUnroll], uint8_t (&sc)[kUnroll]) {
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const int64_t pi = tile_base + (int64_t) (base + u) * 32;
            q[u]  = __ldg(reinterpret_cast<const uint2 *>(codes) + pi);
            sc[u] = __ldg(scales + pi);
        }
    };
    if (grp + kUnroll <= gend) {
        load_batch(grp, qq, ss);
        for (; grp + 2 * kUnroll <= gend; grp += kUnroll) {
            uint2   qn[kUnroll];
            uint8_t sn[kUnroll];
            load_batch(grp + kUnroll, qn, sn);
#pragma unroll
            for (int u = 0; u < kUnroll; ++u) { group_body(grp + u, qq[u], ss[u]); }
#pragma unroll
            for (int u = 0; u < kUnroll; ++u) { qq[u] = qn[u]; ss[u] = sn[u]; }
        }
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) { group_body(grp + u, qq[u], ss[u]); }
        grp += kUnroll;
    }
    for (; grp < gend; ++grp) {
        const int64_t pi = tile_base + (int64_t) grp * 32;
        group_body(grp, __ldg(reinterpret_cast<const uint2 *>(codes) + pi), __ldg(scales + pi));
    }

    // Fold the independent accumulator chains together before the cross-warp reduce.
#pragma unroll
    for (int tile = 0; tile < kTiles; ++tile) {
#pragma unroll
        for (int a = 1; a < NACC; ++a) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { c[tile][0][i] += c[tile][a][i]; }
        }
    }
#pragma unroll
    for (int tile = 0; tile < kTiles; ++tile) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row_c = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int cl    = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
            cs[warp][(tile * kRows + row_c) * kCols + qp * kRows + cl] = c[tile][0][i];
        }
    }
    __syncthreads(); // the only barrier: cross-warp K reduce

    constexpr int kOut = kTiles * kRows * kCols;
    for (int e = (int) threadIdx.x; e < kOut; e += SPLITK * 32) {
        const int row  = m0 + e / kCols;
        const int cl   = e % kCols;
        const int ocol = (int) blockIdx.x * kCols + cl;
        if (row < m && ocol < n) {
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < SPLITK; ++w) { v += cs[w][e]; }
            // The group scale (and both decode rebias factors) were already applied per value
            // during the decode, so only the optional per-tensor / per-output-channel scale is
            // left, applied once to the FP32 sum.
            dst[(int64_t) row * n + ocol] = v * qpn_x_scale(x_scale, x_scale_ne, ocol);
        }
    }
#endif // sm_70
}

// QPN8: FP8-E4M3 code plane, [N/32 tile][K/128 block][8 sixteen-byte slices][lane32] uint4.
// `m0` behaves exactly as in qpn2_gemm_kernel.
template <int kTiles, int SPLITK, int NACC>
__global__ __launch_bounds__(SPLITK * 32,
        (kTiles >= 4 ? 8 : (kTiles == 1 ? 32 : 16)) / SPLITK < 1 ? 1
                                                               : (kTiles >= 4 ? 8 : (kTiles == 1 ? 32 : 16)) / SPLITK)
void qpn8_gemm_kernel(const uint8_t * __restrict__ codes,
                      const half    * __restrict__ x,
                      const int n, const int k, const int m,
                      const float * __restrict__ x_scale, const int x_scale_ne,
                      float * __restrict__ dst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 700
    (void) codes; (void) x; (void) n; (void) k; (void) m;
    (void) x_scale; (void) x_scale_ne; (void) dst;
    asm volatile("trap;");
#else
    constexpr int kCols = qpn_gemm_schedule::k_cols_per_cta;
    constexpr int kRows = qpn_gemm_schedule::k_rows_per_tile;
    const int m0 = (int) blockIdx.y * (kTiles * kRows); // first token of this CTA's tile

    __shared__ float cs[SPLITK][kTiles * kRows * kCols];

    const int lane = (int) (threadIdx.x & 31);
    const int warp = (int) (threadIdx.x >> 5);
    const int qp   = (lane >> 2) & 3;
    const int r    = (lane & 3) + ((lane & 16) ? 4 : 0);

    const int blocks = k / qpn_gemm_schedule::k_k_per_block;

    // Even split of the 128-k blocks over the warps; with `(warp * blocks) / SPLITK` every
    // divisor divides evenly (blocks = 1..7 and blocks = 40 both do), so no warp idles.
    const int b0   = (warp * blocks) / SPLITK;
    const int bend = ((warp + 1) * blocks) / SPLITK;

    const int64_t packed_tile_base = (int64_t) blockIdx.x * blocks * 8 * 32 + lane;

    float c[kTiles][NACC][8];
#pragma unroll
    for (int tile = 0; tile < kTiles; ++tile) {
#pragma unroll
        for (int a = 0; a < NACC; ++a) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { c[tile][a][i] = 0.0f; }
        }
    }

    for (int b = b0; b < bend; ++b) {
        // One 128-byte line per lane per iteration: 128 adjacent k, eight uint4 loads issued
        // before any of them is consumed.
        uint4 cw[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int64_t packed_index = packed_tile_base + (int64_t) (b * 8 + e) * 32;
            cw[e] = __ldg(reinterpret_cast<const uint4 *>(codes) + packed_index);
        }

#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint32_t words[4] = { cw[e].x, cw[e].y, cw[e].z, cw[e].w };
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                // Two words = 8 adjacent k = the four half2 that two mma slices consume.
                half2 b4[4];
                qpn_fp8_decode_quad(words[2 * u + 0], b4[0], b4[1]);
                qpn_fp8_decode_quad(words[2 * u + 1], b4[2], b4[3]);
                const unsigned * B = reinterpret_cast<const unsigned *>(b4);
                const int kbase = b * qpn_gemm_schedule::k_k_per_block + e * 16 + u * 8;

#pragma unroll
                for (int tile = 0; tile < kTiles; ++tile) {
                    // Same clamping trick as the QPN2 kernel: no divergent guard in the K loop.
                    const int local = m0 + tile * kRows + r;
                    const int row   = local < m ? local : m - 1;
                    const half * xrow = x + (int64_t) row * k + kbase;
                    const uint4 raw = *reinterpret_cast<const uint4 *>(xrow);
                    const unsigned A[4] = { raw.x, raw.y, raw.z, raw.w };
                    qpn_mma_qp_n(c[tile][0 % NACC], A[0], A[1], B[0], B[1]); // k slice 0
                    qpn_mma_qp_n(c[tile][1 % NACC], A[2], A[3], B[2], B[3]); // k slice 1
                }
            }
        }
    }

#pragma unroll
    for (int tile = 0; tile < kTiles; ++tile) {
#pragma unroll
        for (int a = 1; a < NACC; ++a) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { c[tile][0][i] += c[tile][a][i]; }
        }
    }
#pragma unroll
    for (int tile = 0; tile < kTiles; ++tile) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row_c = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int cl    = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
            cs[warp][(tile * kRows + row_c) * kCols + qp * kRows + cl] = c[tile][0][i];
        }
    }
    __syncthreads(); // the only barrier: cross-warp K reduce

    constexpr int kOut = kTiles * kRows * kCols;
    for (int e = (int) threadIdx.x; e < kOut; e += SPLITK * 32) {
        const int row  = m0 + e / kCols;
        const int cl   = e % kCols;
        const int ocol = (int) blockIdx.x * kCols + cl;
        if (row < m && ocol < n) {
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < SPLITK; ++w) { v += cs[w][e]; }
            // Row scale and the decode's 2^-8, together, once per output element. FP8 weights
            // carry no block scale plane, so this is the only scaling there is.
            const float scale = 256.0f * qpn_x_scale(x_scale, x_scale_ne, ocol);
            dst[(int64_t) row * n + ocol] = v * scale;
        }
    }
#endif // sm_70
}

// ---------------------------------------------------------------------------------------
// Candidate A: fused double-buffered tiled m8n8k4 wide-prefill GEMM
// ---------------------------------------------------------------------------------------
//
// The skinny kernels above decode the weight once per 8-token launch, which is exactly right when T
// is small and exactly wrong at prefill: T = 2048 became 256 launches that each re-read and
// re-decode the whole weight. This kernel keeps the weight decode but changes the tiling: one CTA
// stages its 32-row QPN tile into shared memory once per K step and every one of its tokens reuses
// it, so the weight is streamed once per CTA instead of once per 8 tokens.
//
// Geometry (4 warps = 128 threads):
//   * CTA tile = 32 output columns (exactly one QPN tile, so the global weight read is one
//     perfectly coalesced 32-lane transaction per packed unit) x (32 * MGROUPS) tokens.
//   * warp w owns output columns [8w, 8w + 8) of the tile -- the mma's 8-row B axis.
//   * kKStep = 32 k per pipeline step = two packed units (NVFP4 groups, QPN8 16-byte slices), so
//     warps 0 and 1 stage one unit each while all four warps stage the activation tile.
//   * grid = (n / 32, ceil(m / 32 * MGROUPS)): at the Qwen3.8-27B shapes and prefill M that is
//     thousands of CTAs, far past V100's 80 SMs, so no split-K and no atomics are needed.
//
// Both operands are decoded into shared memory exactly once per K step and never converted in the
// inner loop: `x` is the FP16 activation staged by ggml_cuda_volta_qpn_stage_f16 before the launch,
// and the weight arrives already in QPN order, so its decode is a register-only shift/permute that
// lands straight in the smem tile (no unshuffle: the Phase 2 nibble order is what makes
// nvfp4_decode_e2m1_quad's output adjacent-k, and QPN8's unit is 16 contiguous k bytes).
template <bool kFp8, int MGROUPS>
__global__ __launch_bounds__(128, (MGROUPS <= 2 ? 6 : 3))
void qpn_fused_gemm_kernel(const uint8_t * __restrict__ codes,
                           const uint8_t * __restrict__ scales,
                           const half    * __restrict__ x,
                           const int n, const int k, const int m,
                           const float * __restrict__ x_scale, const int x_scale_ne,
                           float * __restrict__ dst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 700
    // m8n8k4 is Volta-only; unreachable, the host dispatch requires cc == GGML_CUDA_CC_VOLTA.
    (void) codes; (void) scales; (void) x; (void) n; (void) k; (void) m;
    (void) x_scale; (void) x_scale_ne; (void) dst;
    asm volatile("trap;");
#else
    constexpr int kKTile  = 32;               // k per pipeline step (two 16-k packed units)
    constexpr int kPad    = 8;                // shared-memory pad: 16-byte lanes stay conflict free
    constexpr int kStride = kKTile + kPad;    // in half
    constexpr int kRows   = 32 * MGROUPS;     // token rows staged per CTA
    constexpr int kXUnits = kKTile / 8;       // 16-byte chunks per staged row

    __shared__ __align__(16) half xs[2][kRows][kStride];
    __shared__ __align__(16) half ws[2][32][kStride];

    const int lane = (int) (threadIdx.x & 31);
    const int warp = (int) (threadIdx.x >> 5);

    const int n0    = (int) blockIdx.x * 32;
    const int t0    = (int) blockIdx.y * kRows;
    const int tcnt  = m - t0 < kRows ? m - t0 : kRows;
    const int tile  = n0 >> 5;

    const half2 rebias = __float2half2_rn(16384.0f);

    // ---- weight staging: warps 0 and 1 carry one packed unit each -------------------------
    struct w_carry_t {
        uint2   q2;
        uint4   q4;
        uint8_t s8;
    };
    w_carry_t wc;

    auto w_prefetch = [&](int kbase) {
        if (warp >= 2) {
            return;
        }
        if constexpr (kFp8) {
            const int slice = (kbase % 128) / 16 + warp;
            const int64_t qi = ((int64_t) (tile * (k / 128) + kbase / 128) * 8 + slice) * 32 + lane;
            wc.q4 = __ldg(reinterpret_cast<const uint4 *>(codes) + qi);
        } else {
            const int64_t pi = ((int64_t) tile * (k / 16) + (kbase / 16 + warp)) * 32 + lane;
            wc.q2 = __ldg(reinterpret_cast<const uint2 *>(codes) + pi);
            wc.s8 = __ldg(scales + pi);
        }
    };

    auto w_commit = [&](int buf) {
        if (warp >= 2) {
            return;
        }
        // row_in_tile: the QPN2/QPN8 panel row this lane owns, independent of the k unit.
        const int row  = qpn_panel_row(0, lane);
        const int coff = warp * 16; // k offset of this warp's unit inside the kKStep window

        half2 v[8];
        if constexpr (kFp8) {
            const uint32_t words[4] = { wc.q4.x, wc.q4.y, wc.q4.z, wc.q4.w };
            // The 2^-8 the decode leaves in the value is folded into the 256x epilogue factor,
            // exactly like the skinny QPN8 kernel does.
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                qpn_fp8_decode_quad(words[i], v[2 * i + 0], v[2 * i + 1]);
            }
        } else {
            // The reference computes d * kvalues_mxfp4[q] with d == E4M3(b)/2 and kvalues == 2*E2M1,
            // i.e. E4M3 * E2M1. The decode already gives the bare E2M1 magnitude and 2^8 undoes the
            // 2^-8 of the scale decode, so the product is exactly the true weight value.
            const half2 sc = __hmul2(qpn_nvfp4_decode_e4m3_scale(wc.s8), qpn_fp8_scale256());
            qpn_nvfp4_decode_e2m1_quad(wc.q2.x, rebias, *reinterpret_cast<half2 (*)[4]>(&v[0]));
            qpn_nvfp4_decode_e2m1_quad(wc.q2.y, rebias, *reinterpret_cast<half2 (*)[4]>(&v[4]));
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                v[j] = __hmul2(v[j], sc);
            }
        }
        uint4 * out = reinterpret_cast<uint4 *>(&ws[buf][row][coff]);
        out[0] = *reinterpret_cast<const uint4 *>(&v[0]);
        out[1] = *reinterpret_cast<const uint4 *>(&v[4]);
    };

    // ---- activation staging: all four warps, one 16-byte chunk per thread per row group -----
    uint4 xc[MGROUPS];

    auto x_prefetch = [&](int kbase) {
#pragma unroll
        for (int it = 0; it < MGROUPS; ++it) {
            const int i   = (int) threadIdx.x + it * 128;
            const int row = i / kXUnits;
            const int seg = i % kXUnits;
            // Clamped instead of guarded: out-of-range rows read a duplicate (valid) token row and
            // are simply never stored by the epilogue.
            const int gr  = t0 + row < m ? t0 + row : m - 1;
            xc[it] = *reinterpret_cast<const uint4 *>(x + (int64_t) gr * k + kbase + seg * 8);
        }
    };

    auto x_commit = [&](int buf) {
#pragma unroll
        for (int it = 0; it < MGROUPS; ++it) {
            const int i   = (int) threadIdx.x + it * 128;
            *reinterpret_cast<uint4 *>(&xs[buf][i / kXUnits][(i % kXUnits) * 8]) = xc[it];
        }
    };

    float d[MGROUPS][8];
#pragma unroll
    for (int mg = 0; mg < MGROUPS; ++mg) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { d[mg][i] = 0.0f; }
    }

    w_prefetch(0);
    x_prefetch(0);
    w_commit(0);
    x_commit(0);

    int buf = 0;
    for (int kbase = 0; kbase < k; kbase += kKTile) {
        __syncthreads(); // the buffer committed last iteration is complete for every warp now
        const int  nxt      = kbase + kKTile;
        const bool has_next = nxt < k;
        if (has_next) {
            w_prefetch(nxt);
            x_prefetch(nxt);
        }

#pragma unroll
        for (int kk = 0; kk < kKTile; kk += 8) {
            const uint4 braw = *reinterpret_cast<const uint4 *>(&ws[buf][warp * 8 + qpn_k_get_i(lane)][kk]);
            const unsigned B[4] = { braw.x, braw.y, braw.z, braw.w };
#pragma unroll
            for (int mg = 0; mg < MGROUPS; ++mg) {
                const uint4 araw = *reinterpret_cast<const uint4 *>(&xs[buf][mg * 32 + lane][kk]);
                const unsigned A[4] = { araw.x, araw.y, araw.z, araw.w };
                // Two m8n8k4 slices of 4 real k each, FP32 accumulation.
                qpn_mma_qp_n(d[mg], A[0], A[1], B[0], B[1]);
                qpn_mma_qp_n(d[mg], A[2], A[3], B[2], B[3]);
            }
        }

        if (has_next) {
            w_commit(buf ^ 1);
            x_commit(buf ^ 1);
        }
        buf ^= 1;
    }

    // Epilogue: one FP32 multiply per output element. QPN8's 2^-8 is folded into the 256x factor
    // here, and the optional per-tensor / per-output-channel scale lands on the FP32 sum.
#pragma unroll
    for (int mg = 0; mg < MGROUPS; ++mg) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int row_t = mg * 32 + qpn_d_get_i(l);
            if (row_t >= tcnt) {
                continue;
            }
            const int ocol = n0 + warp * 8 + qpn_d_get_j(l);
            if (ocol >= n) {
                continue;
            }
            const float v = kFp8 ? d[mg][l] * 256.0f : d[mg][l];
            dst[(int64_t) (t0 + row_t) * n + ocol] = v * qpn_x_scale(x_scale, x_scale_ne, ocol);
        }
    }
#endif // sm_70
}

} // namespace

// ---------------------------------------------------------------------------------------
// sm_70 QPN GEMM entry points
// ---------------------------------------------------------------------------------------

// Route census + optional trace for every QPN launch site. The census slot is recorded
// unconditionally (a cheap no-op unless GGML_CUDA_VOLTA_QPN_LOG >= 1); the per-launch line is
// printed only at GGML_CUDA_VOLTA_QPN_LOG=2, so level 1 stays a single summary block.
static void qpn_note_launch(ggml_type type, ggml_cuda_volta_qpn_census_route route,
                            const char * variant, int n, int k, int m) {
    ggml_cuda_volta_qpn_census_note(type, route);
    if (!ggml_cuda_volta_qpn_trace_enabled()) {
        return;
    }
    static std::atomic<int> logged{0};
    const int seen = logged.fetch_add(1, std::memory_order_relaxed);
    if (seen < 64) {
        GGML_LOG_INFO("volta-qpn: route %s [K=%d, N=%d, T=%d] (%d)\n", variant, k, n, m, seen);
    }
}

bool ggml_cuda_volta_qpn_mul_mat_supported(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                           const ggml_tensor * src1, const ggml_tensor * dst) {
    if (src0 == nullptr || src1 == nullptr || dst == nullptr) {
        return false;
    }
    if (ctx.device < 0 || ctx.device >= ggml_cuda_info().device_count ||
            ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_VOLTA) {
        return false;
    }
    if (src0->type != GGML_TYPE_NVFP4 && src0->type != GGML_TYPE_F8_E4M3) {
        return false;
    }

    const int64_t ne00 = src0->ne[0]; // K
    const int64_t ne01 = src0->ne[1]; // N
    const int64_t ne11 = src1->ne[1]; // T

    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (dst->ne[2] != 1 || dst->ne[3] != 1 || dst->ne[1] != ne11 || dst->ne[0] != ne01) {
        return false;
    }
    // The skinny kernels hold at most four 8-token A tiles; anything wider is either the fused
    // wide-prefill kernel's job or the QPN-aware cuBLAS fallback's (see qpn_use_fused).
    if (ne11 < 1) {
        return false;
    }
    // Both QPN layouts are only ever produced for these shapes (see qpn_shape_ok).
    if (ne00 < 128 || ne00 % 128 != 0 || ne01 < 32 || ne01 % 32 != 0) {
        return false;
    }
    if (ne00 > INT32_MAX || ne01 > INT32_MAX) {
        return false;
    }
    if (src1->ne[0] != ne00) {
        return false;
    }
    if (!ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16 && src1->type != GGML_TYPE_F16) {
        return false;
    }
    // FP32 accumulate is requested: that is cuBLAS' job, and the QPN kernels always accumulate
    // in FP32 already, but a GGML_PREC_F32 request also means the caller wants the high-precision
    // weight path rather than a 4-bit or 8-bit tensor-core contract.
    if (ggml_prec_get_acc(dst) == GGML_PREC_F32) {
        return false;
    }

    const ggml_tensor * w_scale = ggml_get_src_scale(dst, 0);
    if (w_scale != nullptr) {
        if (w_scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(w_scale)) {
            return false;
        }
        const int64_t ns = ggml_nelements(w_scale);
        const bool per_tensor = ns == 1;
        const bool per_row    = w_scale->ne[0] == ne01 && ns == ne01;
        if (!per_tensor && !per_row) {
            return false;
        }
    }

    return true;
}

// ---------------------------------------------------------------------------------------
// prefill dispatch policy
// ---------------------------------------------------------------------------------------
//
// Three measured candidates for the wide-prefill regime, all reading the same QPN-repacked buffer:
//
//   "qpn"     skinny split-K kernels (the Phase 3 kernels). They decode the weight once per 8/16/32
//             token launch, which is optimal while T is small and increasingly wasteful past that.
//   "fused"   Candidate A, the fused tiled m8n8k4 GEMM below: weight decoded once per CTA tile, so
//             it stays bandwidth bound all the way through prefill.
//   "cublas"  Candidate B, the fast QPN-to-FP16 dequantizer followed by cuBLAS' TensorOp GEMM.
//
// GGML_CUDA_VOLTA_QPN_PREFILL_MODE selects between them for A/B benchmarking; "auto" (the default)
// applies the measured crossover in qpn_use_fused().
enum qpn_prefill_mode_t {
    QPN_PREFILL_AUTO = 0,
    QPN_PREFILL_FUSED,
    QPN_PREFILL_CUBLAS,
    QPN_PREFILL_QPN,
};

namespace {

// Not cached in a function-local static: the benchmark flips it between cases inside one process.
// Dispatching a MUL_MAT is serialized per backend context, so a relaxed read of the last parsed
// value is enough, and the pointer comparison keeps the common case to one getenv + compare.
qpn_prefill_mode_t qpn_prefill_mode() {
    static const char * cached_raw = nullptr;
    static qpn_prefill_mode_t cached = QPN_PREFILL_AUTO;
    const char * raw = std::getenv("GGML_CUDA_VOLTA_QPN_PREFILL_MODE");
    if (raw == cached_raw) {
        return cached;
    }
    cached_raw = raw;
    if (raw == nullptr || std::strcmp(raw, "auto") == 0) {
        cached = QPN_PREFILL_AUTO;
    } else if (std::strcmp(raw, "fused") == 0) {
        cached = QPN_PREFILL_FUSED;
    } else if (std::strcmp(raw, "cublas") == 0) {
        cached = QPN_PREFILL_CUBLAS;
    } else if (std::strcmp(raw, "qpn") == 0) {
        cached = QPN_PREFILL_QPN;
    } else {
        GGML_LOG_WARN("%s: unknown GGML_CUDA_VOLTA_QPN_PREFILL_MODE=\"%s\", using auto\n",
                      __func__, raw);
        cached = QPN_PREFILL_AUTO;
    }
    return cached;
}

// Measured on V100-SXM2-16GB (CUDA0) over the four Qwen3.8-27B projection shapes (5120x5120,
// 5120x17408, 17408x5120, 5120x15360), both quantized formats, M = 16..2048 -- full table in the
// Phase 4 benchmark log (build-win-cuda-v100/p4-bench-table.txt):
//
//   M <= 32         skinny wins on every shape. The whole 32-row QPN tile is split over 8 or 16
//                   warps, so the weight is still streamed once, and the fused kernel would waste
//                   most of its 32-token tile: 5120x5120 NVFP4 M=16 71 us vs fused 141 us and
//                   native (QPN=0) 116 us; M=32 85 us vs 125 / 135.
//   33 <= M <= 192  fused wins, 1.2-2.1x over both alternatives: M=64 132 us vs skinny 149 us and
//                   native 337 us; M=128 183 us vs 379 us (2.1x); 5120x17408 M=128 626 us vs
//                   1146 us (1.8x).
//   M > 192         dequant-to-FP16 + cuBLAS wins. The fused kernel is bounded by its 4-warp
//                   m8n8k4 throughput and re-reads the weight (M / 128) times, while cuBLAS reads
//                   the dequantized FP16 weight once: M=512 533 us vs fused 711 us, M=2048
//                   1578 us vs 2608 us (1.65x). M=256 is a wash (fused wins 3 of 5 cases by
//                   <=16%, loses 2 by <=9%), so the ceiling sits below it.
constexpr int QPN_FUSED_MIN_M = 33;
constexpr int QPN_FUSED_MAX_M = 192;

// Tokens per CTA in the fused kernel, and the matching MGROUPS template argument. One group is 32
// tokens (the mma's A axis); more groups amortize the weight decode over more tokens.
int qpn_fused_groups(int m) {
    return m <= 32 ? 1 : (m <= 64 ? 2 : 4);
}

int qpn_fused_rows(int m) {
    return 32 * qpn_fused_groups(m);
}

bool qpn_use_fused(int m, ggml_prec prec = GGML_PREC_UNDEFINED) {
    switch (qpn_prefill_mode()) {
        case QPN_PREFILL_FUSED:  return true;
        case QPN_PREFILL_QPN:
        case QPN_PREFILL_CUBLAS: return false;
        default: break;
    }
    // On Volta (sm_70), fast_bf16_hardware_available() is false, so ggml_cuda_mul_mat_cublas
    // downgrades GGML_PREC_BF16 (set by Qwen3.5/Qwen3.8 linear projections in llama-graph.cpp)
    // to FP32 cublasSgemm (~15 TFLOPS, no Tensor Cores). Our fused m8n8k4 kernel accumulates in
    // FP32 at ~41 TFLOPS directly from QPN panels (measured 2.60x faster at pp512: 2121 vs 816 t/s
    // with byte-identical greedy output), so keep all M >= QPN_FUSED_MIN_M on fused for PREC_BF16.
    if (prec == GGML_PREC_BF16) {
        return m >= QPN_FUSED_MIN_M;
    }
    return m >= QPN_FUSED_MIN_M && m <= QPN_FUSED_MAX_M;
}

// The skinny kernels cover M = 1..64 through their blockIdx.y token-tile loop (kTiles = 1, 2 or 4).
// Wider batches go to the fused kernel or to cuBLAS, which are the measured winners there.
bool qpn_skinny_available(int m) {
    return m <= 64;
}

} // namespace

// Which wide-prefill path the dispatcher picks for `m`: 0 = QPN-to-FP16 dequant + cuBLAS,
// 1 = skinny split-K QPN GEMM, 2 = fused tiled QPN GEMM. Exposed through the backend registry so
// the tests can pick the matching tolerance instead of duplicating the auto policy.
int ggml_cuda_volta_qpn_prefill_route(int m) {
    if (qpn_prefill_mode() == QPN_PREFILL_CUBLAS) {
        return 0;
    }
    if (qpn_use_fused(m)) {
        return 2;
    }
    return qpn_skinny_available(m) ? 1 : 0;
}

bool ggml_cuda_mul_mat_volta_qpn(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                 const ggml_tensor * src1, ggml_tensor * dst, const ggml_tensor * w_scale) {    GGML_ASSERT(ggml_cuda_volta_qpn_mul_mat_supported(ctx, src0, src1, dst));

    ggml_cuda_set_device(ctx.device);
    cudaStream_t stream = ctx.stream();

    const int n = (int) src0->ne[1];
    const int k = (int) src0->ne[0];
    const int m = (int) src1->ne[1];

    // "cublas" is the benchmark/A-B switch for Candidate B: hand the MUL_MAT straight back so the
    // caller runs the QPN-aware cuBLAS path, which dequantizes with the fast QPN-to-FP16 kernel.
    if (qpn_prefill_mode() == QPN_PREFILL_CUBLAS) {
        return false;
    }

    // One FP16 conversion of the activation, shared across sibling projections.
    ggml_cuda_pool_alloc<half> src1_alloc(ctx.pool());
    const half * x = ggml_cuda_volta_qpn_stage_f16(ctx, src1, src1_alloc, stream);
    if (x == nullptr) {
        return false;
    }

    const float * x_scale_d  = w_scale != nullptr ? (const float *) w_scale->data : nullptr;
    const int     x_scale_ne = w_scale != nullptr ? (int) ggml_nelements(w_scale) : 0;

    const uint8_t * wdata = (const uint8_t *) src0->data;
    float * dst_d = (float *) dst->data;

    // Both QPN layouts are byte-identical in their addressing structure ([tile][16-k unit][lane]),
    // so one launch body serves NVFP4 and FP8 and only the staged tile differs.
    const uint8_t * codes  = wdata;
    const uint8_t * scales = src0->type == GGML_TYPE_NVFP4
                          ? wdata + (size_t) n * (size_t) k / 2   // Phase 2 split planes
                          : nullptr;

    // ---- Candidate A: fused wide-prefill GEMM -----------------------------------------
    const bool fused_supported = m >= 1 && (int64_t) m <= (int64_t) INT32_MAX &&
                                 k % 128 == 0 && n % 32 == 0;
    if (fused_supported && qpn_use_fused(m, ggml_prec_get_acc(dst))) {
        const dim3 grid((unsigned) (n / 32), (unsigned) ((m + qpn_fused_rows(m) - 1) / qpn_fused_rows(m)));
        if (src0->type == GGML_TYPE_NVFP4) {
            switch (qpn_fused_groups(m)) {
                case 1:
                    qpn_fused_gemm_kernel<false, 1><<<grid, 128, 0, stream>>>(
                        codes, scales, x, n, k, m, x_scale_d, x_scale_ne, dst_d);
                    qpn_note_launch(src0->type, GGML_CUDA_VOLTA_QPN_ROUTE_FUSED, "fused2<1>", n, k, m);
                    break;
                case 2:
                    qpn_fused_gemm_kernel<false, 2><<<grid, 128, 0, stream>>>(
                        codes, scales, x, n, k, m, x_scale_d, x_scale_ne, dst_d);
                    qpn_note_launch(src0->type, GGML_CUDA_VOLTA_QPN_ROUTE_FUSED, "fused2<2>", n, k, m);
                    break;
                default:
                    qpn_fused_gemm_kernel<false, 4><<<grid, 128, 0, stream>>>(
                        codes, scales, x, n, k, m, x_scale_d, x_scale_ne, dst_d);
                    qpn_note_launch(src0->type, GGML_CUDA_VOLTA_QPN_ROUTE_FUSED, "fused2<4>", n, k, m);
                    break;
            }
        } else {
            switch (qpn_fused_groups(m)) {
                case 1:
                    qpn_fused_gemm_kernel<true, 1><<<grid, 128, 0, stream>>>(
                        codes, scales, x, n, k, m, x_scale_d, x_scale_ne, dst_d);
                    qpn_note_launch(src0->type, GGML_CUDA_VOLTA_QPN_ROUTE_FUSED, "fused8<1>", n, k, m);
                    break;
                case 2:
                    qpn_fused_gemm_kernel<true, 2><<<grid, 128, 0, stream>>>(
                        codes, scales, x, n, k, m, x_scale_d, x_scale_ne, dst_d);
                    qpn_note_launch(src0->type, GGML_CUDA_VOLTA_QPN_ROUTE_FUSED, "fused8<2>", n, k, m);
                    break;
                default:
                    qpn_fused_gemm_kernel<true, 4><<<grid, 128, 0, stream>>>(
                        codes, scales, x, n, k, m, x_scale_d, x_scale_ne, dst_d);
                    qpn_note_launch(src0->type, GGML_CUDA_VOLTA_QPN_ROUTE_FUSED, "fused8<4>", n, k, m);
                    break;
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    if (!qpn_skinny_available(m)) {
        return false; // the QPN-aware cuBLAS path takes over
    }

    // ---- Candidate "qpn": skinny split-K kernels, one K-split warp group per 8/16/32 tokens ----
    const int tiles   = m <= 8 ? 1 : (m <= 16 ? 2 : 4);
    const dim3 grid((unsigned) (n / qpn_gemm_schedule::k_cols_per_cta),
                    (unsigned) ((m + tiles * qpn_gemm_schedule::k_rows_per_tile - 1) /
                                (tiles * qpn_gemm_schedule::k_rows_per_tile)));

    if (src0->type == GGML_TYPE_NVFP4) {
        if (tiles == 1) {
            // Tall-and-thin weights have enough CTAs to afford the deeper K split; everything
            // else keeps the SPLITK=8 default, which was never worse on any measured shape.
            const int groups = k / qpn_gemm_schedule::k_group_k;
            if (groups >= 16 && n >= 16384) {
                qpn2_gemm_kernel<1, 16, 1><<<grid, 16 * 32, 0, stream>>>(
                    codes, scales, x, n, k, m, x_scale_d, x_scale_ne, dst_d);
                qpn_note_launch(src0->type, GGML_CUDA_VOLTA_QPN_ROUTE_QPN2_SKINNY, "qpn2<1,16,1>", n, k, m);
            } else {
                qpn2_gemm_kernel<1, 8, 1><<<grid, 8 * 32, 0, stream>>>(
                    codes, scales, x, n, k, m, x_scale_d, x_scale_ne, dst_d);
                qpn_note_launch(src0->type, GGML_CUDA_VOLTA_QPN_ROUTE_QPN2_SKINNY, "qpn2<1,8,1>", n, k, m);
            }
        } else if (tiles == 2) {
            qpn2_gemm_kernel<2, 8, 1><<<grid, 8 * 32, 0, stream>>>(
                codes, scales, x, n, k, m, x_scale_d, x_scale_ne, dst_d);
            qpn_note_launch(src0->type, GGML_CUDA_VOLTA_QPN_ROUTE_QPN2_SKINNY, "qpn2<2,8,1>", n, k, m);
        } else {
            qpn2_gemm_kernel<4, 8, 1><<<grid, 8 * 32, 0, stream>>>(
                codes, scales, x, n, k, m, x_scale_d, x_scale_ne, dst_d);
            qpn_note_launch(src0->type, GGML_CUDA_VOLTA_QPN_ROUTE_QPN2_SKINNY, "qpn2<4,8,1>", n, k, m);
        }
    } else {
        if (tiles == 1) {
            const int blocks = k / qpn_gemm_schedule::k_k_per_block;
            if (blocks >= 16 && n >= 16384) {
                qpn8_gemm_kernel<1, 16, 1><<<grid, 16 * 32, 0, stream>>>(
                    wdata, x, n, k, m, x_scale_d, x_scale_ne, dst_d);
                qpn_note_launch(src0->type, GGML_CUDA_VOLTA_QPN_ROUTE_QPN8_SKINNY, "qpn8<1,16,1>", n, k, m);
            } else {
                qpn8_gemm_kernel<1, 8, 1><<<grid, 8 * 32, 0, stream>>>(
                    wdata, x, n, k, m, x_scale_d, x_scale_ne, dst_d);
                qpn_note_launch(src0->type, GGML_CUDA_VOLTA_QPN_ROUTE_QPN8_SKINNY, "qpn8<1,8,1>", n, k, m);
            }
        } else if (tiles == 2) {
            qpn8_gemm_kernel<2, 8, 1><<<grid, 8 * 32, 0, stream>>>(
                wdata, x, n, k, m, x_scale_d, x_scale_ne, dst_d);
            qpn_note_launch(src0->type, GGML_CUDA_VOLTA_QPN_ROUTE_QPN8_SKINNY, "qpn8<2,8,1>", n, k, m);
        } else {
            qpn8_gemm_kernel<4, 8, 1><<<grid, 8 * 32, 0, stream>>>(
                wdata, x, n, k, m, x_scale_d, x_scale_ne, dst_d);
            qpn_note_launch(src0->type, GGML_CUDA_VOLTA_QPN_ROUTE_QPN8_SKINNY, "qpn8<4,8,1>", n, k, m);
        }
    }
    CUDA_CHECK(cudaGetLastError());

    return true;
}

// ---------------------------------------------------------------------------------------
// self test
// ---------------------------------------------------------------------------------------

namespace {

struct qpn_rng {
    uint32_t state;
    explicit qpn_rng(uint32_t seed) : state(seed ? seed : 0x9E3779B9u) {}
    uint32_t next() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    }
};

// Deterministic pseudo random bytes, with the documented edge values pinned at the start.
void qpn_test_fill(uint8_t * buf, size_t nbytes, uint32_t seed, bool nvfp4_unsigned_scales) {
    static const uint8_t edges[8] = {0x00, 0x7F, 0xFF, 0x80, 0x01, 0x7E, 0xF0, 0x0F};

    qpn_rng rng(seed);
    for (size_t i = 0; i < nbytes; ++i) {
        buf[i] = (uint8_t) rng.next();
    }
    for (size_t i = 0; i < nbytes && i < sizeof(edges); ++i) {
        buf[i] = edges[i];
    }

    if (nvfp4_unsigned_scales) {
        // UE4M3 scale bytes have no sign bit; clear it so the CPU oracle and the hardware
        // e4m3 conversion path agree bit for bit.
        for (size_t off = 0; off + sizeof(block_nvfp4) <= nbytes; off += sizeof(block_nvfp4)) {
            for (int s = 0; s < QK_NVFP4 / QK_NVFP4_SUB; ++s) {
                buf[off + s] &= 0x7F;
            }
        }
    }
}

// Host copy of the kvalues_mxfp4 table from ggml-common.h. In CUDA builds kvalues_mxfp4 is a
// `static const __device__` table, so a host oracle cannot read it directly. The self test
// verifies that this copy and the device table are identical before comparing any numbers.
constexpr int8_t qpn_kvalues_mxfp4_host[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

__global__ void qpn_dump_kvalues_kernel(int8_t * out) {
    for (int i = 0; i < 16; ++i) {
        out[i] = kvalues_mxfp4[i];
    }
}

// CPU oracle: identical arithmetic to dequantize_row_nvfp4 in ggml-quants.c.
void qpn_cpu_dequant_nvfp4(const uint8_t * native, float * out, int64_t n, int64_t k) {
    const int64_t blocks_per_row = k / QK_NVFP4;
    for (int64_t row = 0; row < n; ++row) {
        const block_nvfp4 * blocks = (const block_nvfp4 *) (native + row * blocks_per_row * sizeof(block_nvfp4));
        for (int64_t b = 0; b < blocks_per_row; ++b) {
            for (int s = 0; s < QK_NVFP4 / QK_NVFP4_SUB; ++s) {
                const float d = ggml_ue4m3_to_fp32(blocks[b].d[s]);
                float * yb = out + row * k + b * QK_NVFP4 + s * QK_NVFP4_SUB;
                for (int j = 0; j < QK_NVFP4_SUB / 2; ++j) {
                    const int8_t v0 = qpn_kvalues_mxfp4_host[blocks[b].qs[s * (QK_NVFP4_SUB / 2) + j] & 0x0F];
                    const int8_t v1 = qpn_kvalues_mxfp4_host[blocks[b].qs[s * (QK_NVFP4_SUB / 2) + j] >> 4];
                    yb[j + 0]                 = v0 * d;
                    yb[j + QK_NVFP4_SUB / 2]  = v1 * d;
                }
            }
        }
    }
}

// CPU oracle: identical arithmetic to dequantize_row_f8_e4m3 in ggml-quants.c.
void qpn_cpu_dequant_fp8(const uint8_t * native, float * out, int64_t nelem) {
    for (int64_t i = 0; i < nelem; ++i) {
        out[i] = ggml_f8_e4m3_to_fp32(native[i]);
    }
}

struct qpn_test_shape {
    int64_t k;
    int64_t n;
};

#define QPN_CHECK(cond, ...)                                                       \
    do {                                                                           \
        if (!(cond)) {                                                             \
            failed++;                                                              \
            GGML_LOG_ERROR("  FAIL %s:%d: ", __func__, __LINE__);                  \
            GGML_LOG_ERROR(__VA_ARGS__);                                           \
            GGML_LOG_ERROR("\n");                                                  \
        }                                                                          \
    } while (0)

int qpn_test_roundtrip_and_dequant(int device, const qpn_test_shape & shape, ggml_type type, int verbose) {
    const int64_t k = shape.k;
    const int64_t n = shape.n;

    const size_t nbytes = type == GGML_TYPE_NVFP4 ? qpn_nvfp4_nbytes(n, k) : qpn_fp8_nbytes(n, k);
    const size_t nelem  = (size_t) n * (size_t) k;

    int failed = 0;

    std::vector<uint8_t> host_native(nbytes);
    std::vector<uint8_t> host_back(nbytes);
    std::vector<uint8_t> host_qpn(nbytes);

    // ---- bit exact repack -> unpack round trip -----------------------------------------
    // Unmasked payload: every one of the 256 byte values must survive both directions.
    qpn_test_fill(host_native.data(), nbytes, 0x1234u + (uint32_t) (k * 31 + n), false);

    uint8_t * d_native = nullptr;
    uint8_t * d_qpn    = nullptr;
    uint8_t * d_back   = nullptr;
    CUDA_CHECK(cudaMalloc((void **) &d_native, nbytes));
    CUDA_CHECK(cudaMalloc((void **) &d_qpn, nbytes));
    CUDA_CHECK(cudaMalloc((void **) &d_back, nbytes));

    CUDA_CHECK(cudaMemcpy(d_native, host_native.data(), nbytes, cudaMemcpyHostToDevice));

    qpn_launch_repack(type, d_native, d_qpn, n, k, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    qpn_launch_unpack(type, d_qpn, d_back, n, k, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(host_back.data(), d_back, nbytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(host_qpn.data(), d_qpn, nbytes, cudaMemcpyDeviceToHost));

    QPN_CHECK(std::memcmp(host_native.data(), host_back.data(), nbytes) == 0,
              "%s [K=%" PRId64 ", N=%" PRId64 "]: repack->unpack round trip is not byte exact",
              ggml_type_name(type), k, n);

    // The repack must actually permute bytes (sanity check that the panel mapping is used).
    QPN_CHECK(std::memcmp(host_native.data(), host_qpn.data(), nbytes) != 0,
              "%s [K=%" PRId64 ", N=%" PRId64 "]: repack produced the identity permutation",
              ggml_type_name(type), k, n);

    if (verbose) {
        GGML_LOG_INFO("  %s [K=%" PRId64 ", N=%" PRId64 "]: round trip %s\n",
                      ggml_type_name(type), k, n,
                      std::memcmp(host_native.data(), host_back.data(), nbytes) == 0 ? "bit exact" : "MISMATCH");
    }

    // ---- QPN dequant vs CPU oracle ------------------------------------------------------
    // UE4M3 scale bytes are unsigned, so clear the sign bit: the CPU oracle decodes them as
    // unsigned while the CUDA path goes through __nv_fp8_e4m3. Code (nibble) bytes and FP8
    // element bytes keep their full 256-value range.
    qpn_test_fill(host_native.data(), nbytes, 0x5678u + (uint32_t) (k * 17 + n), type == GGML_TYPE_NVFP4);
    CUDA_CHECK(cudaMemcpy(d_native, host_native.data(), nbytes, cudaMemcpyHostToDevice));
    qpn_launch_repack(type, d_native, d_qpn, n, k, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> oracle(nelem);
    if (type == GGML_TYPE_NVFP4) {
        qpn_cpu_dequant_nvfp4(host_native.data(), oracle.data(), n, k);
    } else {
        qpn_cpu_dequant_fp8(host_native.data(), oracle.data(), nelem);
    }

    float       * d_f32 = nullptr;
    half        * d_f16 = nullptr;
    std::vector<float>    host_f32(nelem);
    std::vector<uint16_t> host_f16(nelem);

    CUDA_CHECK(cudaMalloc((void **) &d_f32, nelem * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **) &d_f16, nelem * sizeof(half)));

    qpn_launch_dequant<float>(type, d_qpn, d_f32, n, k, nullptr);
    qpn_launch_dequant<half> (type, d_qpn, d_f16, n, k, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(host_f32.data(), d_f32, nelem * sizeof(float), cudaMemcpyDeviceToHost));
    // Read the fp16 outputs as raw 16-bit patterns: ggml_fp16_to_fp32() takes ggml_fp16_t
    // (uint16_t) and an implicit __half -> integer conversion would numerically round instead
    // of reinterpret the bits.
    CUDA_CHECK(cudaMemcpy(host_f16.data(), d_f16, nelem * sizeof(uint16_t), cudaMemcpyDeviceToHost));

    double max_abs_f32 = 0.0;
    double max_abs_f16 = 0.0;
    size_t nan_mismatch = 0;
    for (size_t i = 0; i < nelem; ++i) {
        const float ref = oracle[i];
        const float got = host_f32[i];
        const float got16 = ggml_fp16_to_fp32(host_f16[i]);

        if (std::isnan(ref)) {
            if (!std::isnan(got) || !std::isnan(got16)) {
                nan_mismatch++;
            }
            continue;
        }
        max_abs_f32 = std::max(max_abs_f32, (double) std::fabs(ref - got));
        max_abs_f16 = std::max(max_abs_f16, (double) std::fabs(ref - got16));
    }

    QPN_CHECK(nan_mismatch == 0,
              "%s [K=%" PRId64 ", N=%" PRId64 "]: %zu NaN entries disagree with the CPU oracle",
              ggml_type_name(type), k, n, nan_mismatch);

    QPN_CHECK(max_abs_f32 == 0.0,
              "%s [K=%" PRId64 ", N=%" PRId64 "]: FP32 dequant max abs error %g != 0",
              ggml_type_name(type), k, n, max_abs_f32);

    QPN_CHECK(max_abs_f16 <= 1e-3,
              "%s [K=%" PRId64 ", N=%" PRId64 "]: FP16 dequant max abs error %g > 1e-3",
              ggml_type_name(type), k, n, max_abs_f16);

    if (verbose) {
        GGML_LOG_INFO("  %s [K=%" PRId64 ", N=%" PRId64 "]: dequant max abs error f32=%g f16=%g\n",
                      ggml_type_name(type), k, n, max_abs_f32, max_abs_f16);
    }

    CUDA_CHECK(cudaFree(d_f16));
    CUDA_CHECK(cudaFree(d_f32));
    CUDA_CHECK(cudaFree(d_back));
    CUDA_CHECK(cudaFree(d_qpn));
    CUDA_CHECK(cudaFree(d_native));

    return failed;
}

} // namespace

int ggml_cuda_volta_qpn_run_roundtrip_test(int device, int verbose) {
    ggml_cuda_set_device(device);

    static const qpn_test_shape shapes[] = {
        { 128,  32    },
        { 512,  128   },
        { 5120, 5120  },
    };

    int failed = 0;

    // The host oracle uses a copy of the device kvalues_mxfp4 table; verify they match first.
    {
        int8_t * d_table  = nullptr;
        int8_t   h_table[16] = {0};
        CUDA_CHECK(cudaMalloc((void **) &d_table, sizeof(h_table)));
        qpn_dump_kvalues_kernel<<<1, 1>>>(d_table);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(h_table, d_table, sizeof(h_table), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d_table));
        if (std::memcmp(h_table, qpn_kvalues_mxfp4_host, sizeof(h_table)) != 0) {
            GGML_LOG_ERROR("%s: host copy of kvalues_mxfp4 does not match the device table\n", __func__);
            failed++;
        }
    }
    for (const qpn_test_shape & shape : shapes) {
        if (verbose) {
            GGML_LOG_INFO("qpn self test: [K=%" PRId64 ", N=%" PRId64 "]\n", shape.k, shape.n);
        }
        failed += qpn_test_roundtrip_and_dequant(device, shape, GGML_TYPE_NVFP4,  verbose);
        failed += qpn_test_roundtrip_and_dequant(device, shape, GGML_TYPE_F8_E4M3, verbose);
    }

    GGML_LOG_INFO("%s: %s (%d failed checks)\n", __func__, failed == 0 ? "PASS" : "FAIL", failed);
    return failed;
}
