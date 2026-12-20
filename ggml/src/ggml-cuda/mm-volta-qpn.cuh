#pragma once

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

// Volta (sm_70) in-place QPN weight repacking for NVFP4 / FP8-E4M3 weights.
//
// Phase 2 scope: load-time in-place repacking of the native GGML weight layout into the
// QPN ("Quantized Panel Native") panel layout consumed by the sm_70 tensor-core GEMM
// kernels, plus the QPN-aware fallback dequantizers that keep the non-QPN compute paths
// correct while those GEMM kernels do not exist yet.
//
// The panel layouts are derived from, and bit-compatible with, the reference Volta
// inference engines:
//   * dnv2003/v100-skinny
//   * geoffwatts/ninfer-v100
//   * huangserva/ninfer-v100-tpx   (nvfp4_prepack_sm70.cu, fp8_prepack_sm70.cu)
//
// Design notes:
//   * The repack is *in place*: the QPN buffer is exactly the same allocation as the
//     native buffer, so steady-state VRAM is unchanged. The layouts are chosen so that
//     sizeof(QPN buffer) == ggml_nbytes(tensor) byte for byte.
//   * Both layouts are exactly invertible, so a QPN buffer can always be turned back into
//     the byte-exact native layout (needed for correct ggml_backend_tensor_get readback).
//   * Runtime gating is strict: repacking only ever happens when the device compute
//     capability is exactly GGML_CUDA_CC_VOLTA (sm_70). Other devices (sm_86 in the same
//     binary) keep the untouched native layout, so the shared convert/mmvq/mmq kernels
//     keep working unmodified.
//   * The Phase 2 repack/unpack/dequant kernels are plain CUDA and compile cleanly for
//     every architecture in -DCMAKE_CUDA_ARCHITECTURES=70;86. The Phase 3 QPN GEMM uses
//     Volta-only `mma.sync.aligned.m8n8k4` PTX, so every one of its device primitives and
//     kernel bodies is wrapped in `#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 700`
//     with an explicit trap stub for the other architectures; the macro below marks the
//     translation unit as participating in that split.

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 700
#define GGML_CUDA_VOLTA_QPN_ARCH_GUARD 1
#endif // !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 700

#include "common-context.cuh"

#include <cstddef>
#include <cstdint>

// ---------------------------------------------------------------------------------------
// environment / runtime gating
// ---------------------------------------------------------------------------------------

// GGML_CUDA_VOLTA_QPN: default enabled unless the value is exactly "0".
bool ggml_cuda_volta_qpn_enabled();

// GGML_CUDA_VOLTA_QPN_LOG: 0 = silent (default), 1 = aggregated route census (atomic counters plus
// one summary block at process exit), 2 = the same census plus the per-MUL_MAT route trace.
// "1"/"2" are the documented values; any other non-empty, non-"0" value counts as 1.
int  ggml_cuda_volta_qpn_log_level();
bool ggml_cuda_volta_qpn_log_enabled();   // level >= 1: census
bool ggml_cuda_volta_qpn_trace_enabled(); // level >= 2: per-op trace

// ---------------------------------------------------------------------------------------
// Route census (Phase 5)
// ---------------------------------------------------------------------------------------
//
// One flat snapshot of everything the Phase 2-5 machinery decided, so a single line-by-line
// reading of a real model run tells whether every NVFP4 / F8_E4M3 projection actually landed on
// a QPN kernel. All fields are plain counters (no pointers, no ownership).
struct ggml_cuda_volta_qpn_census {
    // load time: in-place repacks that happened
    uint64_t repacked_nvfp4       = 0;
    uint64_t repacked_fp8         = 0;
    uint64_t repacked_bytes_nvfp4 = 0;
    uint64_t repacked_bytes_fp8   = 0;
    // load time: candidate weights that stayed in the native layout
    uint64_t skipped_unaligned    = 0; // K % 128, N % 32 or 16 B pointer alignment
    uint64_t skipped_3d_or_noncontig = 0;
    uint64_t skipped_embd         = 0;
    uint64_t skipped_oom          = 0;
    // runtime: sm_70 MUL_MAT QPN dispatch, per route
    uint64_t calls_qpn2_skinny    = 0; // NVFP4, T <= 32
    uint64_t calls_qpn8_skinny    = 0; // F8_E4M3, T <= 32
    uint64_t calls_fused_nvfp4    = 0; // NVFP4, 33 <= T <= 192
    uint64_t calls_fused_fp8      = 0; // F8_E4M3, 33 <= T <= 192
    uint64_t calls_cublas_qpn_nvfp4 = 0; // T > 192 or GGML_PREC_F32: QPN->FP16 dequant + cuBLAS
    uint64_t calls_cublas_qpn_fp8 = 0;
    // runtime: sm_70 NVFP4 / F8_E4M3 MUL_MAT that never reached a QPN path
    uint64_t calls_fallback_nvfp4 = 0;
    uint64_t calls_fallback_fp8   = 0;

    // MUL_MATs that reached one of the three QPN routes (skinny, fused, QPN-aware cuBLAS).
    uint64_t routed() const {
        return calls_qpn2_skinny + calls_qpn8_skinny + calls_fused_nvfp4 + calls_fused_fp8 +
               calls_cublas_qpn_nvfp4 + calls_cublas_qpn_fp8;
    }
    uint64_t fallbacks() const { return calls_fallback_nvfp4 + calls_fallback_fp8; }
    bool any() const {
        return routed() != 0 || fallbacks() != 0 || repacked_nvfp4 != 0 || repacked_fp8 != 0 ||
               skipped_unaligned != 0 || skipped_3d_or_noncontig != 0 || skipped_embd != 0 || skipped_oom != 0;
    }
};

// Runs of a load-time repack attempt that did not happen (slot ids are internal to the census).
enum ggml_cuda_volta_qpn_census_skip {
    GGML_CUDA_VOLTA_QPN_SKIP_UNALIGNED = 0,
    GGML_CUDA_VOLTA_QPN_SKIP_3D_OR_NONCONTIG,
    GGML_CUDA_VOLTA_QPN_SKIP_EMBD,
    GGML_CUDA_VOLTA_QPN_SKIP_OOM,
};

// Runtime route counter hook (no-op unless GGML_CUDA_VOLTA_QPN_LOG >= 1). `type` must be NVFP4 or
// F8_E4M3; `route` follows the census slots below.
enum ggml_cuda_volta_qpn_census_route {
    GGML_CUDA_VOLTA_QPN_ROUTE_QPN2_SKINNY = 0,
    GGML_CUDA_VOLTA_QPN_ROUTE_QPN8_SKINNY,
    GGML_CUDA_VOLTA_QPN_ROUTE_FUSED,
    GGML_CUDA_VOLTA_QPN_ROUTE_CUBLAS_QPN,
    GGML_CUDA_VOLTA_QPN_ROUTE_FALLBACK,
};

// Notes one runtime route. `type` selects the NVFP4 or the F8_E4M3 column. Cheap by construction:
// when the census is off it is a single relaxed load of the cached environment snapshot.
void ggml_cuda_volta_qpn_census_note(ggml_type type, ggml_cuda_volta_qpn_census_route route);

// One load-time skip. Only candidate weights (NVFP4 / F8_E4M3) are ever counted; the skip counters
// are format-agnostic because the eligibility gate is.
void ggml_cuda_volta_qpn_census_note_skip(ggml_cuda_volta_qpn_census_skip skip);

// Snapshot of the counters. Safe to call from any thread.
ggml_cuda_volta_qpn_census ggml_cuda_volta_qpn_get_census();

// Prints the one-block census summary to stderr. Installed as a std::atexit handler the first time
// the census is latched, and also callable directly from tests. It deliberately does not go through
// GGML_LOG_INFO: the atexit path runs after llama.cpp may have torn its log callback down.
void ggml_cuda_volta_qpn_print_census();

// Zeroes every counter (tests only).
void ggml_cuda_volta_qpn_reset_census();

// Upload hook for the CUDA buffer backend: a full-tensor upload of an eligible NVFP4 / F8_E4M3
// weight is repacked in place, anything else (partial upload, ineligible tensor) drops the
// registration so the buffer keeps the native layout. Records the load-time census either way.
bool ggml_cuda_volta_qpn_maybe_repack_upload(int device, ggml_tensor * tensor, bool full_upload,
                                             cudaStream_t stream);

// ---------------------------------------------------------------------------------------
// registry
// ---------------------------------------------------------------------------------------

struct ggml_cuda_volta_qpn_entry {
    ggml_type type   = GGML_TYPE_COUNT;
    int64_t   n      = 0;
    int64_t   k      = 0;
    size_t    nbytes = 0;
};

// True when `tensor` satisfies every precondition for in-place repacking on a device with
// compute capability `cc`. Pure predicate: never touches the registry.
bool ggml_cuda_volta_qpn_is_eligible(int cc, const ggml_tensor * tensor);

// Registry lookups. `data` is the tensor data pointer (the key together with `device`).
bool ggml_cuda_volta_qpn_lookup(int device, const void * data, ggml_cuda_volta_qpn_entry & out);
bool ggml_cuda_volta_qpn_is_repacked(int device, const void * data, ggml_type type, int64_t n, int64_t k);
bool ggml_cuda_volta_qpn_is_repacked_ptr(int device, const void * data);

void ggml_cuda_volta_qpn_unregister_ptr(int device, const void * data);
// Drops every registration whose tensor data pointer lies inside [base, base + size).
// A tensor data pointer always starts inside the owning buffer allocation.
void ggml_cuda_volta_qpn_unregister_range(int device, const void * base, size_t size);
void ggml_cuda_volta_qpn_unregister_device(int device);

size_t ggml_cuda_volta_qpn_count();

// ---------------------------------------------------------------------------------------
// in-place repack / unpack
// ---------------------------------------------------------------------------------------

// Repacks `tensor->data` in place into the QPN layout and registers it. Returns true when
// the tensor is registered as repacked. On any failure (OOM for the temporary scratch,
// ineligible tensor, unsupported shape) the tensor keeps its native layout and is not
// registered, so every consumer keeps using the untouched native path.
bool ggml_cuda_volta_qpn_repack_tensor(int device, ggml_tensor * tensor, cudaStream_t stream);

// Repacks a raw [K, N] weight buffer (`nbytes == ggml_row_size(type, k) * n`) in place.
bool ggml_cuda_volta_qpn_repack_raw(int device, ggml_type type, int64_t n, int64_t k, void * data,
                                    cudaStream_t stream);

// Writes the byte-exact native layout of a repacked tensor into `scratch`. Used by the
// buffer readback hooks so ggml_backend_tensor_get stays bit-exact.
bool ggml_cuda_volta_qpn_unpack_to_scratch(int device, const ggml_tensor * tensor, void * scratch,
                                           size_t scratch_bytes, cudaStream_t stream);

// Returns a freshly cudaMalloc'd device buffer holding the byte-exact native layout of
// `tensor`, or nullptr when the tensor is not repacked (or the copy could not be made).
// Callers that read a weight buffer directly instead of through mul_mat use this so they
// never see the QPN panel layout. Release it with ggml_cuda_volta_qpn_release_native().
void * ggml_cuda_volta_qpn_native_copy(int device, const ggml_tensor * tensor, cudaStream_t stream);
void   ggml_cuda_volta_qpn_release_native(void * ptr);

// ---------------------------------------------------------------------------------------
// QPN-aware fallback dequantization (native destination layout, row major [N, K])
// ---------------------------------------------------------------------------------------

void ggml_cuda_volta_qpn_dequant_to_f16 (int device, const ggml_tensor * tensor, half         * dst, cudaStream_t stream);
void ggml_cuda_volta_qpn_dequant_to_bf16(int device, const ggml_tensor * tensor, nv_bfloat16  * dst, cudaStream_t stream);
void ggml_cuda_volta_qpn_dequant_to_f32 (int device, const ggml_tensor * tensor, float        * dst, cudaStream_t stream);

// ---------------------------------------------------------------------------------------
// sm_70 QPN GEMM (m8n8k4 tensor cores): NVFP4 -> QPN2, FP8-E4M3 -> QPN8
// ---------------------------------------------------------------------------------------
// Both kernels contract the panel weight against an FP16 activation with
// `mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32`, i.e. FP32 accumulation, and are gated on
// `T = src1->ne[1] in [1, 16]`: the A tile is 8 token rows, so T <= 8 uses kTiles = 1 and
// T <= 16 uses kTiles = 2.
//
// The activation is staged to FP16 exactly once per MUL_MAT (never inside the K loop) by
// ggml_cuda_volta_qpn_stage_f16, which shares the per-stream cuBLAS F32->F16 src1 cache so that
// consecutive projections of the same activation (Q/K/V, gate/up) pay for one conversion.

// True when the sm_70 QPN GEMM can compute this MUL_MAT. Purely structural: the caller has
// already established that src0 is a QPN-repacked weight buffer.
bool ggml_cuda_volta_qpn_mul_mat_supported(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                           const ggml_tensor * src1, const ggml_tensor * dst);

// Runs the QPN GEMM. `w_scale` is `ggml_get_src_scale(dst, 0)` (per-tensor or per-output-channel)
// or nullptr; when it is non-null it is folded into the epilogue and the caller must skip the
// separate scale pass. Returns false when the operation could not be handled, in which case the
// caller has to fall back to the QPN-aware cuBLAS path.
bool ggml_cuda_mul_mat_volta_qpn(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                 const ggml_tensor * src1, ggml_tensor * dst, const ggml_tensor * w_scale);

// Wide-prefill path the dispatcher picks for `m` tokens: 0 = QPN-to-FP16 dequant + cuBLAS,
// 1 = skinny split-K QPN GEMM, 2 = fused tiled QPN GEMM. `GGML_CUDA_VOLTA_QPN_PREFILL_MODE`
// (`auto` | `fused` | `cublas` | `qpn`) forces a candidate for A/B benchmarking.
int ggml_cuda_volta_qpn_prefill_route(int m);

// Stages `src1` as FP16 for the QPN GEMM. Returns nullptr when the conversion is unavailable.
// `pool_alloc` owns the buffer for the non-cached paths and must outlive the kernel launch.
const half * ggml_cuda_volta_qpn_stage_f16(ggml_backend_cuda_context & ctx, const ggml_tensor * src1,
                                           ggml_cuda_pool_alloc<half> & pool_alloc, cudaStream_t stream);

// ---------------------------------------------------------------------------------------
// self test (resolved from tests via ggml_backend_cuda_reg_get_proc_address)
// ---------------------------------------------------------------------------------------

// Bit-exact repack -> unpack round trip plus QPN-dequant vs CPU-oracle comparison for
// NVFP4 and FP8-E4M3. Returns 0 on success, otherwise the number of failed checks.
// `device` must be a CUDA device index; `verbose != 0` prints per-case detail.
int ggml_cuda_volta_qpn_run_roundtrip_test(int device, int verbose);
