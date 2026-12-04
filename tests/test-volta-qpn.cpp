// Volta (sm_70) QPN weight repacking unit test.
//
// Part 1 exercises the repack/unpack/dequant kernels directly through the self-test entry
// point registered on the CUDA backend:
//     ggml_cuda_volta_qpn_run_roundtrip_test
// Part 2 drives a real CUDA0 backend buffer through ggml_backend_tensor_set/get/memset so the
// in-place repacking hooks in ggml-cuda.cu are covered end to end. Device execution is skipped
// gracefully when the first CUDA device is not sm_70 (repacking is strictly gated to Volta, so
// on any other device the buffers legitimately stay in their native layout).
// Part 3 runs the real sm_70 m8n8k4 QPN GEMM (QPN2 for NVFP4, QPN8 for FP8-E4M3) through
// MUL_MAT on the Qwen3.8-27B projection shapes for M = 1..16, checks every result against an
// independent host oracle, and reports the effective weight bandwidth. Running the same binary
// with GGML_CUDA_VOLTA_QPN=0 measures the pre-QPN (MMVQ/MMQ/cuBLAS) baseline on identical work.
//
// The custom CUDA helpers are resolved through ggml_backend_reg_get_proc_address because
// ggml-cuda.dll only exports GGML_BACKEND_API symbols and proc addresses.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(_WIN32)
#   include <stdlib.h>
#   define qpn_setenv(name, value) _putenv_s((name), (value))
#else
#   include <stdlib.h>
#   define qpn_setenv(name, value) setenv((name), (value), 1)
#endif

typedef int  (*qpn_selftest_fn)   (int device, int verbose);
typedef bool (*qpn_is_repacked_fn)(int device, const void * data);

// Phase 5 route census. Must match struct ggml_cuda_volta_qpn_census in mm-volta-qpn.cuh field for
// field: the test cannot include that header (it is a CUDA translation unit) and resolves the
// accessors through ggml_backend_reg_get_proc_address instead.
struct qpn_census_t {
    uint64_t repacked_nvfp4;
    uint64_t repacked_fp8;
    uint64_t repacked_bytes_nvfp4;
    uint64_t repacked_bytes_fp8;
    uint64_t skipped_unaligned;
    uint64_t skipped_3d_or_noncontig;
    uint64_t skipped_embd;
    uint64_t skipped_oom;
    uint64_t calls_qpn2_skinny;
    uint64_t calls_qpn8_skinny;
    uint64_t calls_fused_nvfp4;
    uint64_t calls_fused_fp8;
    uint64_t calls_cublas_qpn_nvfp4;
    uint64_t calls_cublas_qpn_fp8;
    uint64_t calls_fallback_nvfp4;
    uint64_t calls_fallback_fp8;
};
typedef qpn_census_t (*qpn_get_census_fn)();
typedef void         (*qpn_census_noarg_fn)();

namespace {

int g_failed = 0;

void expect(bool ok, const char * what) {
    std::printf("  %-72s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) {
        g_failed++;
    }
}

// Everything part 3 needs to build a weight buffer on the real device.
struct dev_buffer_ctx_t {
    ggml_backend_buffer_type_t buft     = nullptr;
    int                        device   = 0;
    bool (*is_repacked)(int, const void *) = nullptr;
};

// Device index out of a device_id string such as "CUDA0".
int parse_device_index(const char * device_id) {
    if (device_id == nullptr) {
        return -1;
    }
    const char * p = device_id;
    while (*p != '\0' && (*p < '0' || *p > '9')) {
        ++p;
    }
    return *p == '\0' ? -1 : std::atoi(p);
}

// Deterministic pseudo random bytes; the QPN round trip must be byte exact, so any payload
// works as a probe. The extreme values are pinned at the start of every buffer.
void fill_payload(std::vector<uint8_t> & buf, uint32_t seed) {
    static const uint8_t edges[8] = {0x00, 0x7F, 0xFF, 0x80, 0x01, 0x7E, 0xF0, 0x0F};

    uint32_t state = seed != 0 ? seed : 0x9E3779B9u;
    for (size_t i = 0; i < buf.size(); ++i) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        buf[i] = (uint8_t) state;
    }
    for (size_t i = 0; i < buf.size() && i < sizeof(edges); ++i) {
        buf[i] = edges[i];
    }
}

void test_backend_buffer(ggml_backend_dev_t dev, int device_index, qpn_is_repacked_fn is_repacked) {
    static const ggml_type types[] = { GGML_TYPE_NVFP4, GGML_TYPE_F8_E4M3 };
    static const int64_t k = 512;
    static const int64_t n = 128;

    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (backend == nullptr) {
        std::printf("  CUDA backend init failed, skipping buffer round trip\n");
        return;
    }

    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);

    for (const ggml_type type : types) {
        char label[128];

        // no_alloc: tensor metadata only, the payload comes from the CUDA buffer
        ggml_init_params params = { /*.mem_size =*/ 4 * 1024 * 1024, /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
        ggml_context * ctx = ggml_init(params);
        ggml_tensor * tensor = ggml_new_tensor_2d(ctx, type, k, n);

        const size_t nbytes = ggml_nbytes(tensor);
        ggml_backend_buffer_t buf =
            ggml_backend_buft_alloc_buffer(buft, ggml_backend_buft_get_alloc_size(buft, tensor));
        if (buf == nullptr) {
            std::printf("  %s: CUDA buffer allocation failed, skipping\n", ggml_type_name(type));
            ggml_free(ctx);
            continue;
        }
        tensor->data   = ggml_backend_buffer_get_base(buf);
        tensor->buffer = buf;

        std::vector<uint8_t> in(nbytes);
        std::vector<uint8_t> out(nbytes);
        fill_payload(in, 0xC0FFEEu + (uint32_t) type);

        // ---- full upload: eligible weights are repacked in place --------------------
        ggml_backend_tensor_set(tensor, in.data(), 0, nbytes);
        const bool repacked = is_repacked(device_index, tensor->data);

        std::snprintf(label, sizeof(label), "%s: full set registered a QPN repack (volta=%s)",
                      ggml_type_name(type), repacked ? "yes" : "no");
        std::printf("  %-72s ok\n", label);

        // ---- full readback must be byte exact --------------------------------------
        std::memset(out.data(), 0, nbytes);
        ggml_backend_tensor_get(tensor, out.data(), 0, nbytes);
        std::snprintf(label, sizeof(label), "%s: full get is byte exact after set (nbytes=%zu)",
                      ggml_type_name(type), nbytes);
        expect(std::memcmp(in.data(), out.data(), nbytes) == 0, label);

        // ---- partial readback with an unaligned window crosses both planes ----------
        const size_t off = 37;
        const size_t sz  = nbytes > off + 1009 ? 1009 : nbytes - off;
        std::vector<uint8_t> part(sz);
        ggml_backend_tensor_get(tensor, part.data(), off, sz);
        std::snprintf(label, sizeof(label), "%s: partial get [%zu, %zu) is byte exact",
                      ggml_type_name(type), off, off + sz);
        expect(std::memcmp(in.data() + off, part.data(), sz) == 0, label);

        // ---- memset must invalidate the QPN registration ---------------------------
        ggml_backend_tensor_memset(tensor, 0, 0, nbytes);
        std::snprintf(label, sizeof(label), "%s: memset cleared the QPN registration",
                      ggml_type_name(type));
        expect(!is_repacked(device_index, tensor->data), label);

        // ---- a partial upload leaves the tensor in the native layout --------------
        // Only whole-tensor uploads are repacked: a partial upload writes native bytes over a
        // panel-layout buffer, so the registration has to be dropped rather than kept stale.
        ggml_backend_tensor_set(tensor, in.data(), off, sz);
        std::snprintf(label, sizeof(label), "%s: partial set cleared the QPN registration",
                      ggml_type_name(type));
        expect(!is_repacked(device_index, tensor->data), label);

        // ---- a full re-upload restores a usable, byte-exact state ----------------
        ggml_backend_tensor_set(tensor, in.data(), 0, nbytes);
        std::snprintf(label, sizeof(label), "%s: full re-set restored the QPN repack state (%s)",
                      ggml_type_name(type), repacked ? "yes" : "no");
        expect(is_repacked(device_index, tensor->data) == repacked, label);

        std::memset(out.data(), 0, nbytes);
        ggml_backend_tensor_get(tensor, out.data(), 0, nbytes);
        std::snprintf(label, sizeof(label), "%s: full re-set after partial set is byte exact",
                      ggml_type_name(type));
        expect(std::memcmp(in.data(), out.data(), nbytes) == 0, label);

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    ggml_backend_free(backend);
}

// ---------------------------------------------------------------------------------------
// Part 3: MUL_MAT parity + effective weight bandwidth
// ---------------------------------------------------------------------------------------

int g_mm_debug = 0;

// The backend picks the wide-prefill path itself (see the auto policy in mm-volta-qpn.cu); the
// tolerance below has to follow the same decision, so ask it through the registry instead of
// duplicating the policy. Returns 0 = QPN-to-FP16 dequant + cuBLAS, 1 = skinny split-K GEMM,
// 2 = fused tiled GEMM.
typedef int (*qpn_route_fn)(int m);
qpn_route_fn g_route = nullptr;

const char * qpn_route_name(int64_t m) {
    if (g_route == nullptr) {
        return "?";
    }
    switch (g_route((int) m)) {
        case 2:  return "fused";
        case 1:  return "qpn";
        default: return "cublas";
    }
}

// Host copies of the ggml UE4M3 activity-range scale and E4M3 element codecs. They reproduce
// ggml_ue4m3_to_fp32 / ggml_f8_e4m3_to_fp32 (ggml-impl.h) and kvalues_mxfp4 (ggml-common.h)
// exactly, so the oracle below sees the same numbers the kernels decode.
const int8_t k_qpn_kvalues_mxfp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

float qpn_ue4m3_to_fp32(uint8_t x) {
    if (x == 0 || x == 0x7F) {
        return 0.0f;
    }
    const int exp = (x >> 3) & 0x0F;
    const int man = x & 0x07;
    const float raw = exp == 0 ? std::ldexp((float) man, -9)
                              : std::ldexp(1.0f + (float) man / 8.0f, exp - 7);
    return raw * 0.5f;
}

float qpn_e4m3_to_fp32(uint8_t x) {
    const uint8_t magb = (uint8_t) (x & 0x7F);
    const int exp = (magb >> 3) & 0x0F;
    const int man = magb & 0x07;
    const float mag = exp == 0 ? std::ldexp((float) man, -9)
                               : std::ldexp(1.0f + (float) man / 8.0f, exp - 7);
    return (x & 0x80) ? -mag : mag;
}

int64_t qpn_row_bytes(ggml_type type, int64_t k) {
    return type == GGML_TYPE_NVFP4 ? (k / 64) * 36 : k;
}

// Dequantizes one native-layout weight row into `out[k]`.
void qpn_dequant_row(ggml_type type, const uint8_t * row, int64_t k, float * out) {
    if (type == GGML_TYPE_NVFP4) {
        const int64_t nblk = k / 64;
        for (int64_t b = 0; b < nblk; ++b) {
            const uint8_t * blk = row + b * 36;
            for (int s = 0; s < 4; ++s) {
                const float d = qpn_ue4m3_to_fp32(blk[s]);
                const uint8_t * qs = blk + 4 + s * 8;
                float * y = out + b * 64 + s * 16;
                for (int j = 0; j < 8; ++j) {
                    y[j]     = (float) k_qpn_kvalues_mxfp4[qs[j] & 0x0F] * d;
                    y[j + 8] = (float) k_qpn_kvalues_mxfp4[qs[j] >> 4]   * d;
                }
            }
        }
        return;
    }
    for (int64_t i = 0; i < k; ++i) {
        out[i] = qpn_e4m3_to_fp32(row[i]);
    }
}

// Random payload for a whole native weight buffer. Every byte of both formats keeps its full
// 256-value range (which makes the comparison harder than a real quantized checkpoint rather than
// easier) and no bytes are pinned, so every block scale is non-zero and the kernel is exercised
// over its whole dynamic range. FP8 NaN encodings (|x| == 0x7F) are folded to zero so that every
// value stays finite.
void qpn_fill_weight_payload(ggml_type type, std::vector<uint8_t> & buf, uint32_t seed) {
    uint32_t state = seed != 0 ? seed : 0x9E3779B9u;
    for (size_t i = 0; i < buf.size(); ++i) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        buf[i] = (uint8_t) state;
    }
    if (type == GGML_TYPE_F8_E4M3) {
        for (uint8_t & b : buf) {
            if ((b & 0x7F) == 0x7F) {
                b = (uint8_t) (b & 0x80);
            }
        }
    } else {
        // UE4M3 is an *unsigned* format: ggml_fp32_to_ue4m3 never emits the sign bit, and the CPU
        // dequantizer (ggml_ue4m3_to_fp32) ignores it, while the CUDA one honours it. No real
        // checkpoint can contain a signed scale byte, so the payload keeps the sign bit clear (like
        // the Phase 2 round-trip payload) and every group scaling factor non-zero.
        for (size_t off = 0; off + 36 <= buf.size(); off += 36) {
            for (int s = 0; s < 4; ++s) {
                uint8_t & v = buf[off + s];
                v = (uint8_t) (v & 0x7F);
                if (v == 0 || v == 0x7F) {
                    v = 0x40; // E4M3 1.0
                }
            }
        }
    }
}

struct qpn_mm_shape {
    int64_t k;
    int64_t n;
};

// A per-tensor scale of 1.0 keeps the comparison purely about the kernel; the per-output-channel
// case exercises the epilogue gather.
bool qpn_run_mul_mat(ggml_backend_t backend, ggml_tensor * a, const std::vector<float> & act,
                     int64_t m, bool per_row_scale, const std::vector<float> & scale,
                     std::vector<float> & out, double & us) {    const int64_t k = a->ne[0];
    const int64_t n = a->ne[1];

    ggml_init_params params = { /*.mem_size =*/ 1024 * 1024, /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        return false;
    }

    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, m);
    ggml_tensor * s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, per_row_scale ? n : 1);
    ggml_tensor * dst = ggml_mul_mat_ext(ctx, a, b, s, nullptr);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, dst);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buf == nullptr) {
        std::printf("    buffer allocation for M=%lld failed\n", (long long) m);
        ggml_free(ctx);
        return false;
    }

    ggml_backend_tensor_set(b, act.data(), 0, act.size() * sizeof(float));
    ggml_backend_tensor_set(s, scale.data(), 0, scale.size() * sizeof(float));

    bool ok = true;
    constexpr int kWarmup = 3;
    constexpr int kReps   = 20;
    for (int i = 0; i < kWarmup && ok; ++i) {
        ok = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    }
    if (ok) {
        ggml_backend_synchronize(backend);
        const int64_t t0 = ggml_time_us();
        for (int i = 0; i < kReps && ok; ++i) {
            ok = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
        }
        ggml_backend_synchronize(backend);
        us = (double) (ggml_time_us() - t0) / (double) kReps;
    }

    out.resize((size_t) (n * m));
    if (ok) {
        ggml_backend_tensor_get(dst, out.data(), 0, out.size() * sizeof(float));
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

// Two independent accuracy metrics: NMSE against the host oracle (catches systematic decode errors)
// and the relative max error (catches a single wrong lane, which NMSE can hide under K terms).
//
// The tolerances depend on which path produced the result:
//   * the sm_70 QPN GEMM decodes the weights exactly like the oracle and only rounds the activation
//     to FP16, so the two agree to summation order (1e-5 NMSE is already generous),
//   * the QPN-aware cuBLAS fallback (T > 16) dequantizes the whole weight to FP16 first, which
//     costs ~1e-3 relative per element: still orders of magnitude tighter than the quantization
//     error a 4-bit or 8-bit weight carries,
//   * the GGML_CUDA_VOLTA_QPN=0 baseline keeps the native layout and runs the pre-QPN paths
//     (MMVQ quantizes the activation to q8_1), so its numbers are reported for information only.
enum qpn_mm_tol {
    QPN_MM_TOL_INFO = 0,
    QPN_MM_TOL_QPN_GEMM,
    QPN_MM_TOL_QPN_CUBLAS,
};

void qpn_check_accuracy(ggml_type type, const qpn_mm_shape & shape, int64_t m, float scale_value,
                        const std::vector<float> & got, const std::vector<float> & ref,
                        qpn_mm_tol tol) {
    double sum_sq = 0.0;
    double err_sq = 0.0;
    double max_abs = 0.0;
    double max_ref = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = ref[i];
        const double e = (double) got[i] - r;
        sum_sq += r * r;
        err_sq += e * e;
        max_abs = std::max(max_abs, std::fabs(e));
        max_ref = std::max(max_ref, std::fabs(r));
    }
    const double nmse = sum_sq > 0.0 ? err_sq / sum_sq : err_sq;
    const double rel  = max_ref > 0.0 ? max_abs / max_ref : max_abs;

    char label[256];
    std::snprintf(label, sizeof(label),
                  "%s MUL_MAT K=%lld N=%lld M=%lld scale=%g (nmse=%.2e rel=%.2e)",
                  ggml_type_name(type), (long long) shape.k, (long long) shape.n, (long long) m,
                  (double) scale_value, nmse, rel);
    if (tol == QPN_MM_TOL_INFO) {
        std::printf("  [info] %s\n", label);
        return;
    }
    const double nmse_tol = tol == QPN_MM_TOL_QPN_GEMM ? 1e-5 : 1e-3;
    const double rel_tol  = tol == QPN_MM_TOL_QPN_GEMM ? 1e-4 : 5e-3;
    expect(nmse <= nmse_tol && rel <= rel_tol, label);
}

// Delta-activation diagnostic: one unit impulse at k = k0 makes output row r equal W[r][k0], so a
// mismatch points straight at the lane -> (row, k) mapping instead of at the arithmetic.
void qpn_debug_delta(ggml_backend_t backend, ggml_tensor * a, ggml_type type) {
    const int64_t k = a->ne[0];
    const int64_t n = a->ne[1];
    const int64_t row_bytes = qpn_row_bytes(type, k);
    const int64_t probe_span = 64;

    std::vector<uint8_t> payload((size_t) (n * row_bytes));
    ggml_backend_tensor_get(a, payload.data(), 0, payload.size());

    std::vector<float> wrow0((size_t) k);
    qpn_dequant_row(type, payload.data(), k, wrow0.data());
    std::vector<float> wrow1((size_t) k);
    qpn_dequant_row(type, payload.data() + row_bytes, k, wrow1.data());

    std::printf("    [delta] W[0][0..15]:");
    for (int64_t j = 0; j < 16; ++j) {
        std::printf(" %g", (double) wrow0[(size_t) j]);
    }
    std::printf("\n");

    std::vector<float> scale_one(1, 1.0f);
    for (int64_t k0 = 0; k0 < probe_span; ++k0) {
        std::vector<float> act((size_t) k, 0.0f);
        act[(size_t) k0] = 1.0f;
        std::vector<float> out;
        double us = 0.0;
        if (!qpn_run_mul_mat(backend, a, act, 1, false, scale_one, out, us)) {
            return;
        }
        // Which position inside the first 16-element group does out[0] actually come from?
        int64_t best_j = -1;
        double best_err = 0.0;
        for (int64_t j = 0; j < probe_span; ++j) {
            const double err = std::fabs((double) out[0] - wrow0[(size_t) j]);
            if (best_j < 0 || err < best_err) {
                best_j   = j;
                best_err = err;
            }
        }
        std::printf("    [delta] k0=%3lld out[0]=%12.6g W[0][k0]=%12.6g -> W[0][%3lld] (err %.2e) | "
                    "out[1]=%12.6g W[1][k0]=%12.6g\n",
                    (long long) k0, (double) out[0], (double) wrow0[(size_t) k0], (long long) best_j,
                    best_err, (double) out[1], (double) wrow1[(size_t) k0]);
    }
}

// One (type, shape) pair: upload once, then check + time every batch size.
void qpn_test_mul_mat(ggml_backend_t backend, dev_buffer_ctx_t buft_ctx, ggml_type type,
                      const qpn_mm_shape & shape, const std::vector<int64_t> & batches) {
    const int64_t k = shape.k;
    const int64_t n = shape.n;
    const int64_t row_bytes = qpn_row_bytes(type, k);
    const size_t nbytes = (size_t) (n * row_bytes);

    std::vector<uint8_t> payload(nbytes);
    qpn_fill_weight_payload(type, payload, 0xBEEF0000u + (uint32_t) type * 7919u + (uint32_t) k);

    // The weight lives in its own context/buffer so the upload triggers the in-place repack and the
    // buffer stays valid across all batch sizes.
    ggml_init_params params = { 1024 * 1024, nullptr, true };
    ggml_context * wctx = ggml_init(params);
    ggml_tensor * a = ggml_new_tensor_2d(wctx, type, k, n);
    ggml_backend_buffer_t wbuf =
        ggml_backend_buft_alloc_buffer(buft_ctx.buft, ggml_backend_buft_get_alloc_size(buft_ctx.buft, a));
    if (wbuf == nullptr) {
        std::printf("  %s K=%lld N=%lld: weight buffer allocation failed, skipping\n",
                    ggml_type_name(type), (long long) k, (long long) n);
        ggml_free(wctx);
        return;
    }
    a->data   = ggml_backend_buffer_get_base(wbuf);
    a->buffer = wbuf;

    ggml_backend_tensor_set(a, payload.data(), 0, nbytes);
    const bool repacked = buft_ctx.is_repacked != nullptr &&
                          buft_ctx.is_repacked(buft_ctx.device, a->data);

    std::printf("  [mm] %s K=%lld N=%lld repacked=%s (%.1f MiB)\n", ggml_type_name(type),
                (long long) k, (long long) n, repacked ? "yes" : "no", (double) nbytes / (1024.0 * 1024.0));

    // Host oracle: dequantize one weight row at a time so a 5120x17408 weight never has to be
    // materialized as F32 (356 MB).
    const int64_t max_m = *std::max_element(batches.begin(), batches.end());

    std::vector<float> act((size_t) (k * max_m));
    {
        uint32_t state = 0x1234567u + (uint32_t) k;
        for (float & v : act) {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            // Normal-ish activations, rounded to FP16 exactly like the kernel's staging does.
            const float raw = (float) ((int32_t) (state >> 8) - (1 << 23)) / (float) (1 << 23);
            v = ggml_fp16_to_fp32(ggml_fp32_to_fp16(raw * 3.0f));
        }
    }

    std::vector<float> scale_one(1, 1.0f);
    std::vector<float> scale_row((size_t) n);
    {
        uint32_t state = 0x89ABCDEFu;
        for (float & v : scale_row) {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            v = 0.5f + (float) (state & 0xFFFFu) / 65535.0f;
        }
    }

    std::vector<float> ref((size_t) (n * max_m), 0.0f);
    std::vector<float> wrow((size_t) k);
    for (int64_t r = 0; r < n; ++r) {
        qpn_dequant_row(type, payload.data() + r * row_bytes, k, wrow.data());
        for (int64_t mi = 0; mi < max_m; ++mi) {
            float acc = 0.0f;
            const float * ar = act.data() + mi * k;
            for (int64_t kk = 0; kk < k; ++kk) {
                acc += wrow[kk] * ar[kk];
            }
            ref[(size_t) (r + mi * n)] = acc;
        }
    }

    for (const int64_t m : batches) {
        std::vector<float> act_m(act.begin(), act.begin() + (size_t) (k * m));
        std::vector<float> out;
        double us = 0.0;
        if (!qpn_run_mul_mat(backend, a, act_m, m, false, scale_one, out, us)) {
            std::printf("  %s K=%lld N=%lld M=%lld: MUL_MAT failed\n", ggml_type_name(type),
                        (long long) k, (long long) n, (long long) m);
            g_failed++;
            continue;
        }

        std::vector<float> ref_m(ref.begin(), ref.begin() + (size_t) (n * m));
        qpn_mm_tol tol = QPN_MM_TOL_INFO;
        if (repacked) {
            const char * route = qpn_route_name(m);
            // The tensor-core paths decode the weights exactly like the oracle and only round the
            // activation to FP16; the QPN-to-FP16 + cuBLAS fallback dequantizes the whole weight
            // to FP16 first, which costs ~1e-3 relative per element.
            tol = std::strcmp(route, "cublas") == 0 ? QPN_MM_TOL_QPN_CUBLAS : QPN_MM_TOL_QPN_GEMM;
        }
        qpn_check_accuracy(type, shape, m, 1.0f, out, ref_m, tol);

        const double gbps = us > 0.0 ? (double) nbytes / (us * 1000.0) : 0.0;
        std::printf("  [perf] %s K=%lld N=%lld M=%lld us=%.1f gbps=%.1f\n", ggml_type_name(type),
                    (long long) k, (long long) n, (long long) m, us, gbps);
    }

    if (g_mm_debug) {
        qpn_debug_delta(backend, a, type);
    }

    // Per-output-channel scale: exercises the epilogue gather with a scale that is not uniform.
    // Checked against the oracle scaled row-wise, on the smallest batch size only (the scale
    // handling is independent of T).
    {
        const int64_t m = batches.front();
        std::vector<float> act_m(act.begin(), act.begin() + (size_t) (k * m));
        std::vector<float> out;
        double us = 0.0;
        if (qpn_run_mul_mat(backend, a, act_m, m, true, scale_row, out, us)) {
            std::vector<float> ref_row((size_t) (n * m));
            for (int64_t r = 0; r < n; ++r) {
                for (int64_t mi = 0; mi < m; ++mi) {
                    ref_row[(size_t) (r + mi * n)] = ref[(size_t) (r + mi * n)] * scale_row[(size_t) r];
                }
            }
            char label[256];
            double max_abs = 0.0;
            double max_ref = 0.0;
            for (size_t i = 0; i < ref_row.size(); ++i) {
                max_abs = std::max(max_abs, (double) std::fabs((double) out[i] - ref_row[i]));
                max_ref = std::max(max_ref, (double) std::fabs(ref_row[i]));
            }
            std::snprintf(label, sizeof(label),
                          "%s MUL_MAT K=%lld N=%lld M=%lld per-output-channel scale (max rel=%.2e)",
                          ggml_type_name(type), (long long) k, (long long) n, (long long) m,
                          max_ref > 0.0 ? max_abs / max_ref : max_abs);
            const bool ok_scale = max_ref > 0.0 && max_abs / max_ref <= 1e-4;
            if (repacked) {
                expect(ok_scale, label);
            } else {
                std::printf("  [info] %s\n", label);
            }
        } else {
            std::printf("  %s K=%lld N=%lld: per-output-channel scale MUL_MAT failed\n",
                        ggml_type_name(type), (long long) k, (long long) n);
            g_failed++;
        }
    }

    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
}

// ---------------------------------------------------------------------------------------
// Part 4: wide-prefill gates (M = 17..2048, odd batch sizes, every prefill mode)
// ---------------------------------------------------------------------------------------

void qpn_set_prefill_mode(const char * mode) {
    qpn_setenv("GGML_CUDA_VOLTA_QPN_PREFILL_MODE", mode);
}

const char * qpn_current_prefill_mode() {
    const char * env = std::getenv("GGML_CUDA_VOLTA_QPN_PREFILL_MODE");
    return env != nullptr ? env : "auto";
}

// The odd / non-multiple-of-32 batch sizes Phase 4 has to cover, on shapes small enough that the
// host oracle stays cheap. Every mode is checked against the same reference so the fused tiled
// kernel, the skinny split-K kernels and the QPN-to-FP16 + cuBLAS fallback are all gated.
void qpn_test_wide_prefill(ggml_backend_t backend, dev_buffer_ctx_t buft_ctx, ggml_type type) {
    static const qpn_mm_shape shapes[] = { { 512, 256 }, { 128, 512 } };
    static const int64_t bs[] = { 17, 33, 65, 100, 129, 257, 513, 2048 };
    static const char * modes[] = { "fused", "cublas", "auto", "qpn" };

    for (const qpn_mm_shape & shape : shapes) {
        const int64_t k = shape.k;
        const int64_t n = shape.n;
        const int64_t row_bytes = qpn_row_bytes(type, k);
        const size_t nbytes = (size_t) (n * row_bytes);

        std::vector<uint8_t> payload(nbytes);
        qpn_fill_weight_payload(type, payload, 0xC0FFEEu + (uint32_t) type * 31u + (uint32_t) k);

        ggml_init_params params = { 1024 * 1024, nullptr, true };
        ggml_context * wctx = ggml_init(params);
        ggml_tensor * a = ggml_new_tensor_2d(wctx, type, k, n);
        ggml_backend_buffer_t wbuf =
            ggml_backend_buft_alloc_buffer(buft_ctx.buft, ggml_backend_buft_get_alloc_size(buft_ctx.buft, a));
        if (wbuf == nullptr) {
            ggml_free(wctx);
            continue;
        }
        a->data   = ggml_backend_buffer_get_base(wbuf);
        a->buffer = wbuf;
        ggml_backend_tensor_set(a, payload.data(), 0, nbytes);
        const bool repacked = buft_ctx.is_repacked != nullptr &&
                              buft_ctx.is_repacked(buft_ctx.device, a->data);

        const int64_t max_m = 2048;
        std::vector<float> act((size_t) (k * max_m));
        {
            uint32_t state = 0x2468ACEu + (uint32_t) k;
            for (float & v : act) {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                const float raw = (float) ((int32_t) (state >> 8) - (1 << 23)) / (float) (1 << 23);
                v = ggml_fp16_to_fp32(ggml_fp32_to_fp16(raw * 3.0f));
            }
        }

        std::vector<float> ref((size_t) (n * max_m), 0.0f);
        std::vector<float> wrow((size_t) k);
        for (int64_t r = 0; r < n; ++r) {
            qpn_dequant_row(type, payload.data() + r * row_bytes, k, wrow.data());
            for (int64_t mi = 0; mi < max_m; ++mi) {
                float acc = 0.0f;
                const float * ar = act.data() + mi * k;
                for (int64_t kk = 0; kk < k; ++kk) {
                    acc += wrow[kk] * ar[kk];
                }
                ref[(size_t) (r + mi * n)] = acc;
            }
        }

        const std::vector<float> scale_one(1, 1.0f);
        for (const char * mode : modes) {
            qpn_set_prefill_mode(mode);
            for (const int64_t m : bs) {
                std::vector<float> act_m(act.begin(), act.begin() + (size_t) (k * m));
                std::vector<float> out;
                double us = 0.0;
                if (!qpn_run_mul_mat(backend, a, act_m, m, false, scale_one, out, us)) {
                    std::printf("  %s K=%lld N=%lld M=%lld mode=%s: MUL_MAT failed\n",
                                ggml_type_name(type), (long long) k, (long long) n, (long long) m, mode);
                    g_failed++;
                    continue;
                }
                std::vector<float> ref_m(ref.begin(), ref.begin() + (size_t) (n * m));
                qpn_mm_tol tol = QPN_MM_TOL_INFO;
                if (repacked) {
                    const char * route = qpn_route_name(m);
                    tol = std::strcmp(route, "cublas") == 0 ? QPN_MM_TOL_QPN_CUBLAS
                                                            : QPN_MM_TOL_QPN_GEMM;
                }
                qpn_check_accuracy(type, shape, m, 1.0f, out, ref_m, tol);
                std::printf("  [wide] mode=%-6s route=%-6s %s K=%lld N=%lld M=%lld us=%.1f\n", mode,
                            qpn_route_name(m), ggml_type_name(type), (long long) k, (long long) n,
                            (long long) m, us);
            }

            // Per-output-channel weight scale through the same path: the fused epilogue gathers it
            // per output column, the cuBLAS path applies it in its own epilogue after the separate
            // scale pass. Checked at an odd M so it exercises the padded token tile as well.
            {
                const int64_t m = 65;
                std::vector<float> act_m(act.begin(), act.begin() + (size_t) (k * m));
                std::vector<float> scale_row((size_t) n);
                uint32_t st = 0x5EEDu + (uint32_t) n + (uint32_t) k;
                for (float & v : scale_row) {
                    st ^= st << 13;
                    st ^= st >> 17;
                    st ^= st << 5;
                    v = 0.5f + (float) (st & 0xFFFFu) / 65535.0f;
                }
                std::vector<float> out;
                double us = 0.0;
                if (qpn_run_mul_mat(backend, a, act_m, m, true, scale_row, out, us)) {
                    std::vector<float> ref_row((size_t) (n * m));
                    for (int64_t rr = 0; rr < n; ++rr) {
                        for (int64_t mi = 0; mi < m; ++mi) {
                            ref_row[(size_t) (rr + mi * n)] =
                                ref[(size_t) (rr + mi * n)] * scale_row[(size_t) rr];
                        }
                    }
                    double max_abs = 0.0;
                    double max_ref = 0.0;
                    for (size_t i = 0; i < ref_row.size(); ++i) {
                        max_abs = std::max(max_abs, (double) std::fabs((double) out[i] - ref_row[i]));
                        max_ref = std::max(max_ref, (double) std::fabs(ref_row[i]));
                    }
                    const double rel = max_ref > 0.0 ? max_abs / max_ref : max_abs;
                    char label[256];
                    std::snprintf(label, sizeof(label),
                                  "%s MUL_MAT K=%lld N=%lld M=%lld mode=%s per-output-channel scale "
                                  "(max rel=%.2e)",
                                  ggml_type_name(type), (long long) k, (long long) n, (long long) m,
                                  mode, rel);
                    expect(rel <= 5e-3, label);
                } else {
                    g_failed++;
                    std::printf("  %s K=%lld N=%lld mode=%s: per-output-channel scale MUL_MAT failed\n",
                                ggml_type_name(type), (long long) k, (long long) n, mode);
                }
            }
        }
        qpn_set_prefill_mode("auto");

        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
    }
}

// K-block coverage gate: shapes whose K spans enough 128-k blocks that each split-K warp takes
// several of them (the FP8 kernel batches 8 blocks per load group). A shape with fewer blocks than
// that only ever exercises the single-block tail loop, which is why this is checked separately --
// K = 16384 gives 128 blocks, i.e. 8..16 per warp for SPLITK = 16 and 8.
void qpn_test_block_split(ggml_backend_t backend, dev_buffer_ctx_t buft_ctx, ggml_type type) {
    static const qpn_mm_shape shapes[] = { { 2048, 64 }, { 16384, 64 }, { 16384, 96 } };
    static const int64_t ms[] = { 1, 8, 13 };

    for (const qpn_mm_shape & shape : shapes) {
        const int64_t k = shape.k;
        const int64_t n = shape.n;
        const int64_t row_bytes = qpn_row_bytes(type, k);
        const size_t nbytes = (size_t) (n * row_bytes);

        std::vector<uint8_t> payload(nbytes);
        qpn_fill_weight_payload(type, payload, 0x5A5Au + (uint32_t) type * 97u + (uint32_t) k);

        ggml_init_params params = { 1024 * 1024, nullptr, true };
        ggml_context * wctx = ggml_init(params);
        ggml_tensor * a = ggml_new_tensor_2d(wctx, type, k, n);
        ggml_backend_buffer_t wbuf =
            ggml_backend_buft_alloc_buffer(buft_ctx.buft, ggml_backend_buft_get_alloc_size(buft_ctx.buft, a));
        if (wbuf == nullptr) {
            ggml_free(wctx);
            continue;
        }
        a->data   = ggml_backend_buffer_get_base(wbuf);
        a->buffer = wbuf;
        ggml_backend_tensor_set(a, payload.data(), 0, nbytes);
        const bool repacked = buft_ctx.is_repacked != nullptr &&
                              buft_ctx.is_repacked(buft_ctx.device, a->data);

        const int64_t max_m = 13;
        std::vector<float> act((size_t) (k * max_m));
        {
            uint32_t state = 0x13579BDu + (uint32_t) k;
            for (float & v : act) {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                const float raw = (float) ((int32_t) (state >> 8) - (1 << 23)) / (float) (1 << 23);
                v = ggml_fp16_to_fp32(ggml_fp32_to_fp16(raw * 3.0f));
            }
        }

        std::vector<float> ref((size_t) (n * max_m), 0.0f);
        std::vector<float> wrow((size_t) k);
        for (int64_t r = 0; r < n; ++r) {
            qpn_dequant_row(type, payload.data() + r * row_bytes, k, wrow.data());
            for (int64_t mi = 0; mi < max_m; ++mi) {
                float acc = 0.0f;
                const float * ar = act.data() + mi * k;
                for (int64_t kk = 0; kk < k; ++kk) {
                    acc += wrow[kk] * ar[kk];
                }
                ref[(size_t) (r + mi * n)] = acc;
            }
        }

        const std::vector<float> scale_one(1, 1.0f);
        for (const int64_t m : ms) {
            std::vector<float> act_m(act.begin(), act.begin() + (size_t) (k * m));
            std::vector<float> out;
            double us = 0.0;
            if (!qpn_run_mul_mat(backend, a, act_m, m, false, scale_one, out, us)) {
                std::printf("  %s K=%lld N=%lld M=%lld: MUL_MAT failed\n", ggml_type_name(type),
                            (long long) k, (long long) n, (long long) m);
                g_failed++;
                continue;
            }
            std::vector<float> ref_m(ref.begin(), ref.begin() + (size_t) (n * m));
            qpn_mm_tol tol = QPN_MM_TOL_INFO;
            if (repacked) {
                const char * route = qpn_route_name(m);
                tol = std::strcmp(route, "cublas") == 0 ? QPN_MM_TOL_QPN_CUBLAS
                                                        : QPN_MM_TOL_QPN_GEMM;
            }
            qpn_check_accuracy(type, shape, m, 1.0f, out, ref_m, tol);
        }

        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
    }
}

// ---------------------------------------------------------------------------------------
// Part 5: head-to-head prefill benchmark (A/B across modes, driven by the env var)
// ---------------------------------------------------------------------------------------
//
// Prints one machine readable line per row:
//   [bench] mode=<auto|fused|cublas|qpn|off> type=... K=... N=... M=... us=... tflops=... gbps=...
// `gbps` is the effective packed-weight bandwidth (payload bytes / time), which is what the skinny
// and fused kernels are bound by, and `tflops` is the GEMM rate. The QPN=0 baseline runs in its own
// process because GGML_CUDA_VOLTA_QPN is latched at load time; the mode is re-read per MUL_MAT.
void qpn_bench_prefill(ggml_backend_t backend, dev_buffer_ctx_t buft_ctx) {
    static const qpn_mm_shape shapes[] = {
        { 5120,  5120  },
        { 5120,  17408 },
        { 17408, 5120  },
        { 5120,  15360 },
    };
    static const int64_t bs[] = { 16, 24, 32, 48, 64, 128, 256, 512, 2048 };
    static const ggml_type types[] = { GGML_TYPE_NVFP4, GGML_TYPE_F8_E4M3 };

    const bool qpn_on = std::getenv("GGML_CUDA_VOLTA_QPN") == nullptr ||
                        std::strcmp(std::getenv("GGML_CUDA_VOLTA_QPN"), "0") != 0;
    const char * mode = qpn_on ? qpn_current_prefill_mode() : "off(gemv/mmq)";

    for (const ggml_type type : types) {
        for (const qpn_mm_shape & shape : shapes) {
            const int64_t k = shape.k;
            const int64_t n = shape.n;
            const int64_t row_bytes = qpn_row_bytes(type, k);
            const size_t nbytes = (size_t) (n * row_bytes);

            std::vector<uint8_t> payload(nbytes);
            qpn_fill_weight_payload(type, payload, 0xB0B0u + (uint32_t) type * 131u + (uint32_t) k);

            ggml_init_params params = { 1024 * 1024, nullptr, true };
            ggml_context * wctx = ggml_init(params);
            ggml_tensor * a = ggml_new_tensor_2d(wctx, type, k, n);
            ggml_backend_buffer_t wbuf =
                ggml_backend_buft_alloc_buffer(buft_ctx.buft, ggml_backend_buft_get_alloc_size(buft_ctx.buft, a));
            if (wbuf == nullptr) {
                std::printf("  [bench] %s K=%lld N=%lld: weight allocation failed, skipping\n",
                            ggml_type_name(type), (long long) k, (long long) n);
                ggml_free(wctx);
                continue;
            }
            a->data   = ggml_backend_buffer_get_base(wbuf);
            a->buffer = wbuf;
            ggml_backend_tensor_set(a, payload.data(), 0, nbytes);

            const std::vector<float> scale_one(1, 1.0f);
            for (const int64_t m : bs) {
                std::vector<float> act((size_t) (k * m));
                uint32_t state = 0x9E3779B9u + (uint32_t) k + (uint32_t) m;
                for (float & v : act) {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    v = (float) ((int32_t) (state >> 8) - (1 << 23)) / (float) (1 << 23);
                }

                std::vector<float> out;
                double us = 0.0;
                if (!qpn_run_mul_mat(backend, a, act, m, false, scale_one, out, us) || us <= 0.0) {
                    std::printf("  [bench] mode=%s %s K=%lld N=%lld M=%lld FAILED\n", mode,
                                ggml_type_name(type), (long long) k, (long long) n, (long long) m);
                    continue;
                }
                const double tflops = 2.0 * (double) n * (double) k * (double) m / (us * 1.0e6);
                const double gbps   = (double) nbytes / (us * 1000.0);
                std::printf("  [bench] mode=%-11s %s K=%-6lld N=%-6lld M=%-5lld us=%-9.1f "
                            "tflops=%-7.2f gbps=%.1f\n",
                            mode, ggml_type_name(type), (long long) k, (long long) n, (long long) m,
                            us, tflops, gbps);
                std::fflush(stdout);
            }

            ggml_backend_buffer_free(wbuf);
            ggml_free(wctx);
        }
    }
}

} // namespace

int main(int argc, char ** argv) {
    int  verbose   = 1;
    bool quick     = false;
    bool bench     = false;
    bool only_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "-q") == 0 || std::strcmp(argv[i], "--quiet") == 0) {
            verbose = 0;
        } else if (std::strcmp(argv[i], "--quick") == 0) {
            // Only the first shape and M=1: a fast loop while tuning the kernels.
            quick = true;
        } else if (std::strcmp(argv[i], "--bench-prefill") == 0) {
            bench = true;
        } else if (std::strcmp(argv[i], "--bench-only") == 0) {
            bench = true;
            only_bench = true;
        } else if (std::strcmp(argv[i], "--debug") == 0) {
            g_mm_debug = 1;
        }
    }

    // The feature is on by default; make the test hermetic against an inherited "0".
    if (std::getenv("GGML_CUDA_VOLTA_QPN") == nullptr) {
        qpn_setenv("GGML_CUDA_VOLTA_QPN", "1");
    }
    qpn_setenv("GGML_CUDA_VOLTA_QPN_LOG", "1");

    ggml_backend_load_all();

    ggml_backend_dev_t cuda_dev = nullptr;
    ggml_backend_reg_t cuda_reg = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        if (reg != nullptr && std::strcmp(ggml_backend_reg_name(reg), "CUDA") == 0) {
            cuda_dev = dev;
            cuda_reg = reg;
            break;
        }
    }

    if (cuda_dev == nullptr || cuda_reg == nullptr) {
        std::printf("test-volta-qpn: no CUDA backend available, skipping\n");
        return 0;
    }

    struct ggml_backend_dev_props props;
    ggml_backend_dev_get_props(cuda_dev, &props);
    const int device_index = parse_device_index(props.device_id);
    const int dev = device_index < 0 ? 0 : device_index;

    auto selftest    = (qpn_selftest_fn)    ggml_backend_reg_get_proc_address(cuda_reg, "ggml_cuda_volta_qpn_run_roundtrip_test");
    auto is_repacked = (qpn_is_repacked_fn) ggml_backend_reg_get_proc_address(cuda_reg, "ggml_cuda_volta_qpn_is_repacked");
    g_route          = (qpn_route_fn)       ggml_backend_reg_get_proc_address(cuda_reg, "ggml_cuda_volta_qpn_prefill_route");

    if (selftest == nullptr || is_repacked == nullptr) {
        std::printf("test-volta-qpn: CUDA backend does not expose the Volta QPN helpers, skipping\n");
        return 0;
    }

    std::printf("test-volta-qpn: CUDA device %s\n", props.device_id != nullptr ? props.device_id : "<unknown>");

    // ---- kernel level: repack -> unpack round trip and QPN dequant vs CPU oracle --------
    if (only_bench) {
        std::printf("test-volta-qpn: --bench-only, skipping the correctness gates\n");
    } else {
        const int kernel_failures = selftest(dev, verbose);
        if (kernel_failures != 0) {
            std::printf("test-volta-qpn: %d kernel level failures\n", kernel_failures);
            g_failed += kernel_failures;
        } else {
            std::printf("  %-72s ok\n", "kernel round trip + QPN dequant vs CPU oracle");
        }

        // ---- backend buffer level: the real CUDA0 hooks --------------------------------
        test_backend_buffer(cuda_dev, dev, is_repacked);
    }

    // ---- MUL_MAT level: the sm_70 m8n8k4 QPN GEMM on the Qwen3.8-27B shapes -------------
    ggml_backend_t backend = ggml_backend_dev_init(cuda_dev, nullptr);
    if (backend == nullptr) {
        std::printf("test-volta-qpn: CUDA backend init failed, skipping the MUL_MAT tests\n");
        std::printf("test-volta-qpn: %s (%d failures)\n", g_failed == 0 ? "PASS" : "FAIL", g_failed);
        return g_failed == 0 ? 0 : 1;
    }

    dev_buffer_ctx_t mm_ctx;
    mm_ctx.buft        = ggml_backend_dev_buffer_type(cuda_dev);
    mm_ctx.device      = dev;
    mm_ctx.is_repacked = is_repacked;

    {
        // Qwen3.8-27B projection shapes: attn q/o (5120x5120), ffn gate+up split (5120x17408),
        // ffn down (17408x5120), ffn gate+up fused (5120x15360).
        static const qpn_mm_shape mm_shapes[] = {
            { 5120,  5120  },
            { 5120,  17408 },
            { 17408, 5120  },
            { 5120,  15360 },
        };
        static const std::vector<int64_t> batches = { 1, 2, 3, 4, 8, 9, 13, 16, 32 };
        static const ggml_type mm_types[] = { GGML_TYPE_NVFP4, GGML_TYPE_F8_E4M3 };

        const bool qpn_enabled = std::getenv("GGML_CUDA_VOLTA_QPN") == nullptr ||
                                 std::strcmp(std::getenv("GGML_CUDA_VOLTA_QPN"), "0") != 0;
        std::printf("test-volta-qpn: MUL_MAT parity + bandwidth (GGML_CUDA_VOLTA_QPN=%s, mode=%s)\n",
                    qpn_enabled ? "1" : "0", qpn_current_prefill_mode());

        if (!only_bench) {
            for (const ggml_type type : mm_types) {
                for (size_t si = 0; si < sizeof(mm_shapes) / sizeof(mm_shapes[0]); ++si) {
                    if (quick && si != 0) {
                        continue;
                    }
                    const std::vector<int64_t> mi = quick ? std::vector<int64_t>{ 1 } : batches;
                    qpn_test_mul_mat(backend, mm_ctx, type, mm_shapes[si], mi);
                }
            }
        }

        // Phase 4: the wide-prefill M range (odd batch sizes included) on cheap shapes, in every
        // prefill mode, then the head-to-head benchmark if it was asked for.
        if (!quick && !only_bench) {
            for (const ggml_type type : mm_types) {
                qpn_test_block_split(backend, mm_ctx, type);
                qpn_test_wide_prefill(backend, mm_ctx, type);
            }
        }
        if (bench) {
            qpn_bench_prefill(backend, mm_ctx);
        }

        // ---- Phase 5: the route census must report a fully QPN-routed run ---------------
        auto get_census   = (qpn_get_census_fn)   ggml_backend_reg_get_proc_address(cuda_reg, "ggml_cuda_volta_qpn_get_census");
        auto print_census = (qpn_census_noarg_fn) ggml_backend_reg_get_proc_address(cuda_reg, "ggml_cuda_volta_qpn_print_census");
        auto reset_census = (qpn_census_noarg_fn) ggml_backend_reg_get_proc_address(cuda_reg, "ggml_cuda_volta_qpn_reset_census");

        expect(get_census != nullptr && print_census != nullptr && reset_census != nullptr,
               "route census entry points are exported");

        if (get_census != nullptr && print_census != nullptr && reset_census != nullptr) {
            // Re-run one cheap MUL_MAT so the counters describe a known slice of work.
            reset_census();
            const qpn_mm_shape census_shape = { 512, 512 };
            qpn_test_mul_mat(backend, mm_ctx, GGML_TYPE_NVFP4, census_shape, std::vector<int64_t>{ 1, 8, 64 });

            const qpn_census_t c = get_census();
            std::printf("  route census: repacked nvfp4=%llu fp8=%llu | skinny %llu/%llu fused %llu/%llu "
                        "cublas_qpn %llu/%llu | fallback %llu/%llu\n",
                        (unsigned long long) c.repacked_nvfp4, (unsigned long long) c.repacked_fp8,
                        (unsigned long long) c.calls_qpn2_skinny, (unsigned long long) c.calls_qpn8_skinny,
                        (unsigned long long) c.calls_fused_nvfp4, (unsigned long long) c.calls_fused_fp8,
                        (unsigned long long) c.calls_cublas_qpn_nvfp4, (unsigned long long) c.calls_cublas_qpn_fp8,
                        (unsigned long long) c.calls_fallback_nvfp4, (unsigned long long) c.calls_fallback_fp8);

            const uint64_t routed = c.calls_qpn2_skinny + c.calls_qpn8_skinny + c.calls_fused_nvfp4 +
                                    c.calls_fused_fp8 + c.calls_cublas_qpn_nvfp4 + c.calls_cublas_qpn_fp8;
            const uint64_t fallbacks = c.calls_fallback_nvfp4 + c.calls_fallback_fp8;

            if (qpn_enabled) {
                expect(c.repacked_nvfp4 > 0, "census counts the NVFP4 load-time repacks");
                expect(routed > 0,           "census counts the QPN MUL_MAT routes");
                expect(fallbacks == 0,       "census records no non-QPN fallback for NVFP4");
            } else {
                expect(fallbacks > 0,        "census records the QPN=0 fallbacks");
            }
            print_census();
        }
    }

    ggml_backend_free(backend);

    std::printf("test-volta-qpn: %s (%d failures)\n", g_failed == 0 ? "PASS" : "FAIL", g_failed);
    return g_failed == 0 ? 0 : 1;
}
