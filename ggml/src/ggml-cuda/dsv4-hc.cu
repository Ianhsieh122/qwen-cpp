#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "convert.cuh"
#include "dsv4-hc.cuh"
#include "fusion.cuh"


static constexpr int DSV4_HC = 4;


static __device__ void dsv4_hc_comb_norm_cols(float * comb, float eps) {
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __device__ void dsv4_hc_comb_norm_rows(float * comb, float eps) {
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __global__ void dsv4_hc_comb_f32(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter) {
    constexpr int comb_offset = 2*DSV4_HC;

    ggml_cuda_pdl_lc();
    const int64_t it = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (it >= n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float scale_comb = scale[2*ss0];
    float comb[DSV4_HC*DSV4_HC];

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float max = -INFINITY;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = mixes[(comb_offset + idx)*sm0 + it*sm1] * scale_comb + base[(comb_offset + idx)*sb0];
            comb[idx] = v;
            max = fmaxf(max, v);
        }

        float sum = 0.0f;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = expf(comb[idx] - max);
            comb[idx] = v;
            sum += v;
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            comb[idx] = comb[idx] * inv_sum + eps;
        }
    }

    dsv4_hc_comb_norm_cols(comb, eps);
    for (int32_t i = 1; i < n_iter; ++i) {
        dsv4_hc_comb_norm_rows(comb, eps);
        dsv4_hc_comb_norm_cols(comb, eps);
    }

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
        }
    }
}

// the gated weights are a sigmoid gate; __expf keeps the same limits (0 for x -> -inf, 1 for x -> +inf)
static __device__ __forceinline__ float dsv4_hc_sigmoid(const float x) {
    return 1.0f / (1.0f + __expf(-x));
}

// affine: weights = w_scale_out*sigmoid(weights*w_scale_in + w_base) + w_bias_out, the fused MUL -> ADD -> SIGMOID -> SCALE chain
// vec4: four consecutive ne[0] positions per thread (F32 only), requires sx0 == sw0 == sd0 == 1 and 16-byte aligned pointers/strides
template <bool gated, bool affine, bool vec4, typename T, bool do_convert = false>
static __global__ void dsv4_hc_pre(
        const T * x,
        const T * weights,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd0,
        int64_t sd1,
        float   scale,
        const float * w_scale_in,
        const float * w_base,
        float w_scale_out,
        float w_bias_out,
        block_q8_1 * __restrict__ q8_dst = nullptr) {
    ggml_cuda_pdl_lc();
    const int64_t ncols = vec4 ? n_embd/4 : n_embd;
    const int64_t ir    = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr    = ncols * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t ic = ir % ncols;
    const int64_t it = ir / ncols;
    const int64_t i0 = vec4 ? ic*4 : ic;

    if constexpr (vec4 && std::is_same_v<T, float>) {
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int64_t ih = 0; ih < hc; ++ih) {
            const float4 xv = *((const float4 *) (x + i0*sx0 + ih*sx1 + it*sx2));
            float4 wv;
            if constexpr (gated) {
                const float4 w = *((const float4 *) (weights + i0*sw0 + ih*sw1 + it*sw2));
                wv = make_float4(dsv4_hc_sigmoid(w.x), dsv4_hc_sigmoid(w.y),
                                 dsv4_hc_sigmoid(w.z), dsv4_hc_sigmoid(w.w));
            } else if constexpr (affine) {
                const float v  = weights[ih*sw0 + it*sw1] * w_scale_in[0] + w_base[ih];
                const float wr = w_scale_out * dsv4_hc_sigmoid(v) + w_bias_out;
                wv = make_float4(wr, wr, wr, wr);
            } else {
                const float wr = weights[ih*sw0 + it*sw1];
                wv = make_float4(wr, wr, wr, wr);
            }
            sum.x += xv.x * wv.x;
            sum.y += xv.y * wv.y;
            sum.z += xv.z * wv.z;
            sum.w += xv.w * wv.w;
        }

        *((float4 *) (dst + i0*sd0 + it*sd1)) =
            make_float4(scale*sum.x, scale*sum.y, scale*sum.z, scale*sum.w);
    } else {
        float sum = 0.0f;
        for (int64_t ih = 0; ih < hc; ++ih) {
            const float xv = ggml_cuda_cast<float>(x[i0*sx0 + ih*sx1 + it*sx2]);
            float wv;
            if constexpr (gated) {
                wv = dsv4_hc_sigmoid(ggml_cuda_cast<float>(weights[i0*sw0 + ih*sw1 + it*sw2]));
            } else if constexpr (affine) {
                const float v = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]) * w_scale_in[0] + w_base[ih];
                wv = w_scale_out * dsv4_hc_sigmoid(v) + w_bias_out;
            } else {
                wv = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]);
            }
            sum += xv * wv;
        }

        const float out = scale * sum;
        dst[i0*sd0 + it*sd1] = ggml_cuda_cast<T>(out);

        if constexpr (do_convert && std::is_same_v<T, float>) {
            // Caller guarantees n_embd % 256 == 0 and n_embd % MATRIX_ROW_PADDING == 0, so each warp
            // holds one contiguous 32-element q8_1 block of a single token row `it`.
            const float amax = warp_reduce_max<WARP_SIZE>(fabsf(out));
            const float d    = amax / 127.0f;
            const int8_t q   = amax == 0.0f ? 0 : (int8_t) roundf(out / d);
            const int qsum   = warp_reduce_sum<WARP_SIZE>((int) q);

            block_q8_1 * b = q8_dst + it * (n_embd / QK8_1) + (i0 / QK8_1);
            const int lane = (int) (i0 % QK8_1);
            b->qs[lane] = q;
            if (lane == 0) {
                b->ds = make_half2(d, d * qsum);
            }
        }
    }
}

// gated: post = gate_scale_out*sigmoid(gate_scale_in*post), the fused SCALE -> SIGMOID -> SCALE chain of qwen4exp
// vec4: four consecutive ne[0] positions per thread (F32 only), requires sx0 == sr0 == sd0 == 1 and 16-byte aligned pointers/strides
template <bool has_comb, bool gated, bool vec4, typename T>
static __global__ void dsv4_hc_post(
        const T * x,
        const T * residual,
        const T * post,
        const T * comb,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t ncols = vec4 ? n_embd/4 : n_embd;
    const int64_t ir    = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr    = ncols * hc * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t ic   = ir % ncols;
    const int64_t idst = (ir / ncols) % hc;
    const int64_t it   = ir / (ncols * hc);
    const int64_t i0   = vec4 ? ic*4 : ic;

    // one gate value per (idst, token), shared by the four columns of a vec4 access
    float p = ggml_cuda_cast<float>(post[idst*sp0 + it*sp1]);
    if constexpr (gated) {
        p = gate_scale_out * dsv4_hc_sigmoid(gate_scale_in * p);
    }

    if constexpr (vec4 && std::is_same_v<T, float>) {
        const float4 xv = *((const float4 *) (x + i0*sx0 + it*sx1));
        float4 sum = make_float4(xv.x*p, xv.y*p, xv.z*p, xv.w*p);
        if constexpr (has_comb) {
            for (int64_t isrc = 0; isrc < hc; ++isrc) {
                const float4 rv = *((const float4 *) (residual + i0*sr0 + isrc*sr1 + it*sr2));
                const float  cv = comb[idst*sc0 + isrc*sc1 + it*sc2];
                sum.x += rv.x*cv;
                sum.y += rv.y*cv;
                sum.z += rv.z*cv;
                sum.w += rv.w*cv;
            }
        } else {
            const float4 rv = *((const float4 *) (residual + i0*sr0 + idst*sr1 + it*sr2));
            sum.x += rv.x;
            sum.y += rv.y;
            sum.z += rv.z;
            sum.w += rv.w;
        }
        *((float4 *) (dst + i0*sd0 + idst*sd1 + it*sd2)) = sum;
    } else {
        float sum = ggml_cuda_cast<float>(x[i0*sx0 + it*sx1]) * p;
        if constexpr (has_comb) {
            for (int64_t isrc = 0; isrc < hc; ++isrc) {
                sum += ggml_cuda_cast<float>(residual[i0*sr0 + isrc*sr1 + it*sr2]) * ggml_cuda_cast<float>(comb[idst*sc0 + isrc*sc1 + it*sc2]);
            }
        } else {
            sum += ggml_cuda_cast<float>(residual[i0*sr0 + idst*sr1 + it*sr2]);
        }

        dst[i0*sd0 + idst*sd1 + it*sd2] = ggml_cuda_cast<T>(sum);
    }
}

// fused dst = scale_out*sigmoid(x*scale_in + base) + bias_out
static __global__ void dsv4_hc_weights_f32(
        const float * x,
        const float * scale_in,
        const float * base,
        float * dst,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx1,
        int64_t sd1,
        float scale_out,
        float bias_out) {
    ggml_cuda_pdl_lc();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= hc * n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t ih = i % hc;
    const int64_t it = i / hc;

    const float v = x[ih + it*sx1] * scale_in[0] + base[ih];
    dst[ih + it*sd1] = scale_out * dsv4_hc_sigmoid(v) + bias_out;
}

void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst) {
    const int64_t hc       = x->ne[0];
    const int64_t n_tokens = x->ne[1];

    const int block_size = 256;
    const int64_t nr = hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_weights_f32, launch_params,
            (const float *) x->data, (const float *) scale_in->data, (const float *) base->data, (float *) dst->data,
            hc, n_tokens,
            (int64_t) (x->nb[1] / sizeof(float)), (int64_t) (dst->nb[1] / sizeof(float)),
            ggml_get_op_params_f32(dst, 0), ggml_get_op_params_f32(dst, 1));
}

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc_mix_dim = (2 + DSV4_HC)*DSV4_HC;

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == DSV4_HC);
    GGML_ASSERT(dst->ne[1] == DSV4_HC);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_tokens + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_comb_f32, launch_params,
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter);
}

// a vec4 access needs nb[0] == sizeof(float) and 16-byte aligned base pointer and higher strides,
// which holds for the contiguous F32 activations of n_embd % 4 == 0 (e.g. 2048, hc = 4)
static bool dsv4_hc_vec4_ready(const ggml_tensor * t) {
    const size_t align = 4*sizeof(float);
    return t->nb[0] == sizeof(float) &&
        (reinterpret_cast<uintptr_t>(t->data) % align) == 0 &&
        t->nb[1] % align == 0 && t->nb[2] % align == 0 && t->nb[3] % align == 0;
}

template <typename T>
static void dsv4_hc_pre_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale) {
    const ggml_tensor * x = dst->src[0];

    // when fused, read the raw weights from before the MUL -> ADD -> SIGMOID -> SCALE chain
    const bool          affine  = weights_scale != nullptr;
    const ggml_tensor * add     = affine ? weights_scale->src[0]->src[0] : nullptr;
    const ggml_tensor * mul     = affine ? add->src[0] : nullptr;
    const ggml_tensor * weights = affine ? mul->src[0] : dst->src[1];

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(weights->type == dst->type);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    // At small decode n_tokens the vec4 path reduces the CTA count 4x and starves Volta SMs,
    // so only enable it once there is enough token parallelism to keep the SMs busy.
    const bool vec = std::is_same_v<T, float> && n_tokens >= 16 && n_embd > 0 && n_embd % 4 == 0 &&
        dsv4_hc_vec4_ready(x) && dsv4_hc_vec4_ready(dst) &&
        (!gated || dsv4_hc_vec4_ready(weights));

    const int block_size = 256;
    const int64_t ncols = vec ? n_embd/4 : n_embd;
    const int64_t nr    = ncols * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    GGML_ASSERT(!(gated && affine));

    // [TAG_CONVERT_SCRATCH] also emit q8_1 rows inline for decode MMVQ/MUL_MAT_ID consumers
    ggml_tensor * scratch = std::is_same_v<T, float> ? ggml_cuda_convert_scratch_any(dst) : nullptr;
    const bool do_convert = std::is_same_v<T, float> && scratch != nullptr && ctx.curr_stream_no == 0 &&
        !vec && n_tokens > 0 && n_embd > 0 && (n_embd % 256) == 0 && (n_embd % MATRIX_ROW_PADDING) == 0 &&
        ggml_is_contiguous(dst) &&
        (size_t) (n_tokens * (n_embd / QK8_1)) * sizeof(block_q8_1) <= ggml_nbytes(scratch);

    auto kernel = do_convert
        ? (gated ? dsv4_hc_pre<true, false, false, T, true> : (affine ? dsv4_hc_pre<false, true, false, T, true> : dsv4_hc_pre<false, false, false, T, true>))
        : (vec
            ? (gated ? dsv4_hc_pre<true, false, true, T, false> : (affine ? dsv4_hc_pre<false, true, true, T, false> : dsv4_hc_pre<false, false, true, T, false>))
            : (gated ? dsv4_hc_pre<true, false, false, T, false> : (affine ? dsv4_hc_pre<false, true, false, T, false> : dsv4_hc_pre<false, false, false, T, false>)));
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) x->data, (const T *) weights->data, (T *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(T), nbx1 / sizeof(T), nbx2 / sizeof(T),
            nbw0 / sizeof(T), nbw1 / sizeof(T), nbw2 / sizeof(T),
            nbd0 / sizeof(T), nbd1 / sizeof(T),
            scale,
            affine ? (const float *) mul->src[1]->data : nullptr, affine ? (const float *) add->src[1]->data : nullptr,
            affine ? ggml_get_op_params_f32(weights_scale, 0) : 1.0f, affine ? ggml_get_op_params_f32(weights_scale, 1) : 0.0f,
            do_convert ? (block_q8_1 *) scratch->data : nullptr);

    if (do_convert) {
        ctx.convert_scratch_set(scratch, n_tokens, GGML_TYPE_Q8_1);
        ggml_set_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_NE0, (int32_t) n_embd);
    }
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale) {
    // the fused weights chain is F32 only
    GGML_ASSERT(weights_scale == nullptr || dst->type == GGML_TYPE_F32);
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_pre_cuda<float>(ctx, dst, weights_scale);
            break;
        case GGML_TYPE_BF16:
            dsv4_hc_pre_cuda<nv_bfloat16>(ctx, dst, nullptr);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
    }
}

template <typename T>
static void dsv4_hc_post_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * comb     = dst->src[3];

    // when fused, read the raw post weights from before the [SCALE ->] SIGMOID -> SCALE chain
    const bool          gated = gate_scale_out != nullptr;
    const ggml_tensor * post  = gated
        ? (gate_scale_in != nullptr ? gate_scale_in->src[0] : gate_scale_out->src[0]->src[0])
        : dst->src[2];

    const float gate_in  = (gated && gate_scale_in != nullptr) ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(residual->type == dst->type);
    GGML_ASSERT(post->type == dst->type);
    GGML_ASSERT(comb == nullptr || comb->type == dst->type);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const size_t nbc0 = comb ? comb->nb[0] : 0;
    const size_t nbc1 = comb ? comb->nb[1] : 0;
    const size_t nbc2 = comb ? comb->nb[2] : 0;

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    // Same as dsv4_hc_pre: skip vec4 at small decode n_tokens where the 4x lower CTA count
    // starves the Volta SMs.
    const bool vec = std::is_same_v<T, float> && n_tokens >= 16 && n_embd > 0 && n_embd % 4 == 0 &&
        dsv4_hc_vec4_ready(x) && dsv4_hc_vec4_ready(residual) && dsv4_hc_vec4_ready(dst);

    const int block_size = 256;
    const int64_t ncols = vec ? n_embd/4 : n_embd;
    const int64_t nr    = ncols * hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = vec
        ? (comb ? (gated ? dsv4_hc_post<true,  true,  true,  T> : dsv4_hc_post<true,  false, true,  T>)
                : (gated ? dsv4_hc_post<false, true,  true,  T> : dsv4_hc_post<false, false, true,  T>))
        : (comb ? (gated ? dsv4_hc_post<true,  true,  false, T> : dsv4_hc_post<true,  false, false, T>)
                : (gated ? dsv4_hc_post<false, true,  false, T> : dsv4_hc_post<false, false, false, T>));
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) x->data, (const T *) residual->data,
            (const T *) post->data, comb ? (const T *) comb->data : nullptr, (T *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(T), nbx1 / sizeof(T),
            nbr0 / sizeof(T), nbr1 / sizeof(T), nbr2 / sizeof(T),
            nbp0 / sizeof(T), nbp1 / sizeof(T),
            nbc0 / sizeof(T), nbc1 / sizeof(T), nbc2 / sizeof(T),
            nbd0 / sizeof(T), nbd1 / sizeof(T), nbd2 / sizeof(T),
            gate_in, gate_out);
}

void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_post_cuda<float>(ctx, dst, gate_scale_in, gate_scale_out);
            break;
        case GGML_TYPE_BF16:
            dsv4_hc_post_cuda<nv_bfloat16>(ctx, dst, gate_scale_in, gate_scale_out);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
    }
}

// Fused [SCALE ->] SIGMOID -> SCALE -> DSV4_HC_POST (comb == nullptr) -> RMS_NORM -> MUL(w_norm).
// Eliminates the standalone hc_post launch and avoids re-reading the updated residual from HBM.
template <bool gated, int block_size, int vpt, bool do_vec, bool do_convert = false>
static __global__ void dsv4_hc_post_rms_norm_mul_f32(
        const float * __restrict__ x,
        const float * __restrict__ residual,
        const float * __restrict__ post,
        const float * __restrict__ w_norm,
        float * __restrict__       hc_dst,
        float * __restrict__       norm_dst,
        int64_t                    n_embd,
        int64_t                    hc,
        int64_t                    n_tokens,
        int64_t                    sx1,
        int64_t                    sr1,
        int64_t                    sr2,
        int64_t                    sp0,
        int64_t                    sp1,
        int64_t                    sw1,
        int64_t                    sh1,
        int64_t                    sh2,
        int64_t                    sn1,
        int64_t                    sn2,
        float                      gate_scale_in,
        float                      gate_scale_out,
        float                      eps,
        block_q8_1 * __restrict__  q8_dst = nullptr) {
    ggml_cuda_pdl_lc();
    const int64_t ih  = blockIdx.x;
    const int64_t it  = blockIdx.y;
    const int     tid = threadIdx.x;

    if (ih >= hc || it >= n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    float p = post[ih * sp0 + it * sp1];
    if constexpr (gated) {
        p = gate_scale_out * dsv4_hc_sigmoid(gate_scale_in * p);
    }

    const float * xr  = x        + it * sx1;
    const float * rr  = residual + ih * sr1 + it * sr2;
    const float * wr  = w_norm   + ih * sw1;
    float *       hr  = hc_dst   + ih * sh1 + it * sh2;
    float *       nr  = norm_dst + ih * sn1 + it * sn2;

    __shared__ float s_sum[block_size / WARP_SIZE];

    if constexpr (do_vec) {
        const int      n4 = (int) (n_embd / 4);
        const float4 * x4 = (const float4 *) xr;
        const float4 * r4 = (const float4 *) rr;
        const float4 * w4 = (const float4 *) wr;
        float4 *       h4 = (float4 *) hr;
        float4 *       o4 = (float4 *) nr;

        float4 rn[vpt];
        float  tmp = 0.0f;
#pragma unroll
        for (int k = 0; k < vpt; ++k) {
            const int i = tid + k * block_size;
            if (i < n4) {
                const float4 xv = x4[i];
                const float4 rv = r4[i];
                const float4 v  = make_float4(xv.x * p + rv.x, xv.y * p + rv.y, xv.z * p + rv.z, xv.w * p + rv.w);
                rn[k] = v;
                h4[i] = v;
                tmp  += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }

        tmp = warp_reduce_sum(tmp);
        if constexpr (block_size > WARP_SIZE) {
            if (tid % WARP_SIZE == 0) {
                s_sum[tid / WARP_SIZE] = tmp;
            }
            __syncthreads();
            tmp = (tid < block_size / WARP_SIZE) ? s_sum[tid] : 0.0f;
            if (tid < WARP_SIZE) {
                tmp = warp_reduce_sum(tmp);
                if (tid == 0) {
                    s_sum[0] = tmp;
                }
            }
            __syncthreads();
            tmp = s_sum[0];
        }

        const float scale = rsqrtf(tmp / (float) n_embd + eps);
        [[maybe_unused]] block_q8_1 * q8c = do_convert ? (q8_dst + (it * hc + ih) * (n_embd / QK8_1)) : nullptr;
#pragma unroll
        for (int k = 0; k < vpt; ++k) {
            const int  i     = tid + k * block_size;
            const bool valid = i < n4;
            float4 out = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (valid) {
                const float4 wv = w4[i];
                const float4 v  = rn[k];
                out = make_float4(scale * v.x * wv.x, scale * v.y * wv.y, scale * v.z * wv.z, scale * v.w * wv.w);
                o4[i] = out;
            }
            if constexpr (do_convert) {
                float amax = fmaxf(fmaxf(fabsf(out.x), fabsf(out.y)), fmaxf(fabsf(out.z), fabsf(out.w)));
                amax = warp_reduce_max<8>(amax);
                const float d   = amax / 127.0f;
                const int8_t q0 = amax == 0.0f ? 0 : (int8_t) roundf(out.x / d);
                const int8_t q1 = amax == 0.0f ? 0 : (int8_t) roundf(out.y / d);
                const int8_t q2 = amax == 0.0f ? 0 : (int8_t) roundf(out.z / d);
                const int8_t q3 = amax == 0.0f ? 0 : (int8_t) roundf(out.w / d);
                const int qsum  = warp_reduce_sum<8>((int) q0 + q1 + q2 + q3);
                if (valid) {
                    block_q8_1 * b = q8c + i / 8;
                    char4 qv;
                    qv.x = q0; qv.y = q1; qv.z = q2; qv.w = q3;
                    ((char4 *) b->qs)[i % 8] = qv;
                    if (i % 8 == 0) {
                        b->ds = make_half2(d, d * qsum);
                    }
                }
            }
        }
    } else {
        float tmp = 0.0f;
        for (int col = tid; col < n_embd; col += block_size) {
            const float v = xr[col] * p + rr[col];
            hr[col] = v;
            tmp += v * v;
        }

        tmp = warp_reduce_sum(tmp);
        if constexpr (block_size > WARP_SIZE) {
            if (tid % WARP_SIZE == 0) {
                s_sum[tid / WARP_SIZE] = tmp;
            }
            __syncthreads();
            tmp = (tid < block_size / WARP_SIZE) ? s_sum[tid] : 0.0f;
            if (tid < WARP_SIZE) {
                tmp = warp_reduce_sum(tmp);
                if (tid == 0) {
                    s_sum[0] = tmp;
                }
            }
            __syncthreads();
            tmp = s_sum[0];
        }

        const float scale = rsqrtf(tmp / (float) n_embd + eps);
        for (int col = tid; col < n_embd; col += block_size) {
            nr[col] = scale * hr[col] * wr[col];
        }
    }
}

void ggml_cuda_op_dsv4_hc_post_rms_norm_mul(ggml_backend_cuda_context & ctx,
        ggml_tensor * hc_post, const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out,
        const ggml_tensor * rms_norm, ggml_tensor * mul_tensor) {
    const ggml_tensor * x        = hc_post->src[0];
    const ggml_tensor * residual = hc_post->src[1];
    const ggml_tensor * w_norm   = mul_tensor->src[0] == rms_norm ? mul_tensor->src[1] : mul_tensor->src[0];

    GGML_ASSERT(hc_post->src[3] == nullptr);
    const bool          gated = gate_scale_out != nullptr;
    const ggml_tensor * post  = gated
        ? (gate_scale_in != nullptr ? gate_scale_in->src[0] : gate_scale_out->src[0]->src[0])
        : hc_post->src[2];

    const float gate_in  = (gated && gate_scale_in != nullptr) ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;
    float eps = 0.0f;
    memcpy(&eps, rms_norm->op_params, sizeof(float));

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    const int64_t sx1 = x->nb[1]          / sizeof(float);
    const int64_t sr1 = residual->nb[1]   / sizeof(float);
    const int64_t sr2 = residual->nb[2]   / sizeof(float);
    const int64_t sp0 = post->nb[0]       / sizeof(float);
    const int64_t sp1 = post->nb[1]       / sizeof(float);
    const int64_t sw1 = w_norm->ne[1] > 1 ? (w_norm->nb[1] / sizeof(float)) : 0;
    const int64_t sh1 = hc_post->nb[1]    / sizeof(float);
    const int64_t sh2 = hc_post->nb[2]    / sizeof(float);
    const int64_t sn1 = mul_tensor->nb[1] / sizeof(float);
    const int64_t sn2 = mul_tensor->nb[2] / sizeof(float);

    const bool vec = n_embd > 0 && n_embd % 4 == 0 && n_embd <= 4096 &&
        dsv4_hc_vec4_ready(x) && dsv4_hc_vec4_ready(residual) &&
        dsv4_hc_vec4_ready(w_norm) && dsv4_hc_vec4_ready(hc_post) && dsv4_hc_vec4_ready(mul_tensor);

    const dim3 grid_dims((uint32_t) hc, (uint32_t) n_tokens, 1);
    const dim3 block_dims(256, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    // [TAG_CONVERT_SCRATCH] also emit flattened [n_embd*hc, n_tokens] q8_1 rows inline for w_down_inject
    ggml_tensor * scratch = ggml_cuda_convert_scratch_any(mul_tensor);
    const int64_t flat_ne0 = n_embd * hc;
    const bool do_convert = scratch != nullptr && ctx.curr_stream_no == 0 && vec &&
        n_tokens > 0 && n_embd % QK8_1 == 0 && flat_ne0 % MATRIX_ROW_PADDING == 0 &&
        ggml_is_contiguous(mul_tensor) &&
        (size_t) (n_tokens * (flat_ne0 / QK8_1)) * sizeof(block_q8_1) <= ggml_nbytes(scratch);

    auto launch = [&](auto kernel) {
        ggml_cuda_kernel_launch(kernel, launch_params,
                (const float *) x->data, (const float *) residual->data,
                (const float *) post->data, (const float *) w_norm->data,
                (float *) hc_post->data, (float *) mul_tensor->data,
                n_embd, hc, n_tokens,
                sx1, sr1, sr2, sp0, sp1, sw1, sh1, sh2, sn1, sn2,
                gate_in, gate_out, eps,
                do_convert ? (block_q8_1 *) scratch->data : nullptr);
    };

    if (vec && n_embd <= 2048) {
        if (do_convert) {
            if (gated) {
                launch(dsv4_hc_post_rms_norm_mul_f32<true,  256, 2, true, true>);
            } else {
                launch(dsv4_hc_post_rms_norm_mul_f32<false, 256, 2, true, true>);
            }
            ctx.convert_scratch_set(scratch, n_tokens, GGML_TYPE_Q8_1);
            ggml_set_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_NE0, (int32_t) flat_ne0);
        } else {
            if (gated) {
                launch(dsv4_hc_post_rms_norm_mul_f32<true,  256, 2, true, false>);
            } else {
                launch(dsv4_hc_post_rms_norm_mul_f32<false, 256, 2, true, false>);
            }
        }
    } else if (vec && n_embd <= 4096) {
        if (do_convert) {
            if (gated) {
                launch(dsv4_hc_post_rms_norm_mul_f32<true,  256, 4, true, true>);
            } else {
                launch(dsv4_hc_post_rms_norm_mul_f32<false, 256, 4, true, true>);
            }
            ctx.convert_scratch_set(scratch, n_tokens, GGML_TYPE_Q8_1);
            ggml_set_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_NE0, (int32_t) flat_ne0);
        } else {
            if (gated) {
                launch(dsv4_hc_post_rms_norm_mul_f32<true,  256, 4, true, false>);
            } else {
                launch(dsv4_hc_post_rms_norm_mul_f32<false, 256, 4, true, false>);
            }
        }
    } else {
        if (gated) {
            launch(dsv4_hc_post_rms_norm_mul_f32<true,  256, 1, false, false>);
        } else {
            launch(dsv4_hc_post_rms_norm_mul_f32<false, 256, 1, false, false>);
        }
    }
}
