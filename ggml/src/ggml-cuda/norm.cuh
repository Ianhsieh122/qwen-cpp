#include "common-context.cuh"

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx,
                       ggml_tensor *               dst,
                       ggml_tensor *               mul = nullptr,
                       ggml_tensor *               add = nullptr);

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// RMS_NORM(x) -> MUL by w. w is F32 and only has to broadcast over the rows of x: both the usual
// 1-D gamma [ne0] and a multi-dimensional gamma such as the 2-D [ne0, ne1] weights of the qwen4exp
// hyper-connection mixers fuse into the same kernel (see rms_norm_f32 in norm.cu).
void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor);

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor);

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor);

void ggml_cuda_op_rms_norm_fused_add_mul(ggml_backend_cuda_context & ctx,
                                         ggml_tensor *               norm1,
                                         ggml_tensor *               mul1,
                                         ggml_tensor *               add1,
                                         ggml_tensor *               norm2,
                                         ggml_tensor *               mul2);

// Fused RMS_NORM(x) * w * sigmoid(gate): qwen4exp GDN gated output norm (build_norm_gated).
void ggml_cuda_op_rms_norm_mul_sigmoid_mul(ggml_backend_cuda_context & ctx,
                                           ggml_tensor *               rms_norm,
                                           ggml_tensor *               mul_w,
                                           ggml_tensor *               sigmoid_node,
                                           ggml_tensor *               mul_out);

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// [MUL by w ->] L2_NORM -> SCALE [-> MUL by f], w broadcasts over the rows, f is one value per channel/sample
void ggml_cuda_op_l2_clip(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * l2_norm,
        const ggml_tensor * scale, const ggml_tensor * f, ggml_tensor * dst);
