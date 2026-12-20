#include "common-context.cuh"

void ggml_cuda_op_repeat(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_add(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_sub(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_mul(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_div(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_repeat_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_fused_add(ggml_backend_cuda_context & ctx, ggml_tensor * dst, int n_fuse);
void ggml_cuda_op_fused_mul(ggml_backend_cuda_context & ctx, ggml_tensor * dst, int n_fuse);

// dst = softplus(x + b)*s, the fused ADD -> SOFTPLUS -> MUL chain of the GDN gate (qwen35, qwen4exp).
// x may be a strided view (only nb[0] == sizeof(float) is assumed), b and s are per-row vectors
// that broadcast over x's rows. dst is contiguous F32 with x's shape.
void ggml_cuda_op_add_softplus_mul(ggml_backend_cuda_context & ctx,
        const ggml_tensor * add_node, const ggml_tensor * unary_node, const ggml_tensor * mul_node);

// dst = y + x*sigmoid(g), the fused SIGMOID -> MUL -> ADD chain of the shared-expert output (qwen4exp).
// g holds one value per row (ne[0] == 1), x/y/dst are contiguous F32 [ne0, ne1].
void ggml_cuda_op_sigmoid_mul_add(ggml_backend_cuda_context & ctx,
        const ggml_tensor * unary_node, const ggml_tensor * mul_node, const ggml_tensor * add_node);
