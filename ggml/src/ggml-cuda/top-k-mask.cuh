#include "common-context.cuh"

void ggml_cuda_op_top_k_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_top_k_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_top_k_rows_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst_i32, ggml_tensor * dst_mask);
