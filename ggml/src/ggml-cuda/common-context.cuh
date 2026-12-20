#pragma once

#include "common.cuh"

#include <array>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#if CUDART_VERSION >= 12000 || defined(GGML_USE_MUSA)
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        return cublasGetStatusString(err);
    }
#else
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        switch (err) {
            case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
            case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
            case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
            case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
            case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
            case CUBLAS_STATUS_MAPPING_ERROR: return "CUBLAS_STATUS_MAPPING_ERROR";
            case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
            case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
            case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
            default: return "unknown error";
        }
    }
#endif // CUDART_VERSION >= 12000

#define CUBLAS_CHECK(err) CUDA_CHECK_GEN(err, CUBLAS_STATUS_SUCCESS, cublas_get_error_str)

#ifdef GGML_USE_NCCL
#define NCCL_CHECK(err) CUDA_CHECK_GEN(err, ncclSuccess, ncclGetErrorString)
#endif // GGML_USE_NCCL

#if !defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_VMM)
static const char * cu_get_error_str(CUresult err) {
    const char * err_str;
    cuGetErrorString(err, &err_str);
    return err_str;
}
#define CU_CHECK(err) CUDA_CHECK_GEN(err, CUDA_SUCCESS, cu_get_error_str)
#endif

// Checks whether the tensor's base data pointer and higher-dimensional strides are byte-aligned to `alignment` bytes.
static bool ggml_cuda_is_aligned(const ggml_tensor * tensor, const size_t alignment) {
    GGML_ASSERT(tensor != nullptr);
    return (reinterpret_cast<uintptr_t>(tensor->data) % alignment) == 0 &&
           tensor->nb[1] % alignment == 0 &&
           tensor->nb[2] % alignment == 0 &&
           tensor->nb[3] % alignment == 0;
}

static bool ggml_cuda_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_KVARN_VIEW || t->op == GGML_OP_NONE;
}

struct ggml_cuda_device_info {
    int device_count;           // number of (possibly virtual) devices exposed to the rest of ggml
    int physical_device_count;  // number of physical CUDA devices actually present

    struct cuda_device_info {
        int     cc;                             // compute capability
        int     nsm;                            // number of streaming multiprocessors
        size_t  smpb;                           // max. shared memory per block
        size_t  smpbo;                          // max. shared memory per block (with opt-in)
        bool    integrated;                     // Device is integrated as opposed to discrete
        enum ggml_backend_dev_type type;        // GPU or IGPU, from cudaDeviceProp::integrated
        bool    vmm;                            // virtual memory support
        size_t  vmm_granularity;                // granularity of virtual memory
        size_t  total_vram;
        int     warp_size;                      // Number of threads in a dispatch
        int     max_threads_per_block;           // Maximum resident threads in one block
        bool    supports_cooperative_launch;    // whether cooperative launch is supported
        bool    prefer_fp32_acc;                // prefer BF16 inputs with FP32 accumulation for quantized cuBLAS
        int     physical_device;                // backing physical CUDA device for this (virtual) device
        int     physical_share_count;           // number of (virtual) devices sharing this device's physical GPU
        int     virtual_index;                  // index of this (virtual) device among those sharing its physical GPU
    };

    cuda_device_info devices[GGML_CUDA_MAX_DEVICES] = {};

    std::array<float, GGML_CUDA_MAX_DEVICES> default_tensor_split = {};
};

const ggml_cuda_device_info & ggml_cuda_info();

bool ggml_cuda_pool_debug_enabled();

struct ggml_cuda_pool {
    virtual ~ggml_cuda_pool() = default;

    virtual void * alloc(size_t size, size_t * actual_size) = 0;
    virtual void free(void * ptr, size_t size) = 0;
};

template<typename T>
struct ggml_cuda_pool_alloc {
    ggml_cuda_pool * pool = nullptr;
    T * ptr = nullptr;
    size_t actual_size = 0;

    ggml_cuda_pool_alloc() = default;

    explicit ggml_cuda_pool_alloc(ggml_cuda_pool & pool) : pool(&pool) {
    }

    ggml_cuda_pool_alloc(ggml_cuda_pool & pool, size_t size) : pool(&pool) {
        alloc(size);
    }

    ~ggml_cuda_pool_alloc() {
        if (ptr != nullptr) {
            pool->free(ptr, actual_size);
        }
    }

    // size is in number of elements
    T * alloc(size_t size) {
        GGML_ASSERT(pool != nullptr);
        GGML_ASSERT(ptr == nullptr);
        ptr = (T *) pool->alloc(size * sizeof(T), &this->actual_size);
        return ptr;
    }

    T * alloc(ggml_cuda_pool & pool, size_t size) {
        this->pool = &pool;
        return alloc(size);
    }

    T * get() {
        return ptr;
    }

    ggml_cuda_pool_alloc(const ggml_cuda_pool_alloc &) = delete;
    ggml_cuda_pool_alloc(ggml_cuda_pool_alloc &&) = delete;
    ggml_cuda_pool_alloc& operator=(const ggml_cuda_pool_alloc &) = delete;
    ggml_cuda_pool_alloc& operator=(ggml_cuda_pool_alloc &&) = delete;
};


// backend interface

struct ggml_tensor_extra_gpu {
    void * data_device[GGML_CUDA_MAX_DEVICES]; // 1 pointer for each device for split tensors
    cudaEvent_t events[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS]; // events for synchronizing multiple GPUs
};


#if (defined(GGML_CUDA_USE_GRAPHS) || defined(GGML_HIP_GRAPHS)) || defined(GGML_MUSA_GRAPHS)
#define USE_CUDA_GRAPH
#endif

// defined in graph.cuh
struct ggml_cuda_graph;
struct ggml_cuda_stream_context;

// defined in internal-ops.cuh
struct ggml_cuda_internal_async;

struct ggml_cuda_graph_key {
    const void * first_node_ptr = nullptr;
    uint64_t     signature      = 0;

    bool operator==(const ggml_cuda_graph_key & other) const {
        return first_node_ptr == other.first_node_ptr && signature == other.signature;
    }
    bool operator!=(const ggml_cuda_graph_key & other) const {
        return !(*this == other);
    }
};

struct ggml_cuda_graph_key_hash {
    size_t operator()(const ggml_cuda_graph_key & k) const noexcept {
        uint64_t h = (uint64_t)(uintptr_t) k.first_node_ptr;
        h ^= k.signature + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        return (size_t) h;
    }
};

// [TAG_CONVERT_SCRATCH]
// A producer node can also write its output converted to another type, for the matmuls that read it (now: q8_1 rows of a fused RMS_NORM -> MUL for MMVQ).
// graph_optimize reserves the scratch with add_scratch. producer->extra points to the scratch, scratch->extra points back to the producer.
// The producer sets the op_params of the scratch when it writes converted rows. They are cleared at the end of the graph_compute call that wrote them: graph_optimize only sees the producer's split, so the scratch is freed after the last reader in that split and must not be read from a later split or evaluation.
enum ggml_cuda_convert_param {
    GGML_CUDA_CONVERT_PARAM_NROWS = 0, // rows written in the current graph_compute call, 0: none
    GGML_CUDA_CONVERT_PARAM_TYPE  = 1, // ggml_type of the rows
};

// the convert scratch of a producer, or nullptr; only the MUL of a fused RMS_NORM -> MUL has one
static inline ggml_tensor * ggml_cuda_convert_scratch(const ggml_tensor * producer) {
    if (producer->op != GGML_OP_MUL || producer->extra == nullptr) {
        return nullptr;
    }
    ggml_tensor * scratch = (ggml_tensor *) producer->extra;
    GGML_ASSERT(scratch->op == GGML_OP_NONE && scratch->type == GGML_TYPE_I8 && scratch->extra == producer && "extra of a MUL must be its convert scratch");
    return scratch;
}

struct ggml_backend_cuda_context {
    int device;
    std::string name;
    cudaEvent_t copy_event = nullptr;

    // Dedicated non-blocking async peer copy stream with 2-slot double-buffered
    // HBM2 staging, used for slow-PCIe multi-GPU tensor copies.
    cudaStream_t peer_copy_stream = nullptr;
    void *       peer_stage_buf[2] = { nullptr, nullptr };
    size_t       peer_stage_size[2] = { 0, 0 };
    cudaEvent_t  peer_stage_ready[2] = { nullptr, nullptr };
    cudaEvent_t  peer_stage_done[2]  = { nullptr, nullptr };
    bool         peer_stage_done_recorded[2] = { false, false };
    int          peer_stage_idx = 0;

    cudaStream_t streams[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    cublasHandle_t cublas_handles[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    void * cublas_workspaces[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    size_t cublas_workspace_sizes[GGML_CUDA_MAX_DEVICES] = {};
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
    cublasLtHandle_t cublaslt_handles[GGML_CUDA_MAX_DEVICES] = {};
#endif

    int curr_stream_no = 0;

    // [TAG_CONVERT_SCRATCH] convert scratches written in the current graph_compute call
    std::vector<ggml_tensor *> convert_written;

    // at the producer: nrows rows of type were written to the scratch
    void convert_scratch_set(ggml_tensor * scratch, const int64_t nrows, const ggml_type type) {
        GGML_ASSERT(nrows > 0 && nrows <= INT32_MAX);
        ggml_set_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_NROWS, (int32_t) nrows);
        ggml_set_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_TYPE,  (int32_t) type);
        convert_written.push_back(scratch);
    }

    // at the end of graph_compute: the rows are not valid outside the call that wrote them
    void convert_scratch_clear() {
        for (ggml_tensor * scratch : convert_written) {
            memset(scratch->op_params, 0, sizeof(scratch->op_params));
        }
        convert_written.clear();
    }

#ifdef USE_CUDA_GRAPH
    // Map from (first_node_ptr, shape signature) to cuda_graph - allows multiple graphs per context
    // across CPU/GPU splits and across varying token counts (e.g. MTP T=1..4, DFlash2 T=1..8).
    std::unordered_map<ggml_cuda_graph_key, std::unique_ptr<ggml_cuda_graph>, ggml_cuda_graph_key_hash> cuda_graphs;

    int64_t next_graph_eviction_time = 0;
    int64_t last_graph_use_time = 0;

    // Memoized shape signature for the current cgraph (keyed by pointer + non-zero uid)
    const ggml_cgraph * cached_sig_graph = nullptr;
    uint64_t            cached_sig_uid   = 0;
    uint64_t            cached_sig_val   = 0;

    // defined in ggml-cuda.cu, which includes graph.cuh
    ggml_cuda_graph * cuda_graph(const ggml_cuda_graph_key & key, int64_t time_now = ggml_time_us());
    void clear_cuda_graphs();

    // Check if any CUDA graph is enabled for this context (used by kernels that need to know
    // if graphs are in use without having access to the specific graph key)
    bool any_cuda_graph_enabled() const;

    // Check if any CUDA graph has an instance for this context
    bool any_cuda_graph_has_instance() const;
#endif // USE_CUDA_GRAPH

    // Per-stream cache for contiguous F32 -> F16 src1 conversions reused across sibling
    // cuBLAS matmuls (e.g. wqkv/wqkv_gate/ssm_alpha/ssm_beta, wq/wk/wv, ffn_gate/ffn_up).
    struct cublas_src1_f16_cache_entry {
        const void * src_ptr       = nullptr;
        int64_t      nelements     = 0;
        void *       dev_buf       = nullptr;
        size_t       dev_buf_bytes = 0;
    };
    cublas_src1_f16_cache_entry cublas_src1_f16_cache[GGML_CUDA_MAX_STREAMS];
    bool is_capturing = false;

    // Per-stream 2-slot LRU cache for contiguous F32 -> Q8_1 src1 quantizations reused across sibling
    // MMVQ projections (e.g. GDN wqkv_z + ssm_beta_alpha_cat, QSA wq/wk/wv, MoE router + routed + shared).
    static constexpr int MMVQ_Q8_1_CACHE_SLOTS = 2;
    struct mmvq_q8_1_cache_entry {
        const void * src_ptr       = nullptr;
        int64_t      ne10          = 0;
        int64_t      ne11          = 0;
        int64_t      ne12          = 0;
        int64_t      ne13          = 0;
        int64_t      s11           = 0;
        int64_t      s12           = 0;
        int64_t      s13           = 0;
        size_t       src_nbytes    = 0;
        ggml_type    src_type      = GGML_TYPE_COUNT;
        void *       dev_buf       = nullptr;
        size_t       dev_buf_bytes = 0;
        uint64_t     last_used     = 0;
    };
    mmvq_q8_1_cache_entry mmvq_q8_1_cache[GGML_CUDA_MAX_STREAMS][MMVQ_Q8_1_CACHE_SLOTS];
    uint64_t              mmvq_q8_1_cache_tick[GGML_CUDA_MAX_STREAMS] = {};

    void invalidate_cublas_src1_f16_cache() {
        for (int s = 0; s < GGML_CUDA_MAX_STREAMS; ++s) {
            cublas_src1_f16_cache[s].src_ptr   = nullptr;
            cublas_src1_f16_cache[s].nelements = 0;
        }
    }

    void invalidate_cublas_src1_f16_cache_if_overlap(const void * dst_ptr, size_t dst_bytes) {
        if (dst_ptr == nullptr || dst_bytes == 0) {
            return;
        }
        const uintptr_t d_beg = (uintptr_t) dst_ptr;
        const uintptr_t d_end = d_beg + dst_bytes;
        for (int s = 0; s < GGML_CUDA_MAX_STREAMS; ++s) {
            auto & e = cublas_src1_f16_cache[s];
            if (e.src_ptr != nullptr) {
                const uintptr_t s_beg = (uintptr_t) e.src_ptr;
                const uintptr_t s_end = s_beg + (size_t) e.nelements * sizeof(float);
                if (d_beg < s_end && s_beg < d_end) {
                    e.src_ptr   = nullptr;
                    e.nelements = 0;
                }
            }
        }
    }

    void invalidate_mmvq_q8_1_cache() {
        for (int s = 0; s < GGML_CUDA_MAX_STREAMS; ++s) {
            for (int slot = 0; slot < MMVQ_Q8_1_CACHE_SLOTS; ++slot) {
                mmvq_q8_1_cache[s][slot].src_ptr    = nullptr;
                mmvq_q8_1_cache[s][slot].src_nbytes = 0;
            }
        }
    }

    void invalidate_mmvq_q8_1_cache_if_overlap(const void * dst_ptr, size_t dst_bytes) {
        if (dst_ptr == nullptr || dst_bytes == 0) {
            return;
        }
        const uintptr_t d_beg = (uintptr_t) dst_ptr;
        const uintptr_t d_end = d_beg + dst_bytes;
        for (int s = 0; s < GGML_CUDA_MAX_STREAMS; ++s) {
            for (int slot = 0; slot < MMVQ_Q8_1_CACHE_SLOTS; ++slot) {
                auto & e = mmvq_q8_1_cache[s][slot];
                if (e.src_ptr != nullptr) {
                    const uintptr_t s_beg = (uintptr_t) e.src_ptr;
                    const uintptr_t s_end = s_beg + e.src_nbytes;
                    if (d_beg < s_end && s_beg < d_end) {
                        e.src_ptr    = nullptr;
                        e.src_nbytes = 0;
                    }
                }
            }
        }
    }

    explicit ggml_backend_cuda_context(int device);

    std::unique_ptr<ggml_cuda_stream_context> concurrent_stream_context;
    std::unique_ptr<ggml_cuda_internal_async> internal_async;

    ~ggml_backend_cuda_context();

    cudaStream_t stream(int device, int stream) {
        if (streams[device][stream] == nullptr) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaStreamCreateWithFlags(&streams[device][stream], cudaStreamNonBlocking));
        }
        return streams[device][stream];
    }

    cudaStream_t stream() { return stream(device, curr_stream_no); }

    ggml_cuda_stream_context & stream_context() { return *concurrent_stream_context; }

    cublasHandle_t cublas_handle() {
        if (cublas_handles[device][curr_stream_no] == nullptr) {
            ggml_cuda_set_device(device);
            CUBLAS_CHECK(cublasCreate(&cublas_handles[device][curr_stream_no]));
            CUBLAS_CHECK(cublasSetMathMode(cublas_handles[device][curr_stream_no], CUBLAS_TF32_TENSOR_OP_MATH));
            CUBLAS_CHECK(cublasSetStream(cublas_handles[device][curr_stream_no], stream()));
#if (defined(GGML_USE_HIP) && HIP_VERSION >= 70000000) || (!defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && (CUBLAS_VER_MAJOR > 11 || (CUBLAS_VER_MAJOR == 11 && CUBLAS_VER_MINOR >= 2)))
            if (cublas_workspace_sizes[device] == 0) {
#if defined(GGML_USE_HIP)
                cublas_workspace_sizes[device] = 32 * 1024 * 1024;
#else
                const int cc = ggml_cuda_info().devices[device].cc;
                cublas_workspace_sizes[device] = (cc >= GGML_CUDA_CC_HOPPER) ? 32 * 1024 * 1024 : 4 * 1024 * 1024;
#endif
            }
            CUDA_CHECK(cudaMalloc(&cublas_workspaces[device][curr_stream_no], cublas_workspace_sizes[device]));
            CUBLAS_CHECK(cublasSetWorkspace(cublas_handles[device][curr_stream_no], cublas_workspaces[device][curr_stream_no], cublas_workspace_sizes[device]));
#endif
        }
        return cublas_handles[device][curr_stream_no];
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
    cublasLtHandle_t cublaslt_handle() {
        if (cublaslt_handles[device] == nullptr) {
            ggml_cuda_set_device(device);
            CUBLAS_CHECK(cublasLtCreate(&cublaslt_handles[device]));
        }
        return cublaslt_handles[device];
    }
#endif

    // pool
    std::unique_ptr<ggml_cuda_pool> pools[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS];

    static std::unique_ptr<ggml_cuda_pool> new_pool_for_device(ggml_backend_cuda_context & ctx, int device, int stream_no);

    ggml_cuda_pool & pool(int device) {
        if (pools[device][curr_stream_no] == nullptr) {
            pools[device][curr_stream_no] = new_pool_for_device(*this, device, curr_stream_no);
        }
        return *pools[device][curr_stream_no];
    }

    ggml_cuda_pool & pool() {
        return pool(device);
    }
};
