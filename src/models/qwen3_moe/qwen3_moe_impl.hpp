#ifndef QWEN3_MOE_IMPL_H
#define QWEN3_MOE_IMPL_H

#include "infinicore_infer/models/qwen3_moe.h"

#include "../../allocator.hpp"
#include "../../tensor.hpp"

#include <condition_variable>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

// ========================== Weight Structures ==========================

// Standard Linear Weight (non-quantized, for Qwen3 MoE bf16 model)
struct LinearWeight {
    std::shared_ptr<Tensor> w;
};

// Attention Weights for Qwen3 MoE (standard GQA with Q/K norms)
struct Qwen3MoEAttentionWeight {
    std::shared_ptr<Tensor> q_norm;     // RMSNorm for Q
    std::shared_ptr<Tensor> k_norm;     // RMSNorm for K
    std::shared_ptr<LinearWeight> q_proj;
    std::shared_ptr<LinearWeight> k_proj;
    std::shared_ptr<LinearWeight> v_proj;
    std::shared_ptr<LinearWeight> o_proj;
};

// Router Gate Weight (for MoE routing)
struct Qwen3MoEGateWeight {
    std::shared_ptr<Tensor> w;  // [num_experts, hidden_size]
};

// Expert MLP Weight (gate_proj, up_proj, down_proj separate)
struct Qwen3MoEExpertWeight {
    std::shared_ptr<Tensor> gate_proj;  // [moe_intermediate_size, hidden_size]
    std::shared_ptr<Tensor> up_proj;    // [moe_intermediate_size, hidden_size]
    std::shared_ptr<Tensor> down_proj;  // [hidden_size, moe_intermediate_size]
};

// Layer Weight
struct Qwen3MoELayerWeight {
    std::shared_ptr<Tensor> input_layernorm;
    std::shared_ptr<Qwen3MoEAttentionWeight> attn;
    std::shared_ptr<Tensor> post_attention_layernorm;
    std::shared_ptr<Qwen3MoEGateWeight> gate;
    std::vector<std::shared_ptr<Qwen3MoEExpertWeight>> experts;
};

// ========================== Device Weights ==========================

struct Qwen3MoEDeviceWeights {
    std::shared_ptr<Tensor> w_in_embd;
    std::shared_ptr<Tensor> w_out_norm;
    std::shared_ptr<Tensor> w_out_embd;
    std::shared_ptr<Tensor> sin_table;
    std::shared_ptr<Tensor> cos_table;
    std::vector<Qwen3MoELayerWeight> w_layers;
    infiniDevice_t device;
    int dev_id;
    infinirtStream_t load_stream;
};

struct Qwen3MoEWeights {
    std::vector<std::shared_ptr<Qwen3MoEDeviceWeights>> device_weights;

    Qwen3MoEWeights(const Qwen3MoEMeta *meta,
                    infiniDevice_t device,
                    int ndev,
                    const int *dev_ids);
};

// ========================== Device Resource ==========================

struct Qwen3MoEDeviceResource {
    // Device
    infiniDevice_t device;
    int device_id;
    infiniopHandle_t handle;
    // Weights
    std::shared_ptr<Qwen3MoEDeviceWeights> weights;
    // Streams
    infinirtStream_t stream;
    // Communicator
    infinicclComm_t comm;

    std::shared_ptr<MemoryPool> memory_pool;
};

// ========================== Inference State ==========================

struct Qwen3MoEInferState {
    std::mutex mtx;
    std::condition_variable cv_load, cv_start, cv_done;
    bool loaded = false;
    bool proceed = false;
    bool exit_flag = false;
};

struct Qwen3MoEInferRequest {
    const uint32_t *tokens;
    uint32_t ntok;
    const uint32_t *req_lens;
    uint32_t nreq;
    const uint32_t *req_pos;
    struct Qwen3MoECache **kv_caches;
    const float *temperature;
    const uint32_t *topk;
    const float *topp;
    uint32_t *output;
    void *logits;
};

// ========================== Model ==========================

struct Qwen3MoEModel {
    Qwen3MoEMeta meta;
    infiniDevice_t device;
    std::vector<int> dev_ids;
    std::vector<Qwen3MoEDeviceResource> dev_resources;
    std::vector<Qwen3MoEInferState> states;
    std::vector<std::thread> threads;
    Qwen3MoEInferRequest req;

    Qwen3MoEModel(const Qwen3MoEMeta *, const Qwen3MoEWeights *weights);
};

// ========================== KV Cache ==========================
// Qwen3 MoE uses standard KV cache (not MLA like DeepSeek)
struct Qwen3MoECache {
    // k_cache: [ndev][nlayer] -> [max_seq_len, num_kv_heads, head_dim]
    // v_cache: [ndev][nlayer] -> [max_seq_len, num_kv_heads, head_dim]
    std::vector<std::vector<std::shared_ptr<Tensor>>> k_cache, v_cache;
};

#endif // QWEN3_MOE_IMPL_H

