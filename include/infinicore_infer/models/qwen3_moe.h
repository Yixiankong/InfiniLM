#ifndef QWEN3_MOE_H
#define QWEN3_MOE_H

#include <infiniccl.h>
#include <infiniop.h>
#include <infinirt.h>

#include <stddef.h>
#include <stdint.h>

struct Qwen3MoEWeights;

// Function pointer signatures for weight loading
typedef void (*qwen3_load_global_fn)(Qwen3MoEWeights *, void *cpu_ptr);
typedef void (*qwen3_load_layer_fn)(Qwen3MoEWeights *, void *cpu_ptr, size_t layer_id);
typedef void (*qwen3_load_layer_linear_fn)(Qwen3MoEWeights *, void *weight_ptr, size_t layer_id);
typedef void (*qwen3_load_layer_expert_fn)(
    Qwen3MoEWeights *,
    void *gate_weight_ptr,
    void *up_weight_ptr,
    void *down_weight_ptr,
    size_t layer_id, size_t expert_id);

// Struct containing all weight loading functions
typedef struct {
    // Global
    qwen3_load_global_fn load_input_embd;
    qwen3_load_global_fn load_output_norm;
    qwen3_load_global_fn load_output_embd;

    // Attention
    qwen3_load_layer_fn load_input_layernorm;
    qwen3_load_layer_fn load_q_norm;
    qwen3_load_layer_fn load_k_norm;
    qwen3_load_layer_linear_fn load_q_proj;
    qwen3_load_layer_linear_fn load_k_proj;
    qwen3_load_layer_linear_fn load_v_proj;
    qwen3_load_layer_linear_fn load_o_proj;

    // MLP
    qwen3_load_layer_fn load_post_attention_layernorm;
    qwen3_load_layer_fn load_gate_weight;

    // Per-expert functions (gate_proj, up_proj, down_proj)
    qwen3_load_layer_expert_fn load_expert;

} Qwen3MoEWeightLoader;

struct Qwen3MoEModel;

typedef struct {
    infiniDtype_t dt_logits;    // Data type for logits/activations
    infiniDtype_t dt_norm;      // Data type for norm weights
    infiniDtype_t dt_weight;    // Data type for linear weights
    infiniDtype_t dt_gate;      // Data type for router gate weight

    size_t num_hidden_layers;   // Number of decoder layers
    size_t hidden_size;         // Hidden dimension (d)
    size_t num_attention_heads; // Number of attention heads (nh)
    size_t num_key_value_heads; // Number of key-value heads for GQA (nkvh)
    size_t head_dim;            // Head dimension

    size_t intermediate_size;      // Dense MLP intermediate size (not used in pure MoE)
    size_t moe_intermediate_size;  // MoE expert intermediate size
    size_t num_experts;            // Total number of experts
    size_t num_experts_per_tok;    // Number of experts per token (topk)

    size_t max_position_embeddings;  // Maximum sequence length
    size_t vocab_size;               // Vocabulary size

    float rms_norm_eps;   // RMSNorm epsilon
    float rope_theta;     // RoPE base frequency

    uint32_t bos_token_id;
    uint32_t eos_token_id;

    bool norm_topk_prob;  // Whether to normalize topk probabilities

} Qwen3MoEMeta;

//////////////////// APIs ///////////////////////

/// @brief Create model weights structure
__C __export struct Qwen3MoEWeights *
createQwen3MoEWeights(const Qwen3MoEMeta *meta,
                      infiniDevice_t device,
                      int ndev,
                      const int *dev_ids);

/// @brief Create weight loader
__C __export Qwen3MoEWeightLoader *
createQwen3MoEWeightLoader();

/// @brief Create model
__C __export struct Qwen3MoEModel *
createQwen3MoEModel(const Qwen3MoEMeta *,
                    const Qwen3MoEWeights *);

/// @brief Destroy model
__C __export void destroyQwen3MoEModel(struct Qwen3MoEModel *);

/// @brief Create KV cache
__C __export struct Qwen3MoECache *
createQwen3MoECache(const struct Qwen3MoEModel *);

/// @brief Drop KV cache
__C __export void
dropQwen3MoECache(const struct Qwen3MoEModel *,
                  struct Qwen3MoECache *);

/// @brief Batch inference one round with sampling
/// @param tokens Input token array
/// @param ntok Total number of input tokens
/// @param req_lens Number of tokens per request
/// @param nreq Number of requests
/// @param req_pos Starting position for each request
/// @param kv_caches KV cache for each request
/// @param temperature Sampling temperature (0 for greedy)
/// @param topk Sampling topk (1 for greedy)
/// @param topp Sampling topp
/// @param output Output token array, one per request
__C __export void
inferBatchQwen3MoE(struct Qwen3MoEModel *,
                   const uint32_t *tokens, uint32_t ntok,
                   const uint32_t *req_lens, uint32_t nreq, const uint32_t *req_pos,
                   struct Qwen3MoECache **caches,
                   const float *temperature, const uint32_t *topk, const float *topp,
                   uint32_t *output);

/// @brief Batch forward pass, output logits
/// @param tokens Input token array
/// @param ntok Total number of input tokens
/// @param req_lens Number of tokens per request
/// @param nreq Number of requests
/// @param req_pos Starting position for each request
/// @param kv_caches KV cache for each request
/// @param logits Output logits array
__C __export void
forwardBatchQwen3MoE(struct Qwen3MoEModel *,
                     const uint32_t *tokens, uint32_t ntok,
                     const uint32_t *req_lens, uint32_t nreq, const uint32_t *req_pos,
                     struct Qwen3MoECache **caches,
                     void *logits);

#endif // QWEN3_MOE_H

