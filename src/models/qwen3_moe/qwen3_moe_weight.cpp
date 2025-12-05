#include "qwen3_moe_impl.hpp"

#include <cmath>
#include <iostream>

// ========================== Helper Functions ==========================

inline std::shared_ptr<Tensor> getInEmbd(const Qwen3MoEMeta *meta) {
    auto shape = std::vector<size_t>({meta->vocab_size, meta->hidden_size});
    return Tensor::weight(nullptr, meta->dt_logits, shape);
}

inline std::shared_ptr<Tensor> getOutNorm(const Qwen3MoEMeta *meta) {
    auto shape = std::vector<size_t>({meta->hidden_size});
    return Tensor::weight(nullptr, meta->dt_norm, shape);
}

inline std::shared_ptr<Tensor> getOutEmbd(const Qwen3MoEMeta *meta) {
    auto shape = std::vector<size_t>({meta->vocab_size, meta->hidden_size});
    return Tensor::weight(nullptr, meta->dt_logits, shape)->permute({1, 0});
}

inline std::shared_ptr<Tensor> getLayerNorm(const Qwen3MoEMeta *meta) {
    auto shape = std::vector<size_t>({meta->hidden_size});
    return Tensor::weight(nullptr, meta->dt_norm, shape);
}

inline std::shared_ptr<Tensor> getHeadNorm(const Qwen3MoEMeta *meta) {
    auto shape = std::vector<size_t>({meta->head_dim});
    return Tensor::weight(nullptr, meta->dt_norm, shape);
}

inline std::shared_ptr<LinearWeight> getLinear(
    const Qwen3MoEMeta *meta, size_t in_dim, size_t out_dim) {
    auto lw = std::make_shared<LinearWeight>();
    auto shape = std::vector<size_t>({out_dim, in_dim});
    lw->w = Tensor::weight(nullptr, meta->dt_weight, shape);
    return lw;
}

// ========================== Attention Weights ==========================

inline std::shared_ptr<Qwen3MoEAttentionWeight> getAttention(
    const Qwen3MoEMeta *meta, int ndev) {
    auto attn = std::make_shared<Qwen3MoEAttentionWeight>();
    size_t d = meta->hidden_size;
    size_t nh = meta->num_attention_heads;
    size_t nkvh = meta->num_key_value_heads;
    size_t head_dim = meta->head_dim;

    // Q/K norms (on head_dim)
    attn->q_norm = getHeadNorm(meta);
    attn->k_norm = getHeadNorm(meta);

    // Projections (distributed across devices)
    attn->q_proj = getLinear(meta, d, nh * head_dim / ndev);
    attn->k_proj = getLinear(meta, d, nkvh * head_dim / ndev);
    attn->v_proj = getLinear(meta, d, nkvh * head_dim / ndev);
    attn->o_proj = getLinear(meta, nh * head_dim / ndev, d);

    return attn;
}

// ========================== MoE Weights ==========================

inline std::shared_ptr<Qwen3MoEGateWeight> getGateWeight(const Qwen3MoEMeta *meta) {
    auto gw = std::make_shared<Qwen3MoEGateWeight>();
    // Router gate: [num_experts, hidden_size] -> permuted for gemm
    gw->w = Tensor::weight(nullptr, meta->dt_gate, {meta->num_experts, meta->hidden_size})->permute({1, 0});
    return gw;
}

inline std::shared_ptr<Qwen3MoEExpertWeight> getExpert(const Qwen3MoEMeta *meta, int ndev) {
    auto expert = std::make_shared<Qwen3MoEExpertWeight>();
    size_t d = meta->hidden_size;
    size_t di = meta->moe_intermediate_size;

    // Qwen3 MoE uses separate gate_proj, up_proj, down_proj
    expert->gate_proj = Tensor::weight(nullptr, meta->dt_weight, {di / ndev, d});
    expert->up_proj = Tensor::weight(nullptr, meta->dt_weight, {di / ndev, d});
    expert->down_proj = Tensor::weight(nullptr, meta->dt_weight, {d, di / ndev});

    return expert;
}

inline std::vector<std::shared_ptr<Qwen3MoEExpertWeight>> getExperts(
    const Qwen3MoEMeta *meta, int ndev) {
    std::vector<std::shared_ptr<Qwen3MoEExpertWeight>> experts(meta->num_experts);
    for (size_t i = 0; i < meta->num_experts; i++) {
        experts[i] = getExpert(meta, ndev);
    }
    return experts;
}

// ========================== Sin/Cos Tables ==========================

inline std::shared_ptr<Tensor> getSinTable(const Qwen3MoEMeta *meta) {
    auto half_dh = meta->head_dim / 2;
    auto unit = dsize(meta->dt_logits);
    void *table = std::malloc(meta->max_position_embeddings * half_dh * unit);

    for (size_t i = 0; i < meta->max_position_embeddings; i++) {
        for (size_t j = 0; j < half_dh; j++) {
            float _sin = std::sin(
                static_cast<float>(i) / std::pow(meta->rope_theta, static_cast<float>(j * 2) / meta->head_dim));
            if (meta->dt_logits == INFINI_DTYPE_F16) {
                ((uint16_t *)table)[i * half_dh + j] = f32_to_f16(_sin);
            } else if (meta->dt_logits == INFINI_DTYPE_BF16) {
                ((uint16_t *)table)[i * half_dh + j] = f32_to_bf16(_sin);
            } else if (meta->dt_logits == INFINI_DTYPE_F32) {
                ((float *)table)[i * half_dh + j] = _sin;
            } else {
                std::cout << "unsupported data type" << std::endl;
                exit(1);
            }
        }
    }
    auto shape = std::vector<size_t>({meta->max_position_embeddings, half_dh});
    auto tensor = Tensor::weight(table, meta->dt_logits, shape);
    std::free(table);
    return tensor;
}

inline std::shared_ptr<Tensor> getCosTable(const Qwen3MoEMeta *meta) {
    auto half_dh = meta->head_dim / 2;
    auto unit = dsize(meta->dt_logits);
    void *table = std::malloc(meta->max_position_embeddings * half_dh * unit);

    for (size_t i = 0; i < meta->max_position_embeddings; i++) {
        for (size_t j = 0; j < half_dh; j++) {
            float _cos = std::cos(
                static_cast<float>(i) / std::pow(meta->rope_theta, static_cast<float>(j * 2) / meta->head_dim));
            if (meta->dt_logits == INFINI_DTYPE_F16) {
                ((uint16_t *)table)[i * half_dh + j] = f32_to_f16(_cos);
            } else if (meta->dt_logits == INFINI_DTYPE_BF16) {
                ((uint16_t *)table)[i * half_dh + j] = f32_to_bf16(_cos);
            } else if (meta->dt_logits == INFINI_DTYPE_F32) {
                ((float *)table)[i * half_dh + j] = _cos;
            } else {
                std::cout << "unsupported data type" << std::endl;
                exit(1);
            }
        }
    }
    auto shape = std::vector<size_t>({meta->max_position_embeddings, half_dh});
    auto tensor = Tensor::weight(table, meta->dt_logits, shape);
    std::free(table);
    return tensor;
}

// ========================== Weights Constructor ==========================

Qwen3MoEWeights::Qwen3MoEWeights(
    const Qwen3MoEMeta *meta, infiniDevice_t device, int ndev, const int *dev_ids) {
    device_weights = std::vector<std::shared_ptr<Qwen3MoEDeviceWeights>>(ndev);

    for (int dev = 0; dev < ndev; dev++) {
        int dev_id = dev_ids[dev];
        RUN_INFINI(infinirtSetDevice(device, dev_id));
        device_weights[dev] = std::make_shared<Qwen3MoEDeviceWeights>();
        device_weights[dev]->device = device;
        device_weights[dev]->dev_id = dev_id;
        RUN_INFINI(infinirtStreamCreate(&device_weights[dev]->load_stream));

        // Global weights
        device_weights[dev]->w_in_embd = getInEmbd(meta);
        device_weights[dev]->w_out_norm = getOutNorm(meta);
        device_weights[dev]->w_out_embd = getOutEmbd(meta);
        device_weights[dev]->sin_table = getSinTable(meta);
        device_weights[dev]->cos_table = getCosTable(meta);

        // Layer weights
        device_weights[dev]->w_layers = std::vector<Qwen3MoELayerWeight>(meta->num_hidden_layers);

        for (size_t layer = 0; layer < meta->num_hidden_layers; layer++) {
            // Layer norms
            device_weights[dev]->w_layers[layer].input_layernorm = getLayerNorm(meta);
            device_weights[dev]->w_layers[layer].post_attention_layernorm = getLayerNorm(meta);

            // Attention
            device_weights[dev]->w_layers[layer].attn = getAttention(meta, ndev);

            // MoE (all layers are MoE in Qwen3 MoE with decoder_sparse_step=1)
            device_weights[dev]->w_layers[layer].gate = getGateWeight(meta);
            device_weights[dev]->w_layers[layer].experts = getExperts(meta, ndev);
        }
    }
}

// ========================== Weight Loading Functions ==========================

void load_input_embd(Qwen3MoEWeights *weights, void *cpu_ptr) {
    std::cout << "Loading input embedding from " << cpu_ptr << std::endl;
    for (int dev = 0; dev < int(weights->device_weights.size()); dev++) {
        auto weight = weights->device_weights[dev];
        RUN_INFINI(infinirtSetDevice(weight->device, weight->dev_id));
        weight->w_in_embd->load(cpu_ptr, weight->load_stream);
    }
}

void load_output_norm(Qwen3MoEWeights *weights, void *cpu_ptr) {
    std::cout << "Loading output norm from " << cpu_ptr << std::endl;
    for (int dev = 0; dev < int(weights->device_weights.size()); dev++) {
        auto weight = weights->device_weights[dev];
        RUN_INFINI(infinirtSetDevice(weight->device, weight->dev_id));
        weight->w_out_norm->load(cpu_ptr, weight->load_stream);
    }
}

void load_output_embd(Qwen3MoEWeights *weights, void *cpu_ptr) {
    std::cout << "Loading output embedding from " << cpu_ptr << std::endl;
    for (int dev = 0; dev < int(weights->device_weights.size()); dev++) {
        auto weight = weights->device_weights[dev];
        RUN_INFINI(infinirtSetDevice(weight->device, weight->dev_id));
        weight->w_out_embd->load(cpu_ptr, weight->load_stream);
    }
}

void load_input_layernorm(Qwen3MoEWeights *weights, void *cpu_ptr, size_t layer) {
    std::cout << "Loading input layernorm " << layer << " from " << cpu_ptr << std::endl;
    for (int dev = 0; dev < int(weights->device_weights.size()); dev++) {
        auto weight = weights->device_weights[dev];
        RUN_INFINI(infinirtSetDevice(weight->device, weight->dev_id));
        weight->w_layers[layer].input_layernorm->load(cpu_ptr, weight->load_stream);
    }
}

void load_q_norm(Qwen3MoEWeights *weights, void *cpu_ptr, size_t layer) {
    std::cout << "Loading q_norm " << layer << " from " << cpu_ptr << std::endl;
    for (int dev = 0; dev < int(weights->device_weights.size()); dev++) {
        auto weight = weights->device_weights[dev];
        RUN_INFINI(infinirtSetDevice(weight->device, weight->dev_id));
        weight->w_layers[layer].attn->q_norm->load(cpu_ptr, weight->load_stream);
    }
}

void load_k_norm(Qwen3MoEWeights *weights, void *cpu_ptr, size_t layer) {
    std::cout << "Loading k_norm " << layer << " from " << cpu_ptr << std::endl;
    for (int dev = 0; dev < int(weights->device_weights.size()); dev++) {
        auto weight = weights->device_weights[dev];
        RUN_INFINI(infinirtSetDevice(weight->device, weight->dev_id));
        weight->w_layers[layer].attn->k_norm->load(cpu_ptr, weight->load_stream);
    }
}

// Helper function for distributed linear loading
inline void load_dist_linear(void *w_ptr, std::shared_ptr<Tensor> w, size_t ndev, size_t dev, infinirtStream_t stream) {
    auto w_offset = w->shape()[0] * w->shape()[1] / ndev * dev * dsize(w->dtype());
    w->load(reinterpret_cast<char *>(w_ptr) + w_offset, stream);
}

void load_q_proj(Qwen3MoEWeights *weights, void *weight_ptr, size_t layer) {
    std::cout << "Loading q_proj " << layer << " from " << weight_ptr << std::endl;
    for (int dev = 0; dev < int(weights->device_weights.size()); dev++) {
        auto weight = weights->device_weights[dev];
        RUN_INFINI(infinirtSetDevice(weight->device, weight->dev_id));
        auto w = weight->w_layers[layer].attn->q_proj->w;
        load_dist_linear(weight_ptr, w, weights->device_weights.size(), dev, weight->load_stream);
    }
}

void load_k_proj(Qwen3MoEWeights *weights, void *weight_ptr, size_t layer) {
    std::cout << "Loading k_proj " << layer << " from " << weight_ptr << std::endl;
    for (int dev = 0; dev < int(weights->device_weights.size()); dev++) {
        auto weight = weights->device_weights[dev];
        RUN_INFINI(infinirtSetDevice(weight->device, weight->dev_id));
        auto w = weight->w_layers[layer].attn->k_proj->w;
        load_dist_linear(weight_ptr, w, weights->device_weights.size(), dev, weight->load_stream);
    }
}

void load_v_proj(Qwen3MoEWeights *weights, void *weight_ptr, size_t layer) {
    std::cout << "Loading v_proj " << layer << " from " << weight_ptr << std::endl;
    for (int dev = 0; dev < int(weights->device_weights.size()); dev++) {
        auto weight = weights->device_weights[dev];
        RUN_INFINI(infinirtSetDevice(weight->device, weight->dev_id));
        auto w = weight->w_layers[layer].attn->v_proj->w;
        load_dist_linear(weight_ptr, w, weights->device_weights.size(), dev, weight->load_stream);
    }
}

void load_o_proj(Qwen3MoEWeights *weights, void *weight_ptr, size_t layer) {
    std::cout << "Loading o_proj " << layer << " from " << weight_ptr << std::endl;
    for (int dev = 0; dev < int(weights->device_weights.size()); dev++) {
        auto weight = weights->device_weights[dev];
        RUN_INFINI(infinirtSetDevice(weight->device, weight->dev_id));
        auto w = weight->w_layers[layer].attn->o_proj->w;
        load_dist_linear(weight_ptr, w, weights->device_weights.size(), dev, weight->load_stream);
    }
}

void load_post_attention_layernorm(Qwen3MoEWeights *weights, void *cpu_ptr, size_t layer) {
    std::cout << "Loading post_attention_layernorm " << layer << " from " << cpu_ptr << std::endl;
    for (int dev = 0; dev < int(weights->device_weights.size()); dev++) {
        auto weight = weights->device_weights[dev];
        RUN_INFINI(infinirtSetDevice(weight->device, weight->dev_id));
        weight->w_layers[layer].post_attention_layernorm->load(cpu_ptr, weight->load_stream);
    }
}

void load_gate_weight(Qwen3MoEWeights *weights, void *cpu_ptr, size_t layer) {
    std::cout << "Loading gate weight " << layer << " from " << cpu_ptr << std::endl;
    for (int dev = 0; dev < int(weights->device_weights.size()); dev++) {
        auto weight = weights->device_weights[dev];
        RUN_INFINI(infinirtSetDevice(weight->device, weight->dev_id));
        weight->w_layers[layer].gate->w->load(cpu_ptr, weight->load_stream);
    }
}

void load_expert(Qwen3MoEWeights *weights,
                 void *gate_weight_ptr,
                 void *up_weight_ptr,
                 void *down_weight_ptr,
                 size_t layer_id, size_t expert_id) {
    std::cout << "Loading expert " << layer_id << " expert " << expert_id
              << " from " << gate_weight_ptr << std::endl;
    for (int dev = 0; dev < int(weights->device_weights.size()); dev++) {
        auto weight = weights->device_weights[dev];
        RUN_INFINI(infinirtSetDevice(weight->device, weight->dev_id));

        auto gate_w = weight->w_layers[layer_id].experts[expert_id]->gate_proj;
        auto up_w = weight->w_layers[layer_id].experts[expert_id]->up_proj;
        auto down_w = weight->w_layers[layer_id].experts[expert_id]->down_proj;

        load_dist_linear(gate_weight_ptr, gate_w, weights->device_weights.size(), dev, weight->load_stream);
        load_dist_linear(up_weight_ptr, up_w, weights->device_weights.size(), dev, weight->load_stream);
        load_dist_linear(down_weight_ptr, down_w, weights->device_weights.size(), dev, weight->load_stream);
    }
}

// ========================== Weight Loader ==========================

static Qwen3MoEWeightLoader weight_loader = {
    // Global
    .load_input_embd = load_input_embd,
    .load_output_norm = load_output_norm,
    .load_output_embd = load_output_embd,
    // Attention
    .load_input_layernorm = load_input_layernorm,
    .load_q_norm = load_q_norm,
    .load_k_norm = load_k_norm,
    .load_q_proj = load_q_proj,
    .load_k_proj = load_k_proj,
    .load_v_proj = load_v_proj,
    .load_o_proj = load_o_proj,
    // MLP
    .load_post_attention_layernorm = load_post_attention_layernorm,
    .load_gate_weight = load_gate_weight,
    // Experts
    .load_expert = load_expert,
};

// ========================== C API ==========================

__C Qwen3MoEWeights *
createQwen3MoEWeights(const Qwen3MoEMeta *meta,
                      infiniDevice_t device,
                      int ndev,
                      const int *dev_ids) {
    auto weights = new Qwen3MoEWeights(meta, device, ndev, dev_ids);
    return weights;
}

__C Qwen3MoEWeightLoader *
createQwen3MoEWeightLoader() {
    return &weight_loader;
}

