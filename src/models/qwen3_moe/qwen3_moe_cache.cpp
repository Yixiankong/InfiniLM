#include "qwen3_moe_impl.hpp"

__C struct Qwen3MoECache *
createQwen3MoECache(const struct Qwen3MoEModel *model) {
    auto cache = new Qwen3MoECache();
    auto ndev = model->dev_ids.size();
    auto nlayer = model->meta.num_hidden_layers;
    auto max_seq_len = model->meta.max_position_embeddings;
    auto nkvh = model->meta.num_key_value_heads / ndev;  // Distributed across devices
    auto head_dim = model->meta.head_dim;
    auto dt = model->meta.dt_logits;

    cache->k_cache = std::vector<std::vector<std::shared_ptr<Tensor>>>(ndev);
    cache->v_cache = std::vector<std::vector<std::shared_ptr<Tensor>>>(ndev);

    for (size_t idev = 0; idev < ndev; idev++) {
        cache->k_cache[idev] = std::vector<std::shared_ptr<Tensor>>(nlayer);
        cache->v_cache[idev] = std::vector<std::shared_ptr<Tensor>>(nlayer);

        auto dev_id = model->dev_ids[idev];
        RUN_INFINI(infinirtSetDevice(model->device, dev_id));

        for (size_t ilayer = 0; ilayer < nlayer; ilayer++) {
            // KV cache shape: [max_seq_len, num_kv_heads, head_dim]
            cache->k_cache[idev][ilayer] = Tensor::buffer(dt, {max_seq_len, nkvh, head_dim},
                                                          model->dev_resources[idev].memory_pool);
            cache->v_cache[idev][ilayer] = Tensor::buffer(dt, {max_seq_len, nkvh, head_dim},
                                                          model->dev_resources[idev].memory_pool);
        }
    }

    return cache;
}

__C void
dropQwen3MoECache(const struct Qwen3MoEModel *model,
                  struct Qwen3MoECache *cache) {
    auto ndev = model->dev_ids.size();
    auto nlayer = model->meta.num_hidden_layers;

    for (size_t idev = 0; idev < ndev; idev++) {
        for (size_t ilayer = 0; ilayer < nlayer; ilayer++) {
            cache->k_cache[idev][ilayer].reset();
            cache->v_cache[idev][ilayer].reset();
        }
    }

    delete cache;
}

