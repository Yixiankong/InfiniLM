#include "qwen3_moe_impl.hpp"

#include "../../tensor.hpp"
#include "../../utils.hpp"
#include "../inference_context.hpp"
#include "infinicore_infer/models/qwen3_moe.h"

#include <random>
#include <thread>
#include <vector>
#include <cmath>
#include <algorithm>
#include <numeric>

// ========================== Device Resource Management ==========================

void createQwen3MoEDeviceResource(Qwen3MoEDeviceResource *rsrc, const Qwen3MoEMeta *meta,
                                   std::shared_ptr<Qwen3MoEDeviceWeights> weights,
                                   infiniDevice_t device, int idev,
                                   int ndev, int dev_id,
                                   infinicclComm_t comm) {
    RUN_INFINI(infinirtSetDevice(device, dev_id));
    RUN_INFINI(infinirtStreamSynchronize(weights->load_stream));
    infiniopHandle_t handle;
    infiniopCreateHandle(&handle);
    infinirtStream_t stream;
    infinirtStreamCreate(&stream);

    auto memory_pool = std::make_shared<MemoryPool>();

    *rsrc = Qwen3MoEDeviceResource{
        device,
        dev_id,
        handle,
        weights,
        stream,
        comm,
        memory_pool,
    };
    RUN_INFINI(infinirtDeviceSynchronize());
}

void releaseQwen3MoEDeviceResource(Qwen3MoEDeviceResource &res) {
    infinirtDeviceSynchronize();

    res.weights.reset();

    infiniopDestroyHandle(res.handle);
    res.handle = nullptr;
    infinirtStreamDestroy(res.stream);
    res.stream = nullptr;
    if (res.comm != nullptr) {
        infinicclCommDestroy(res.comm);
        res.comm = nullptr;
    }
}

// ========================== Core Inference ==========================

void inferQwen3MoEDeviceBatch(const Qwen3MoEMeta &meta, Qwen3MoEDeviceResource &rsrc,
                               uint32_t idev, uint32_t ndev,
                               const uint32_t *tokens, uint32_t ntok,
                               const uint32_t *req_lens, uint32_t nreq, const uint32_t *req_pos,
                               struct Qwen3MoECache **caches,
                               const float *temperature, const uint32_t *topk_sample, const float *topp,
                               uint32_t *output, void *last_logits) {

    auto dt_logits = meta.dt_logits;
    auto nlayer = meta.num_hidden_layers;
    size_t nh = meta.num_attention_heads / size_t(ndev);
    size_t nkvh = meta.num_key_value_heads / size_t(ndev);

    auto d = meta.hidden_size;
    auto head_dim = meta.head_dim;
    auto di_moe = meta.moe_intermediate_size / size_t(ndev);
    auto dvoc = meta.vocab_size;
    auto nexperts = meta.num_experts;
    auto topk = meta.num_experts_per_tok;

    auto stream = rsrc.stream;
    auto weights = rsrc.weights;

    // ========================== Allocate Buffers ==========================
    auto hidden_states = Tensor::buffer(dt_logits, {ntok, d}, rsrc.memory_pool);
    auto residual = Tensor::buffer(dt_logits, {ntok, d}, rsrc.memory_pool);

    // Attention buffers
    auto q_buf = Tensor::buffer(dt_logits, {ntok, nh * head_dim}, rsrc.memory_pool);
    auto k_buf = Tensor::buffer(dt_logits, {ntok, nkvh * head_dim}, rsrc.memory_pool);
    auto v_buf = Tensor::buffer(dt_logits, {ntok, nkvh * head_dim}, rsrc.memory_pool);
    auto o_buf = Tensor::buffer(dt_logits, {ntok, nh * head_dim}, rsrc.memory_pool);

    // MoE buffers
    auto moe_gate_buf = Tensor::buffer(dt_logits, {ntok, di_moe}, rsrc.memory_pool);
    auto moe_up_buf = Tensor::buffer(dt_logits, {ntok, di_moe}, rsrc.memory_pool);
    auto moe_down_buf = Tensor::buffer(dt_logits, {ntok, di_moe}, rsrc.memory_pool);
    auto router_states_sum = Tensor::buffer(dt_logits, {ntok, d}, rsrc.memory_pool);
    auto router_logits = Tensor::buffer(dt_logits, {ntok, nexperts}, rsrc.memory_pool);

    // TopK router outputs
    auto values_gpu = Tensor::buffer(INFINI_DTYPE_F32, {ntok * topk}, rsrc.memory_pool);
    auto indices_gpu = Tensor::buffer(INFINI_DTYPE_I32, {ntok * topk}, rsrc.memory_pool);
    std::vector<float> values_cpu(ntok * topk, 0.f);
    std::vector<int> indices_cpu(ntok * topk, 0);

    // Output buffers
    auto prob_buf = Tensor::buffer(dt_logits, {nreq, dvoc}, rsrc.memory_pool);
    auto result_buf = Tensor::buffer(INFINI_DTYPE_I64, {nreq}, rsrc.memory_pool);
    auto result_cpu = std::vector<int64_t>(nreq);

    // ========================== Prepare Inputs ==========================
    auto batch_pos_ids = std::vector<uint32_t>(ntok);
    size_t req_start = 0;
    for (uint32_t req = 0; req < nreq; req++) {
        for (uint32_t i = 0; i < req_lens[req]; i++) {
            batch_pos_ids[req_start + i] = req_pos[req] + i;
        }
        req_start += req_lens[req];
    }

    std::shared_ptr<Tensor> pos_ids_buf;
    if (rsrc.device == INFINI_DEVICE_CPU) {
        pos_ids_buf = Tensor::weight(batch_pos_ids.data(), INFINI_DTYPE_U32, {ntok});
    } else {
        pos_ids_buf = Tensor::buffer(INFINI_DTYPE_U32, {ntok}, rsrc.memory_pool);
        RUN_INFINI(infinirtMemcpyAsync(pos_ids_buf->data(), batch_pos_ids.data(), sizeof(uint32_t) * ntok,
                                       INFINIRT_MEMCPY_H2D, stream));
    }

    // Load token embeddings
    for (uint32_t i = 0; i < ntok; i++) {
        RUN_INFINI(infinirtMemcpyAsync(hidden_states->data(i * d),
                                       weights->w_in_embd->data(tokens[i] * d),
                                       dsize(dt_logits) * d, INFINIRT_MEMCPY_D2D, stream));
    }

    // ========================== Attention Pre-computation ==========================
    size_t max_qk_size = 0;
    size_t max_seq_len = 0;
    size_t max_total_len = 0;

    for (uint32_t req = 0; req < nreq; req++) {
        auto past_len = req_pos[req];
        auto seq_len = req_lens[req];
        auto total_len = past_len + seq_len;

        max_qk_size = std::max(max_qk_size, size_t(seq_len * total_len));
        max_seq_len = std::max(max_seq_len, size_t(seq_len));
        max_total_len = std::max(max_total_len, size_t(total_len));
    }

    auto full_k_buf = Tensor::buffer(dt_logits, {max_total_len, nh * head_dim}, rsrc.memory_pool);
    auto full_v_buf = Tensor::buffer(dt_logits, {max_total_len, nh * head_dim}, rsrc.memory_pool);
    auto attn_score_buf = Tensor::buffer(dt_logits, {nh, max_qk_size}, rsrc.memory_pool);
    auto attn_val_buf = Tensor::buffer(dt_logits, {nh, max_seq_len, head_dim}, rsrc.memory_pool);

    // ========================== Layer Loop ==========================
    for (uint32_t layer = 0; layer < nlayer; layer++) {
        // ==================== Self Attention ====================
        // 1. Input LayerNorm
        rmsnorm(residual, hidden_states, weights->w_layers[layer].input_layernorm, meta.rms_norm_eps);

        // 2. Q, K, V projections
        linear(q_buf, residual, weights->w_layers[layer].attn->q_proj->w, 1.0, 0.0, nullptr, nullptr);
        linear(k_buf, residual, weights->w_layers[layer].attn->k_proj->w, 1.0, 0.0, nullptr, nullptr);
        linear(v_buf, residual, weights->w_layers[layer].attn->v_proj->w, 1.0, 0.0, nullptr, nullptr);

        // 3. Q/K normalization (Qwen3 specific)
        auto q_view = q_buf->view({ntok, nh, head_dim});
        auto k_view = k_buf->view({ntok, nkvh, head_dim});
        for (size_t h = 0; h < nh; h++) {
            auto q_head = q_view->slice(1, h, 1)->view({ntok, head_dim});
            rmsnorm(q_head, q_head, weights->w_layers[layer].attn->q_norm, meta.rms_norm_eps);
        }
        for (size_t h = 0; h < nkvh; h++) {
            auto k_head = k_view->slice(1, h, 1)->view({ntok, head_dim});
            rmsnorm(k_head, k_head, weights->w_layers[layer].attn->k_norm, meta.rms_norm_eps);
        }

        // 4. RoPE
        rope_v2(q_view, q_view, pos_ids_buf, weights->sin_table, weights->cos_table);
        rope_v2(k_view, k_view, pos_ids_buf, weights->sin_table, weights->cos_table);

        // 5. Per-request attention
        size_t token_offset = 0;
        for (uint32_t req = 0; req < nreq; req++) {
            auto past_len = req_pos[req];
            auto seq_len = req_lens[req];
            auto total_len = past_len + seq_len;

            auto o_req = o_buf->slice({{0, token_offset, seq_len}})->view({seq_len, nh, head_dim});
            auto q_req = q_buf->slice({{0, token_offset, seq_len}});
            auto k_req = k_buf->slice({{0, token_offset, seq_len}});
            auto v_req = v_buf->slice({{0, token_offset, seq_len}});

            // Update KV cache
            rearrange(caches[req]->k_cache[idev][layer]->slice(0, past_len, seq_len),
                      k_req->view({seq_len, nkvh, head_dim}));
            rearrange(caches[req]->v_cache[idev][layer]->slice(0, past_len, seq_len),
                      v_req->view({seq_len, nkvh, head_dim}));

            // Get full K, V from cache
            auto full_k_req = caches[req]->k_cache[idev][layer]->slice(0, 0, total_len);
            auto full_v_req = caches[req]->v_cache[idev][layer]->slice(0, 0, total_len);

            // GQA: expand K, V if needed
            size_t n_rep = nh / nkvh;
            auto k_expanded = full_k_buf->slice(0, 0, total_len)->view({total_len, nh, head_dim});
            auto v_expanded = full_v_buf->slice(0, 0, total_len)->view({total_len, nh, head_dim});

            // Expand KV heads for GQA
            for (size_t h = 0; h < nh; h++) {
                size_t kv_h = h / n_rep;
                rearrange(k_expanded->slice(1, h, 1)->view({total_len, head_dim}),
                          full_k_req->slice(1, kv_h, 1)->view({total_len, head_dim}));
                rearrange(v_expanded->slice(1, h, 1)->view({total_len, head_dim}),
                          full_v_req->slice(1, kv_h, 1)->view({total_len, head_dim}));
            }

            // Self attention: Q @ K^T
            auto attn_score_req = attn_score_buf->slice(1, 0, seq_len * total_len)->view({nh, seq_len, total_len});
            linear(attn_score_req,
                   q_req->view({seq_len, nh, head_dim})->permute({1, 0, 2}),
                   k_expanded->permute({1, 2, 0}),
                   1.f / float(sqrt(head_dim)), 0.f, nullptr, nullptr);

            // Causal softmax
            causalSoftmax(attn_score_req, attn_score_req);

            // Attention @ V
            auto attn_val_req = attn_val_buf->slice(1, 0, seq_len)->view({nh, seq_len, head_dim});
            linear(attn_val_req, attn_score_req, v_expanded->permute({1, 0, 2}), 1.f, 0.f, nullptr, nullptr);

            // Rearrange attention output
            rearrange(o_req, attn_val_req->permute({1, 0, 2}));

            token_offset += seq_len;
        }

        // 6. Output projection + residual
        linear(hidden_states, o_buf, weights->w_layers[layer].attn->o_proj->w,
               1.0, 0.0, idev == 0 ? hidden_states : nullptr, nullptr);

        // All-reduce if distributed
        if (rsrc.comm != nullptr) {
            RUN_INFINI(infinicclAllReduce(
                hidden_states->data(), hidden_states->data(), ntok * d, dt_logits,
                INFINICCL_SUM, rsrc.comm, stream));
            RUN_INFINI(infinirtStreamSynchronize(stream));
        }

        // ==================== MoE MLP ====================
        // 1. Post-attention LayerNorm
        rmsnorm(residual, hidden_states, weights->w_layers[layer].post_attention_layernorm, meta.rms_norm_eps);

        // 2. Router: compute gate logits
        gemm(router_logits, residual, weights->w_layers[layer].gate->w, 1.0, 0.0);

        // 3. TopK routing with softmax + normalize (CPU fallback for Qwen3)
        // Copy router logits to CPU for TopK selection
        std::vector<float> router_logits_cpu(ntok * nexperts);
        RUN_INFINI(infinirtMemcpy(router_logits_cpu.data(), router_logits->data(),
                                  ntok * nexperts * dsize(dt_logits), INFINIRT_MEMCPY_D2H));

        // Process each token's router logits
        for (size_t itok = 0; itok < ntok; ++itok) {
            // Softmax
            float max_logit = -1e9f;
            for (size_t e = 0; e < nexperts; ++e) {
                float val;
                if (dt_logits == INFINI_DTYPE_F16) {
                    val = f16_to_f32(((uint16_t*)router_logits_cpu.data())[itok * nexperts + e]);
                } else if (dt_logits == INFINI_DTYPE_BF16) {
                    val = bf16_to_f32(((uint16_t*)router_logits_cpu.data())[itok * nexperts + e]);
                } else {
                    val = ((float*)router_logits_cpu.data())[itok * nexperts + e];
                }
                max_logit = std::max(max_logit, val);
            }

            std::vector<float> probs(nexperts);
            float sum_exp = 0.0f;
            for (size_t e = 0; e < nexperts; ++e) {
                float val;
                if (dt_logits == INFINI_DTYPE_F16) {
                    val = f16_to_f32(((uint16_t*)router_logits_cpu.data())[itok * nexperts + e]);
                } else if (dt_logits == INFINI_DTYPE_BF16) {
                    val = bf16_to_f32(((uint16_t*)router_logits_cpu.data())[itok * nexperts + e]);
                } else {
                    val = ((float*)router_logits_cpu.data())[itok * nexperts + e];
                }
                probs[e] = std::exp(val - max_logit);
                sum_exp += probs[e];
            }
            for (size_t e = 0; e < nexperts; ++e) {
                probs[e] /= sum_exp;
            }

            // TopK selection
            std::vector<size_t> indices(nexperts);
            std::iota(indices.begin(), indices.end(), 0);
            std::partial_sort(indices.begin(), indices.begin() + topk, indices.end(),
                              [&probs](size_t a, size_t b) { return probs[a] > probs[b]; });

            // Normalize topk probs if needed
            float topk_sum = 0.0f;
            for (size_t k = 0; k < topk; ++k) {
                topk_sum += probs[indices[k]];
            }

            for (size_t k = 0; k < topk; ++k) {
                indices_cpu[itok * topk + k] = static_cast<int>(indices[k]);
                if (meta.norm_topk_prob && topk_sum > 0.0f) {
                    values_cpu[itok * topk + k] = probs[indices[k]] / topk_sum;
                } else {
                    values_cpu[itok * topk + k] = probs[indices[k]];
                }
            }
        }

        // 4. MoE: process each token through selected experts
        // Note: No need to initialize router_states_sum to zero because
        // the first expert uses beta=0.0 with residual=nullptr, which overwrites the buffer
        for (size_t itok = 0; itok < ntok; ++itok) {
            auto hidden_states_i = residual->slice(0, itok, 1);
            auto router_states_sum_i = router_states_sum->slice(0, itok, 1);
            auto moe_gate_buf_i = moe_gate_buf->slice(0, itok, 1);
            auto moe_up_buf_i = moe_up_buf->slice(0, itok, 1);
            auto moe_down_buf_i = moe_down_buf->slice(0, itok, 1);

            // Process first expert: C = alpha * AB
            {
                int expert_idx = indices_cpu[itok * topk];
                float alpha = values_cpu[itok * topk];

                // Gate and up projections (separate)
                linear(moe_gate_buf_i, hidden_states_i,
                       weights->w_layers[layer].experts[expert_idx]->gate_proj,
                       1.0, 0.0, nullptr, nullptr);
                linear(moe_up_buf_i, hidden_states_i,
                       weights->w_layers[layer].experts[expert_idx]->up_proj,
                       1.0, 0.0, nullptr, nullptr);

                // Apply SiLU and multiply: swiglu(gate, up) -> down_buf
                swiglu(moe_down_buf_i, moe_up_buf_i, moe_gate_buf_i);

                // Down projection with alpha scaling
                linear(router_states_sum_i, moe_down_buf_i,
                       weights->w_layers[layer].experts[expert_idx]->down_proj,
                       alpha, 0.0, nullptr, nullptr);
            }

            // Process remaining experts: C = alpha * AB + C
            for (size_t k = 1; k < topk; ++k) {
                int expert_idx = indices_cpu[itok * topk + k];
                float alpha = values_cpu[itok * topk + k];

                // Gate and up projections (separate)
                linear(moe_gate_buf_i, hidden_states_i,
                       weights->w_layers[layer].experts[expert_idx]->gate_proj,
                       1.0, 0.0, nullptr, nullptr);
                linear(moe_up_buf_i, hidden_states_i,
                       weights->w_layers[layer].experts[expert_idx]->up_proj,
                       1.0, 0.0, nullptr, nullptr);

                // Apply SiLU and multiply: swiglu(gate, up) -> down_buf
                swiglu(moe_down_buf_i, moe_up_buf_i, moe_gate_buf_i);

                // Down projection with alpha scaling and accumulation
                linear(router_states_sum_i, moe_down_buf_i,
                       weights->w_layers[layer].experts[expert_idx]->down_proj,
                       alpha, 0.0, router_states_sum_i, nullptr);
            }
        }

        // 6. Residual connection
        add(hidden_states, router_states_sum, hidden_states);

        // All-reduce if distributed
        if (rsrc.comm != nullptr) {
            RUN_INFINI(infinicclAllReduce(
                hidden_states->data(), hidden_states->data(), ntok * d, dt_logits,
                INFINICCL_SUM, rsrc.comm, stream));
            RUN_INFINI(infinirtStreamSynchronize(stream));
        }
    }

    // ========================== Output ==========================
    if (idev == 0) {
        if (last_logits != nullptr) {
            rmsnorm(residual, hidden_states, weights->w_out_norm, meta.rms_norm_eps);
            auto last_logits_buf = Tensor::buffer(dt_logits, {ntok, dvoc}, rsrc.memory_pool);
            linear(last_logits_buf, residual, weights->w_out_embd, 1.0, 0.0, nullptr, nullptr);
            RUN_INFINI(infinirtStreamSynchronize(stream));
            RUN_INFINI(infinirtMemcpy(last_logits, last_logits_buf->data(),
                                      dsize(dt_logits) * ntok * dvoc, INFINIRT_MEMCPY_D2H));
        }
        if (output != nullptr) {
            size_t token_offset = 0;
            for (uint32_t req = 0; req < nreq; req++) {
                auto seq_len = req_lens[req];
                token_offset += seq_len;
                rmsnorm(residual->slice(0, req, 1),
                        hidden_states->slice(0, token_offset - 1, 1),
                        weights->w_out_norm,
                        meta.rms_norm_eps);
            }
            linear(prob_buf, residual->slice(0, 0, nreq), weights->w_out_embd, 1.0, 0.0, nullptr, nullptr);

            std::random_device _rd;
            std::mt19937 gen(_rd());
            token_offset = 0;
            for (uint32_t req = 0; req < nreq; req++) {
                auto seq_len = req_lens[req];
                float random_val = std::uniform_real_distribution<float>(0, 1)(gen);
                randomSample(result_buf->slice(0, req, 1)->view_as({}, {}),
                             prob_buf->slice(0, req, 1)->view_as({dvoc}, {1}),
                             random_val, topp[req], topk_sample[req], temperature[req]);
                token_offset += seq_len;
            }
            RUN_INFINI(infinirtStreamSynchronize(stream));
            RUN_INFINI(infinirtMemcpy(result_cpu.data(), result_buf->data(),
                                      sizeof(int64_t) * nreq, INFINIRT_MEMCPY_D2H));
            for (uint32_t req = 0; req < nreq; req++) {
                output[req] = uint32_t(result_cpu[req]);
            }
        }
    }
}

// ========================== API Implementation ==========================

__C void
inferBatchQwen3MoE(struct Qwen3MoEModel *model,
                   const uint32_t *tokens, uint32_t ntok,
                   const uint32_t *req_lens, uint32_t nreq, const uint32_t *req_pos,
                   struct Qwen3MoECache **kv_caches,
                   const float *temperature, const uint32_t *topk, const float *topp,
                   uint32_t *output) {
    model->req.tokens = tokens;
    model->req.ntok = ntok;
    model->req.req_lens = req_lens;
    model->req.nreq = nreq;
    model->req.req_pos = req_pos;
    model->req.kv_caches = kv_caches;
    model->req.output = output;
    model->req.logits = nullptr;
    model->req.temperature = temperature;
    model->req.topk = topk;
    model->req.topp = topp;

    for (size_t idev = 0; idev < model->dev_ids.size(); idev++) {
        std::unique_lock<std::mutex> lock(model->states[idev].mtx);
        model->states[idev].proceed = true;
        lock.unlock();
        model->states[idev].cv_start.notify_one();
    }
    for (size_t i = model->dev_ids.size(); i > 0; i--) {
        auto idev = i - 1;
        std::unique_lock<std::mutex> lock(model->states[idev].mtx);
        model->states[idev].cv_done.wait(lock, [&] { return !(model->states[idev].proceed); });
        lock.unlock();
    }
}

__C void
forwardBatchQwen3MoE(struct Qwen3MoEModel *model,
                     const uint32_t *tokens, uint32_t ntok,
                     const uint32_t *req_lens, uint32_t nreq, const uint32_t *req_pos,
                     struct Qwen3MoECache **kv_caches,
                     void *logits) {
    model->req.tokens = tokens;
    model->req.ntok = ntok;
    model->req.req_lens = req_lens;
    model->req.nreq = nreq;
    model->req.req_pos = req_pos;
    model->req.kv_caches = kv_caches;
    model->req.output = nullptr;
    model->req.logits = logits;
    model->req.temperature = nullptr;
    model->req.topk = nullptr;
    model->req.topp = nullptr;

    for (size_t idev = 0; idev < model->dev_ids.size(); idev++) {
        std::unique_lock<std::mutex> lock(model->states[idev].mtx);
        model->states[idev].proceed = true;
        lock.unlock();
        model->states[idev].cv_start.notify_one();
    }
    for (size_t i = model->dev_ids.size(); i > 0; i--) {
        auto idev = i - 1;
        std::unique_lock<std::mutex> lock(model->states[idev].mtx);
        model->states[idev].cv_done.wait(lock, [&] { return !(model->states[idev].proceed); });
        lock.unlock();
    }
}

// ========================== Device Thread ==========================

void launchQwen3MoEDevice(const Qwen3MoEMeta &meta, std::shared_ptr<Qwen3MoEDeviceWeights> weights,
                          Qwen3MoEDeviceResource *rsrc, Qwen3MoEInferState &state, Qwen3MoEInferRequest &req,
                          infiniDevice_t device, int idev, int ndev, int dev_id, infinicclComm_t comm) {
    // Create Device Resource
    createQwen3MoEDeviceResource(rsrc, &meta, weights, device, idev, ndev, dev_id, comm);

    CacheManager cache_manager(100);
    InferenceContext ctx(rsrc->handle, rsrc->memory_pool, &cache_manager, rsrc->stream);

    // Set the inference context for this thread
    setInferenceContext(&ctx);

    {
        std::unique_lock<std::mutex> lock(state.mtx);
        state.loaded = true;
        lock.unlock();
        state.cv_load.notify_one();
    }

    // Infer Loop
    while (true) {
        std::unique_lock<std::mutex> lock(state.mtx);
        state.cv_start.wait(lock, [&] { return state.proceed || state.exit_flag; });
        // quit if exit_flag is set
        if (state.exit_flag) {
            break;
        }

        inferQwen3MoEDeviceBatch(meta, *rsrc, idev, ndev, req.tokens, req.ntok,
                                  req.req_lens, req.nreq, req.req_pos, req.kv_caches,
                                  req.temperature, req.topk, req.topp, req.output, req.logits);

        state.proceed = false;
        lock.unlock();
        state.cv_done.notify_one();
    }

    // Clean-Up
    releaseQwen3MoEDeviceResource(*rsrc);
    setInferenceContext(nullptr);
}

// ========================== Model Constructor ==========================

Qwen3MoEModel::Qwen3MoEModel(const Qwen3MoEMeta *_meta, const Qwen3MoEWeights *weights) : meta(*_meta) {
    auto device_weights = weights->device_weights;
    int ndev = device_weights.size();
    device = device_weights[0]->device;
    dev_ids.resize(ndev);
    for (int i = 0; i < ndev; i++) {
        dev_ids[i] = device_weights[i]->dev_id;
    }
    dev_resources = std::vector<Qwen3MoEDeviceResource>(ndev);
    states = std::vector<Qwen3MoEInferState>(ndev);
    threads.resize(ndev);
    RUN_INFINI(infinirtInit());
    auto comms = std::vector<infinicclComm_t>(ndev, nullptr);
    if (ndev > 1) {
        RUN_INFINI(infinicclCommInitAll(device, comms.data(), ndev, dev_ids.data()));
    }
    for (int i = 0; i < ndev; i++) {
        threads[i] = std::thread(launchQwen3MoEDevice, std::cref(meta), device_weights[i],
                                  &dev_resources[i], std::ref(states[i]), std::ref(req),
                                  device, i, ndev, dev_ids[i], comms[i]);
    }
    for (int i = 0; i < ndev; i++) {
        std::unique_lock<std::mutex> lock(states[i].mtx);
        states[i].cv_load.wait(lock, [&] { return states[i].loaded; });
        lock.unlock();
    }
}

// ========================== C API ==========================

__C struct Qwen3MoEModel *
createQwen3MoEModel(const Qwen3MoEMeta *_meta,
                    const Qwen3MoEWeights *weights) {
    Qwen3MoEModel *model = new Qwen3MoEModel(_meta, weights);
    return model;
}

__C void
destroyQwen3MoEModel(struct Qwen3MoEModel *model) {
    auto ndev = model->dev_resources.size();

    for (size_t idev = 0; idev < ndev; idev++) {
        std::unique_lock<std::mutex> lock(model->states[idev].mtx);
        model->states[idev].exit_flag = true;
        lock.unlock();
        model->states[idev].cv_start.notify_one();
    }

    for (size_t idev = 0; idev < ndev; idev++) {
        model->threads[idev].join();
    }

    delete model;
}

