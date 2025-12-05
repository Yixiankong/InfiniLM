from .base import BaseModel, DataType, DeviceType, KVCacheCStruct, register_model
from ctypes import (
    c_size_t,
    c_uint,
    c_int,
    c_float,
    c_void_p,
    c_bool,
    POINTER,
    Structure,
    CFUNCTYPE,
)


class Qwen3MoEMetaCStruct(Structure):
    _fields_ = [
        ("dt_logits", DataType),
        ("dt_norm", DataType),
        ("dt_weight", DataType),
        ("dt_gate", DataType),
        ("num_hidden_layers", c_size_t),
        ("hidden_size", c_size_t),
        ("num_attention_heads", c_size_t),
        ("num_key_value_heads", c_size_t),
        ("head_dim", c_size_t),
        ("intermediate_size", c_size_t),
        ("moe_intermediate_size", c_size_t),
        ("num_experts", c_size_t),
        ("num_experts_per_tok", c_size_t),
        ("max_position_embeddings", c_size_t),
        ("vocab_size", c_size_t),
        ("rms_norm_eps", c_float),
        ("rope_theta", c_float),
        ("bos_token_id", c_uint),
        ("eos_token_id", c_uint),
        ("norm_topk_prob", c_bool),
    ]


class Qwen3MoEWeightsCStruct(Structure):
    pass


class Qwen3MoEModelCStruct(Structure):
    pass


class Qwen3MoECacheCStruct(Structure):
    pass


# Weight loading function types
load_global_fn = CFUNCTYPE(None, POINTER(Qwen3MoEWeightsCStruct), c_void_p)
load_layer_fn = CFUNCTYPE(None, POINTER(Qwen3MoEWeightsCStruct), c_void_p, c_size_t)
load_layer_linear_fn = CFUNCTYPE(
    None, POINTER(Qwen3MoEWeightsCStruct), c_void_p, c_size_t
)
load_layer_expert_fn = CFUNCTYPE(
    None,
    POINTER(Qwen3MoEWeightsCStruct),
    c_void_p,  # gate_weight_ptr
    c_void_p,  # up_weight_ptr
    c_void_p,  # down_weight_ptr
    c_size_t,  # layer_id
    c_size_t,  # expert_id
)


class Qwen3MoEWeightLoaderCStruct(Structure):
    _fields_ = [
        # Global
        ("load_input_embd", load_global_fn),
        ("load_output_norm", load_global_fn),
        ("load_output_embd", load_global_fn),
        # Attention
        ("load_input_layernorm", load_layer_fn),
        ("load_q_norm", load_layer_fn),
        ("load_k_norm", load_layer_fn),
        ("load_q_proj", load_layer_linear_fn),
        ("load_k_proj", load_layer_linear_fn),
        ("load_v_proj", load_layer_linear_fn),
        ("load_o_proj", load_layer_linear_fn),
        # MLP
        ("load_post_attention_layernorm", load_layer_fn),
        ("load_gate_weight", load_layer_fn),
        # Experts
        ("load_expert", load_layer_expert_fn),
    ]


@register_model
class Qwen3MoEModel(BaseModel):
    @classmethod
    def register_lib(cls, lib):
        """Register Qwen3MoE model functions with the library"""
        lib.createQwen3MoEWeightLoader.argtypes = []
        lib.createQwen3MoEWeightLoader.restype = POINTER(Qwen3MoEWeightLoaderCStruct)

        lib.createQwen3MoEWeights.argtypes = [
            POINTER(Qwen3MoEMetaCStruct),
            DeviceType,
            c_int,
            POINTER(c_int),
        ]
        lib.createQwen3MoEWeights.restype = POINTER(Qwen3MoEWeightsCStruct)

        lib.createQwen3MoEModel.argtypes = [
            POINTER(Qwen3MoEMetaCStruct),
            POINTER(Qwen3MoEWeightsCStruct),
        ]
        lib.createQwen3MoEModel.restype = POINTER(Qwen3MoEModelCStruct)

        lib.destroyQwen3MoEModel.argtypes = [POINTER(Qwen3MoEModelCStruct)]

        lib.createQwen3MoECache.argtypes = [POINTER(Qwen3MoEModelCStruct)]
        lib.createQwen3MoECache.restype = POINTER(Qwen3MoECacheCStruct)

        lib.dropQwen3MoECache.argtypes = [
            POINTER(Qwen3MoEModelCStruct),
            POINTER(Qwen3MoECacheCStruct),
        ]

        lib.inferBatchQwen3MoE.argtypes = [
            POINTER(Qwen3MoEModelCStruct),
            POINTER(c_uint),
            c_uint,
            POINTER(c_uint),
            c_uint,
            POINTER(c_uint),
            POINTER(POINTER(Qwen3MoECacheCStruct)),
            POINTER(c_float),
            POINTER(c_uint),
            POINTER(c_float),
            POINTER(c_uint),
        ]

        lib.forwardBatchQwen3MoE.argtypes = [
            POINTER(Qwen3MoEModelCStruct),
            POINTER(c_uint),
            c_uint,
            POINTER(c_uint),
            c_uint,
            POINTER(c_uint),
            POINTER(POINTER(Qwen3MoECacheCStruct)),
            c_void_p,
        ]

    def create_weight_loader(self):
        return self.lib.createQwen3MoEWeightLoader()

    def create_weights(self, meta, device_type, ndev, dev_ids):
        return self.lib.createQwen3MoEWeights(meta, device_type, ndev, dev_ids)

    def create_model(self, meta, weights):
        return self.lib.createQwen3MoEModel(meta, weights)

    def destroy_model(self, model):
        self.lib.destroyQwen3MoEModel(model)

    def create_cache(self, model):
        return self.lib.createQwen3MoECache(model)

    def drop_cache(self, model, cache):
        self.lib.dropQwen3MoECache(model, cache)

    def infer_batch(
        self,
        model,
        tokens,
        ntok,
        req_lens,
        nreq,
        req_pos,
        caches,
        temperature,
        topk,
        topp,
        output,
    ):
        self.lib.inferBatchQwen3MoE(
            model,
            tokens,
            ntok,
            req_lens,
            nreq,
            req_pos,
            caches,
            temperature,
            topk,
            topp,
            output,
        )

    def forward_batch(
        self,
        model,
        tokens,
        ntok,
        req_lens,
        nreq,
        req_pos,
        caches,
        logits,
    ):
        self.lib.forwardBatchQwen3MoE(
            model,
            tokens,
            ntok,
            req_lens,
            nreq,
            req_pos,
            caches,
            logits,
        )

