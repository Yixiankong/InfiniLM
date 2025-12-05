import ctypes
from typing import List, Sequence

from tqdm import tqdm

from libinfinicore_infer import (
    Qwen3MoEModel,
    Qwen3MoEMetaCStruct,
    Qwen3MoECacheCStruct,
    DataType,
    DeviceType,
)

# Import InferTask and KVCache - these should be in the same directory
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from infer_task import InferTask, KVCache
except ImportError:
    # Define minimal versions if not available
    class KVCache:
        def __init__(self, model):
            self._cache = model.create_kv_cache()
            self._model = model

        def data(self):
            return self._cache

        def drop(self, model):
            model.drop_kv_cache(self._cache)

    class InferTask:
        def __init__(self, task_id, tokens, max_context_len, temperature, topk, topp, eos_token_ids):
            self.task_id = task_id
            self.tokens = list(tokens)
            self.max_context_len = max_context_len
            self.temperature = temperature
            self.topk = topk
            self.topp = topp
            self.eos_token_ids = eos_token_ids if isinstance(eos_token_ids, list) else [eos_token_ids]
            self.pos = 0
            self._kv_cache = None

        def bind_kvcache(self, kv_cache):
            self._kv_cache = kv_cache

        def kvcache(self):
            return self._kv_cache

        def next(self, token):
            self.pos += len(self.tokens)
            self.tokens = [token]

from ctypes import POINTER, c_float, c_int, c_uint, c_void_p, byref
import os
from pathlib import Path
import safetensors
import sys
import time
import json
import math
import torch
import transformers

torch.set_default_device("cpu")


class Qwen3MoEWeightsNaming:
    """Weight naming convention for Qwen3 MoE model."""

    def __init__(self):
        pass

    def input_embd(self):
        return "model.embed_tokens.weight"

    def output_norm(self):
        return "model.norm.weight"

    def output_embd(self):
        return "lm_head.weight"

    # Attention
    def input_layernorm(self, i):
        return f"model.layers.{i}.input_layernorm.weight"

    def q_norm(self, i):
        return f"model.layers.{i}.self_attn.q_norm.weight"

    def k_norm(self, i):
        return f"model.layers.{i}.self_attn.k_norm.weight"

    def q_proj(self, i):
        return f"model.layers.{i}.self_attn.q_proj.weight"

    def k_proj(self, i):
        return f"model.layers.{i}.self_attn.k_proj.weight"

    def v_proj(self, i):
        return f"model.layers.{i}.self_attn.v_proj.weight"

    def o_proj(self, i):
        return f"model.layers.{i}.self_attn.o_proj.weight"

    # MLP
    def post_attention_layernorm(self, i):
        return f"model.layers.{i}.post_attention_layernorm.weight"

    # MoE Gate
    def gate_weight(self, i):
        return f"model.layers.{i}.mlp.gate.weight"

    # Experts - Qwen3 MoE uses separate gate_proj, up_proj, down_proj
    def expert_gate_proj(self, i, e):
        return f"model.layers.{i}.mlp.experts.{e}.gate_proj.weight"

    def expert_up_proj(self, i, e):
        return f"model.layers.{i}.mlp.experts.{e}.up_proj.weight"

    def expert_down_proj(self, i, e):
        return f"model.layers.{i}.mlp.experts.{e}.down_proj.weight"


class Qwen3MoEMeta(Qwen3MoEMetaCStruct):
    def __init__(self, config, dtype=torch.bfloat16, max_tokens=None):
        if dtype == torch.float16:
            dt_ = DataType.INFINI_DTYPE_F16
        elif dtype == torch.bfloat16:
            dt_ = DataType.INFINI_DTYPE_BF16
        else:
            dt_ = DataType.INFINI_DTYPE_BF16

        # Handle eos_token_id which might be a list
        eos_token_id = config.get("eos_token_id", 151645)
        if isinstance(eos_token_id, list):
            eos_token_id = eos_token_id[0]

        super().__init__(
            # dtypes
            dt_logits=dt_,
            dt_norm=dt_,
            dt_weight=dt_,
            dt_gate=dt_,
            # sizes
            num_hidden_layers=config["num_hidden_layers"],
            hidden_size=config["hidden_size"],
            num_attention_heads=config["num_attention_heads"],
            num_key_value_heads=config.get("num_key_value_heads", config["num_attention_heads"]),
            head_dim=config.get("head_dim", config["hidden_size"] // config["num_attention_heads"]),
            intermediate_size=config.get("intermediate_size", 6144),
            moe_intermediate_size=config["moe_intermediate_size"],
            num_experts=config["num_experts"],
            num_experts_per_tok=config["num_experts_per_tok"],
            max_position_embeddings=(
                config["max_position_embeddings"] if max_tokens is None else max_tokens
            ),
            vocab_size=config["vocab_size"],
            # misc
            rms_norm_eps=config.get("rms_norm_eps", 1e-6),
            rope_theta=config.get("rope_theta", 10000000.0),
            bos_token_id=config.get("bos_token_id", 151643),
            eos_token_id=eos_token_id,
            norm_topk_prob=config.get("norm_topk_prob", True),
        )
        self.torch_dtype = dtype


def load_specific_tensor(model_dir, tensor_name):
    """
    Load a specific tensor from a sharded safetensors model using its index JSON.
    """
    index_file = os.path.join(model_dir, "model.safetensors.index.json")
    if not os.path.exists(index_file):
        # Try single file
        single_file = os.path.join(model_dir, "model.safetensors")
        if os.path.exists(single_file):
            with safetensors.safe_open(single_file, framework="pt", device="cpu") as f:
                return f.get_tensor(tensor_name)
        raise FileNotFoundError(f"Neither index file nor single safetensors found in {model_dir}")

    with open(index_file, "r") as f:
        index = json.load(f)

    weight_map = index["weight_map"]
    if tensor_name not in weight_map:
        raise KeyError(f"{tensor_name} not found in index")

    filename = weight_map[tensor_name]
    tensor_file = os.path.join(model_dir, filename)

    with safetensors.safe_open(tensor_file, framework="pt", device="cpu") as f:
        tensor = f.get_tensor(tensor_name)
    return tensor


def load_qwen3_moe_weights(
    meta: Qwen3MoEMeta,
    weights,
    model_path: str,
    ndev: int,
):
    model_instance = Qwen3MoEModel()
    weight_loader = model_instance.create_weight_loader()
    names = Qwen3MoEWeightsNaming()

    # Global weights
    input_embd = load_specific_tensor(model_path, names.input_embd()).to(meta.torch_dtype)
    weight_loader.contents.load_input_embd(weights, input_embd.data_ptr())
    del input_embd

    output_norm = load_specific_tensor(model_path, names.output_norm()).to(meta.torch_dtype)
    weight_loader.contents.load_output_norm(weights, output_norm.data_ptr())
    del output_norm

    output_embd = load_specific_tensor(model_path, names.output_embd()).to(meta.torch_dtype)
    weight_loader.contents.load_output_embd(weights, output_embd.data_ptr())
    del output_embd

    # Per-layer weights
    for i in tqdm(range(meta.num_hidden_layers), desc="Loading layers"):
        # Attention layer norm
        input_layernorm = load_specific_tensor(model_path, names.input_layernorm(i)).to(meta.torch_dtype)
        weight_loader.contents.load_input_layernorm(weights, input_layernorm.data_ptr(), i)
        del input_layernorm

        # Q/K norms
        q_norm = load_specific_tensor(model_path, names.q_norm(i)).to(meta.torch_dtype)
        weight_loader.contents.load_q_norm(weights, q_norm.data_ptr(), i)
        del q_norm

        k_norm = load_specific_tensor(model_path, names.k_norm(i)).to(meta.torch_dtype)
        weight_loader.contents.load_k_norm(weights, k_norm.data_ptr(), i)
        del k_norm

        # Q, K, V, O projections
        q_proj = load_specific_tensor(model_path, names.q_proj(i)).to(meta.torch_dtype)
        if ndev > 1:
            q_proj = q_proj.reshape(ndev, -1, q_proj.shape[-1]).permute(0, 1, 2).contiguous()
        weight_loader.contents.load_q_proj(weights, q_proj.data_ptr(), i)
        del q_proj

        k_proj = load_specific_tensor(model_path, names.k_proj(i)).to(meta.torch_dtype)
        if ndev > 1:
            k_proj = k_proj.reshape(ndev, -1, k_proj.shape[-1]).permute(0, 1, 2).contiguous()
        weight_loader.contents.load_k_proj(weights, k_proj.data_ptr(), i)
        del k_proj

        v_proj = load_specific_tensor(model_path, names.v_proj(i)).to(meta.torch_dtype)
        if ndev > 1:
            v_proj = v_proj.reshape(ndev, -1, v_proj.shape[-1]).permute(0, 1, 2).contiguous()
        weight_loader.contents.load_v_proj(weights, v_proj.data_ptr(), i)
        del v_proj

        o_proj = load_specific_tensor(model_path, names.o_proj(i)).to(meta.torch_dtype)
        if ndev > 1:
            o_proj = o_proj.reshape(o_proj.shape[0], ndev, -1).permute(1, 0, 2).contiguous()
        weight_loader.contents.load_o_proj(weights, o_proj.data_ptr(), i)
        del o_proj

        # Post attention layernorm
        post_attn_ln = load_specific_tensor(model_path, names.post_attention_layernorm(i)).to(meta.torch_dtype)
        weight_loader.contents.load_post_attention_layernorm(weights, post_attn_ln.data_ptr(), i)
        del post_attn_ln

        # MoE gate weight
        gate_weight = load_specific_tensor(model_path, names.gate_weight(i)).to(meta.torch_dtype)
        weight_loader.contents.load_gate_weight(weights, gate_weight.data_ptr(), i)
        del gate_weight

        # Load experts - each expert has separate gate_proj, up_proj, down_proj
        for e in range(meta.num_experts):
            gate_proj = load_specific_tensor(model_path, names.expert_gate_proj(i, e)).to(meta.torch_dtype)
            up_proj = load_specific_tensor(model_path, names.expert_up_proj(i, e)).to(meta.torch_dtype)
            down_proj = load_specific_tensor(model_path, names.expert_down_proj(i, e)).to(meta.torch_dtype)

            if ndev > 1:
                # Distribute along intermediate dimension (first dim for gate/up, last dim for down)
                # gate_proj: [intermediate, hidden] -> [ndev, intermediate/ndev, hidden]
                gate_proj = gate_proj.reshape(ndev, -1, gate_proj.shape[-1]).permute(0, 1, 2).contiguous()
                # up_proj: [intermediate, hidden] -> [ndev, intermediate/ndev, hidden]
                up_proj = up_proj.reshape(ndev, -1, up_proj.shape[-1]).permute(0, 1, 2).contiguous()
                # down_proj: [hidden, intermediate] -> [hidden, ndev, intermediate/ndev] -> [ndev, hidden, intermediate/ndev]
                down_proj = down_proj.reshape(down_proj.shape[0], ndev, -1).permute(1, 0, 2).contiguous()

            weight_loader.contents.load_expert(
                weights,
                gate_proj.data_ptr(),
                up_proj.data_ptr(),
                down_proj.data_ptr(),
                i,
                e,
            )

            del gate_proj
            del up_proj
            del down_proj


class Qwen3MoEBatchedTask:
    def __init__(self, tasks: List[InferTask]):
        self.tasks = tasks
        self.nreq = len(tasks)

        token_lists = [t.tokens for t in tasks]
        self.req_lens_list = [len(toks) for toks in token_lists]
        self.req_pos_list = [t.pos for t in tasks]
        self.kv_cache_ptrs = [t.kvcache().data() for t in tasks]
        self.temperaturas_list = [t.temperature for t in tasks]
        self.topks_list = [t.topk for t in tasks]
        self.topps_list = [t.topp for t in tasks]

        flat_tokens = [tok for toks in token_lists for tok in toks]
        self.ntok = len(flat_tokens)

        self.tokens = (c_uint * self.ntok)(*flat_tokens)
        self.req_lens = (c_uint * self.nreq)(*self.req_lens_list)
        self.req_pos = (c_uint * self.nreq)(*self.req_pos_list)
        self.kv_caches = (POINTER(Qwen3MoECacheCStruct) * self.nreq)(*self.kv_cache_ptrs)
        self.temperaturas = (c_float * self.nreq)(*self.temperaturas_list)
        self.topks = (c_uint * self.nreq)(*self.topks_list)
        self.topps = (c_float * self.nreq)(*self.topps_list)

    def input_args(self):
        return (
            self.tokens,
            self.ntok,
            self.req_lens,
            self.nreq,
            self.req_pos,
            self.kv_caches,
            self.temperaturas,
            self.topks,
            self.topps,
        )


class Qwen3MoEForCausalLM:
    def __init__(
        self, model_dir_path, device=DeviceType.DEVICE_TYPE_CPU, ndev=1, max_tokens=None
    ):
        with open(os.path.join(model_dir_path, "config.json"), "r") as f:
            config = json.load(f)
            self.config = config

        eos_token_id = self.config["eos_token_id"]
        self.eos_token_id = (
            [eos_token_id] if isinstance(eos_token_id, int) else eos_token_id
        )

        print(f"Loading model from: {model_dir_path}")

        if config["model_type"] in ["qwen3_moe", "qwen2_moe"]:
            self.meta = Qwen3MoEMeta(
                config, max_tokens=max_tokens, dtype=torch.bfloat16
            )
            self.tokenizer = transformers.AutoTokenizer.from_pretrained(model_dir_path)
        else:
            raise ValueError(f"Unsupported model architecture: {config['model_type']}")

        print(f"Creating model on {ndev} devices...")
        load_start_time = time.time()
        dev_ids = (c_int * ndev)(*[i for i in range(ndev)])

        self.model_instance = Qwen3MoEModel()
        weights = self.model_instance.create_weights(
            byref(self.meta),
            device,
            ndev,
            dev_ids,
        )

        # load_qwen3_moe_weights(self.meta, weights, model_dir_path, ndev)

        self.model_ptr = self.model_instance.create_model(
            byref(self.meta),
            weights,
        )
        load_end_time = time.time()
        print(f"Model loaded in {load_end_time - load_start_time:.3f}s")

    def max_context_len(self):
        return self.meta.max_position_embeddings

    def create_kv_cache(self):
        return self.model_instance.create_cache(self.model_ptr)

    def drop_kv_cache(self, kv_cache):
        self.model_instance.drop_cache(self.model_ptr, kv_cache)

    def batch_infer_one_round(self, tasks: List[InferTask]):
        output = (c_uint * len(tasks))()
        batch_inputs = Qwen3MoEBatchedTask(tasks)
        self.model_instance.infer_batch(
            self.model_ptr,
            *(batch_inputs.input_args()),
            output,
        )
        return list(output)

    def generate(self, input_content, max_steps, topp_=1.0, topk_=1, temperature_=1.0):
        input_content = self.tokenizer.apply_chat_template(
            conversation=[{"role": "user", "content": input_content}],
            add_generation_prompt=True,
            tokenize=False,
        )

        tokens = self.tokenizer.encode(input_content)
        infer_task = InferTask(
            0,
            tokens,
            self.max_context_len(),
            temperature_,
            topk_,
            topp_,
            self.eos_token_id,
        )
        infer_task.bind_kvcache(KVCache(self))
        print(input_content, end="", flush=True)
        steps = 0
        total_time = 0
        output_content = ""

        for step_i in range(max_steps):
            start_time = time.time()
            output_tokens = self.batch_infer_one_round([infer_task])
            end_time = time.time()
            steps += 1
            output_str = self.tokenizer.decode(output_tokens[0])
            output_content += output_str
            print(output_str, end="", flush=True)
            if output_tokens[0] in self.eos_token_id:
                break
            infer_task.next(output_tokens[0])

            if step_i > 0:
                total_time += end_time - start_time

        print("\n")
        if steps > 1:
            avg_time = total_time * 1000 / (steps - 1)
            print(f"Time per step: {avg_time:.3f}ms")

        infer_task._kv_cache.drop(self)
        return output_content, avg_time if steps > 1 else 0

    def destroy_model_instance(self):
        self.model_instance.destroy_model(self.model_ptr)
        print("Model destroyed")


def test():
    if len(sys.argv) < 3:
        print(
            "Usage: python qwen3_moe.py [--cpu | --nvidia | --cambricon | --ascend | --metax | --moore] <path/to/model_dir> [n_device]"
        )
        sys.exit(1)

    model_path = sys.argv[2]
    device_type = DeviceType.DEVICE_TYPE_CPU

    if sys.argv[1] == "--cpu":
        device_type = DeviceType.DEVICE_TYPE_CPU
    elif sys.argv[1] == "--nvidia":
        device_type = DeviceType.DEVICE_TYPE_NVIDIA
    elif sys.argv[1] == "--cambricon":
        device_type = DeviceType.DEVICE_TYPE_CAMBRICON
    elif sys.argv[1] == "--ascend":
        device_type = DeviceType.DEVICE_TYPE_ASCEND
    elif sys.argv[1] == "--metax":
        device_type = DeviceType.DEVICE_TYPE_METAX
    elif sys.argv[1] == "--moore":
        device_type = DeviceType.DEVICE_TYPE_MOORE
    elif sys.argv[1] == "--iluvatar":
        device_type = DeviceType.DEVICE_TYPE_ILUVATAR
    else:
        print(
            "Usage: python qwen3_moe.py [--cpu | --nvidia | --cambricon | --ascend | --metax | --moore] <path/to/model_dir> [n_device]"
        )
        sys.exit(1)

    ndev = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    model = Qwen3MoEForCausalLM(model_path, device_type, ndev, max_tokens=4096)
    model.generate("你好，请介绍一下你自己", 100)
    model.destroy_model_instance()


if __name__ == "__main__":
    test()

