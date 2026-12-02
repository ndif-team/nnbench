"""Tensor parallelism for compressed-tensors per-tensor FP8 Llama checkpoints on transformers 5.19.

Stock transformers 5.19 gives each FP8 `weight_scale` the placement of its module (colwise/rowwise),
whose 2-D shard of the checkpoint's 1-element scale raises IndexError in sharding_utils.py. The loader
shards a checkpoint tensor before the quantizer converts it and stores the result as this rank's local
shard, so the fix keeps the scale unsharded and expands it to the weight's local output rows.

Call `install()` on every rank before the load, pass
`quantization_config=CompressedTensorsConfig(use_optimized_inference=True)`, then `finalize(model)`.
"""
import torch

PROJ = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
SCALE_PLAN = {f"layers.*.{p}.weight_scale": "fp8_scale_local" for p in PROJ}


def install():
    from transformers import LlamaConfig
    from transformers.distributed import tensor_parallel as tp
    from transformers.integrations import compressed_tensors as ct

    tp.ALL_PARALLEL_STYLES["fp8_scale_local"] = tp.TensorParallelLayer()   # shard_param is a no-op
    try:   # nnsight refuses a TP plan holding a style it has no gather rule for; this one shards no module
        from nnsight.modeling.tp.fragments import SIDES
        SIDES["fp8_scale_local"] = {}
    except ImportError:
        pass
    LlamaConfig.base_model_tp_plan = {**LlamaConfig.base_model_tp_plan, **SCALE_PLAN}

    def convert(self, input_dict, model=None, full_layer_name=None, **kwargs):
        key, scale = next(iter(input_dict.items()))
        scale = scale[0] if isinstance(scale, list) else scale
        module = ct._get_fp8_linear(model, full_layer_name)
        if module is None:
            return {key: scale}
        weight = module.weight
        local_out = (weight._local_tensor if hasattr(weight, "_local_tensor") else weight).shape[0]
        scale = scale.to(torch.float32).reshape(1, -1)
        if scale.shape[1] != 1:
            raise NotImplementedError("channel-strategy scales must be sharded with the weight's rows")
        return {key: scale.expand(1, local_out).contiguous()}

    ct.ConvertFP8LinearScale.convert = convert


def finalize(model):
    """Remove compressed-tensors' first-forward decompression hook, which walks every module expecting
    a bound `forward` that TP's wrappers replaced; refuse if any module still needs decompressing."""
    from compressed_tensors.quantization.utils import is_module_quantized

    wrapped = [n for n, m in model.named_modules() if is_module_quantized(m)]
    if wrapped:
        raise RuntimeError(f"modules still wrapped by compressed-tensors: {wrapped[:5]}")
    model.hf_quantizer.compressor.remove_decompression_hook(model)
    return model
