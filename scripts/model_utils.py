import torch
import gc
from pathlib import Path
from accelerate import init_empty_weights
from hqq.core.quantize import HQQLinear
from transformers import AutoConfig, Gemma3ForConditionalGeneration, GenerationConfig


def get_linear_layers(model, layer_names, decoder_path="model.layers"):
    decoder_blocks = model.get_submodule(decoder_path)
    selected_layers = {}

    for block_idx, block in enumerate(decoder_blocks):
        for layer_name in layer_names:
            layer = block.get_submodule(layer_name)
            full_name = f"{decoder_path}.{block_idx}.{layer_name}"
            selected_layers[full_name] = layer

    return selected_layers


def clear_memory():
    """
    Helper function to run garbage collection
    and release unused CUDA/MPS cached memory.
    """
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def model_size_mb(model):
    """
    Helper function to retrieve model size in MiB.
    """
    return model.get_memory_footprint() / 1_000_000


def load_baseline_model(model_id, revision,
                        dtype=torch.bfloat16, device_map={"": "cuda:0"}):
    model = Gemma3ForConditionalGeneration.from_pretrained(model_id, revision=revision,
                                                           dtype=dtype, device_map=device_map)

    return model.eval()


def save_hqq_checkpoint(model, tokenizer, save_dir):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    quantized_state = {name: layer.state_dict()
                       for name, layer in model.named_modules() if isinstance(layer, HQQLinear)}
    prefixes = tuple(name + "." for name in quantized_state)
    regular_state = {name: tensor for name, tensor in model.state_dict().items()
                     if not name.startswith(prefixes)}
    torch.save({"regular": regular_state, "hqq": quantized_state}, save_dir / "hqq_weights.pt")

    model.config.save_pretrained(save_dir)
    model.generation_config.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)


def load_hqq_checkpoint(save_dir, device="cuda:0", dtype=torch.bfloat16):
    save_dir = Path(save_dir)
    checkpoint = torch.load(save_dir / "hqq_weights.pt", map_location="cpu", weights_only=True)

    with init_empty_weights():
        model = Gemma3ForConditionalGeneration(AutoConfig.from_pretrained(save_dir))

    model.load_state_dict(checkpoint["regular"], strict=False, assign=True)

    for name, state in checkpoint["hqq"].items():
        layer = HQQLinear(None,  None, compute_dtype=dtype,
                          device=device, initialize=False)
        layer.load_state_dict(state)
        model.set_submodule(name, layer)

    model.tie_weights()
    model.generation_config = GenerationConfig.from_pretrained(save_dir)

    return model.to(device=device, dtype=dtype).eval()
