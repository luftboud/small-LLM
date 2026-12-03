import torch
import gc
from transformers import Gemma3ForConditionalGeneration

def get_quantization_layers(model, layer_names, decoder_path="model.layers"):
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