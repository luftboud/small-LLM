"""Gemma 3 attention for checkpoints with pruned query heads."""

import torch
from torch import nn
from transformers import AttentionInterface, AttentionMaskInterface, Gemma3ForConditionalGeneration


def mapped_gqa(module, query, key, value, attention_mask, **kwargs):
    # Keep the original KV heads in the cache and gather one per surviving query.
    indices = module.query_to_kv.to(key.device)
    return AttentionInterface()["sdpa"](
        module,
        query,
        key.index_select(1, indices),
        value.index_select(1, indices),
        attention_mask,
        **kwargs,
    )


def register_mapped_gqa():
    AttentionInterface.register("mapped_gqa", mapped_gqa)
    AttentionMaskInterface.register("mapped_gqa", AttentionMaskInterface()["sdpa"])


class PrunableGemma3(Gemma3ForConditionalGeneration):
    """Restore the narrowed projections and head mapping from 11-pruning.ipynb."""

    def __init__(self, config):
        super().__init__(config)
        decoder = self.model.language_model
        text_config = decoder.config
        head_map = text_config.query_to_kv
        width = len(head_map) * text_config.head_dim
        text_config._attn_implementation = "mapped_gqa"

        for layer in decoder.layers:
            attention = layer.self_attn
            attention.q_proj = nn.Linear(
                text_config.hidden_size, width, bias=text_config.attention_bias
            )
            attention.o_proj = nn.Linear(
                width, text_config.hidden_size, bias=text_config.attention_bias
            )
            attention.num_key_value_groups = 1
            attention.register_buffer(
                "query_to_kv",
                torch.tensor(head_map, dtype=torch.long, device=attention.q_proj.weight.device),
            )
