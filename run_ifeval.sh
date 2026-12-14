#!/usr/bin/env bash
# IFEval для всіх 7 моделей по черзі. Запускати з кореня репо, з активованим venv, у tmux.
set -uo pipefail
mkdir -p logs results/evaluation
EXCL=results/evaluation/ifeval_calibration.csv
NB="jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3"

step() { echo; echo "===== $(date '+%F %T') $1"; }

#step "1/4 IFEval: gemma3-1b, kd, gkd (CLI)"
#python -m scripts.run_evaluation evaluate --metrics ifeval --batch-size 4 --exclude-ifeval "$EXCL" \
#   --models gemma3-1b=models/gemma-3-1b-it kd=models/gemma3-1b-kd-mamaylm gkd=models/gemma3-1b-gkd-mamaylm \
#   2>&1 | tee logs/ifeval_1b.log || echo "!!! крок 1 впав"

step "2/4 IFEval: mamaylm-4b (notebook 07)"
$NB notebooks/07-baseline-evaluation.ipynb 2>&1 | tee logs/ifeval_07.log || echo "!!! крок 2 впав"

step "3/4 IFEval: gptq + hqq (notebook 08)"
$NB notebooks/08-model-evaluation.ipynb 2>&1 | tee logs/ifeval_08.log || echo "!!! крок 3 впав"

step "4/4 IFEval: pruned"
python - <<'EOF' 2>&1 | tee logs/ifeval_pruned.log || echo "!!! крок 4 впав"
import torch, pandas as pd
from torch import nn
from transformers import (AttentionInterface, AttentionMaskInterface,
                          AutoTokenizer, Gemma3ForConditionalGeneration)
from scripts.run_evaluation import evaluate_model

def mapped_gqa(module, query, key, value, attention_mask, **kwargs):
    indices = module.query_to_kv.to(key.device)
    return AttentionInterface()["sdpa"](
        module, query, key.index_select(1, indices), value.index_select(1, indices),
        attention_mask, **kwargs)

AttentionInterface.register("mapped_gqa", mapped_gqa)
AttentionMaskInterface.register("mapped_gqa", AttentionMaskInterface()["sdpa"])

def configure_pruned_queries(model, resize=False):
    config = model.model.language_model.config
    config._attn_implementation = "mapped_gqa"
    width = len(config.query_to_kv) * config.head_dim
    for block in model.model.language_model.layers:
        attn = block.self_attn
        if resize:
            attn.q_proj = nn.Linear(config.hidden_size, width, bias=config.attention_bias)
            attn.o_proj = nn.Linear(width, config.hidden_size, bias=config.attention_bias)
        attn.num_key_value_groups = 1
        attn.register_buffer("query_to_kv", torch.tensor(
            config.query_to_kv, dtype=torch.long, device=attn.q_proj.weight.device))

class PrunableGemma3(Gemma3ForConditionalGeneration):
    def __init__(self, config):
        super().__init__(config)
        if getattr(config.text_config, "query_to_kv", None) is not None:
            configure_pruned_queries(self, resize=True)

d = "models/mamaylm-gemma3-4b-pruned"
model = PrunableGemma3.from_pretrained(d, dtype=torch.bfloat16, device_map={"": "cuda"}).eval()
model.generation_config.cache_implementation = None
tok = AutoTokenizer.from_pretrained(d, padding_side="left")
excl = pd.read_csv("results/evaluation/ifeval_calibration.csv")["index"].tolist()
row = evaluate_model(model, tok, "pruned-combined", metrics=("ifeval",),
                     exclude_ifeval=excl, batch_size=4, out_dir="results/evaluation")
print({k: v for k, v in row.items() if k.startswith("ifeval")})
EOF

step "DONE"
ls -la results/evaluation/ifeval_*.csv