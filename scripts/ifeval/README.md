# IFEval-ukr scoring

The scorer generates greedy responses for [IFEval-ukr](https://huggingface.co/datasets/INSAIT-Institute/ifeval_ukr) and checks each constraint in the prompt. Prompt-level accuracy counts a prompt as correct when it passes every constraint. Instruction-level accuracy counts the fraction of individual constraints passed. Strict scoring uses the original response. Loose scoring also tries variants with Markdown asterisks or boundary lines removed. The aggregate includes 95% bootstrap confidence intervals.

## Running the benchmark

From the repository root after [setting up the environment and datasets](../../README.md#quick-start), use the same exclusions for every model in a comparison.

```bash
python -m scripts.run_evaluation --out-dir results/ifeval-rerun evaluate \
  --model INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0 --name mamaylm-4b \
  --metrics ifeval --exclude-ifeval results/evaluation/ifeval_calibration.csv
```

The [calibration CSV](../../results/evaluation/ifeval_calibration.csv) contains 32 source indices. The corresponding [saved benchmark](../../results/evaluation/metrics.csv) uses the remaining 509 prompts. The CLI writes aggregate scores to `metrics.csv` and per-prompt results to `ifeval_<model>.csv`.

To score a model already loaded in Python, use [`evaluate_ifeval`](scoring.py) and pass the indices with `exclude_index`.

```python
import pandas as pd

from scripts.data_prep import load_ifeval
from scripts.ifeval.scoring import evaluate_ifeval

excluded = pd.read_csv("results/evaluation/ifeval_calibration.csv")["index"].tolist()
summary, per_prompt = evaluate_ifeval(
    model, tokenizer, load_ifeval(), exclude_index=excluded
)
```

## Ukrainian adaptations

- For the English capitalization and lowercase check IDs, prompts that explicitly request English use the upstream language check. The other prompts are checked for letter case.
- Keyword arguments read from Parquet are normalized before checking. NumPy arrays become lists and integral floats become integers.
- Word counting handles Cyrillic through Unicode word characters. Sentence counting uses the English NLTK Punkt tokenizer, which can misread Ukrainian abbreviations. The tokenizer data is downloaded on the first sentence check if needed.

The instruction registry, checkers, and helpers are vendored from [lm-evaluation-harness 0.4.13](https://github.com/EleutherAI/lm-evaluation-harness/tree/v0.4.13/lm_eval/tasks/ifeval), based on [Google Research IFEval](https://github.com/google-research/google-research/tree/master/instruction_following_eval). The upstream license headers are retained. [`scoring.py`](scoring.py) handles local generation, Ukrainian-specific adaptations, and aggregation.
