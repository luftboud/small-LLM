# Experiment notebooks

Install the runtime and `dev` groups using `uv sync --locked`, or install `requirements.txt` and `requirements-dev.txt` together with `pip`. See the [quick start](../README.md#quick-start) and prepare the [datasets](../data/README.md).

From the repository root, activate `.venv` and run `jupyter notebook notebooks/`. Use the kernel from that environment. Quantization notebooks have setup cells for packages specific to their checkpoint format or GPU, such as HQQ, LLM Compressor, and bitsandbytes.

## MamayLM experiments

| Notebook | Purpose |
| --- | --- |
| [01-data-exploration.ipynb](01-data-exploration.ipynb) | Inspect Ukrainian datasets, splits, and prompt formats. |
| [06-quantization.ipynb](06-quantization.ipynb) | Build GPTQ and HQQ W4A16 checkpoints for MamayLM-4B. |
| [06-quantization-hqq.ipynb](06-quantization-hqq.ipynb) | Run the standalone HQQ experiment and save its checkpoint. |
| [07-baseline-evaluation.ipynb](07-baseline-evaluation.ipynb) | Evaluate the uncompressed MamayLM baseline on IFEval. |
| [07-distillation-mamaylm.ipynb](07-distillation-mamaylm.ipynb) | Inspect KD and GKD runs from MamayLM-4B to Gemma-3-1B-IT. Reads the saved distillation tables and includes inference cells. |
| [07-pruning.ipynb](07-pruning.ipynb) | Evaluate block and attention head pruning, combine selected removals, and try calibration through retraining. |
| [08-model-evaluation.ipynb](08-model-evaluation.ipynb) | Evaluate GPTQ and HQQ checkpoints on IFEval with calibration rows excluded. |
| [09-quantization-usage.ipynb](09-quantization-usage.ipynb) | Load the baseline and quantized checkpoints, try prompts, and compare reported sizes. |
| [10-distillation-pruned-mamaylm.ipynb](10-distillation-pruned-mamaylm.ipynb) | Apply logit KD from full MamayLM to the pruned MamayLM student. |
| [10-evaluation.ipynb](10-evaluation.ipynb) | Run and inspect the shared XL-Sum, MMLU, IFEval, and latency evaluation. |
| [10-prunning-quantization.ipynb](10-prunning-quantization.ipynb) | Quantize the pruned MamayLM checkpoint with GPTQ and save the result. |
| [11-prunning-kd-quantization.ipynb](11-prunning-kd-quantization.ipynb) | Quantize the pruned and distilled MamayLM checkpoint with GPTQ and evaluate the combined pipeline. |

For the three-stage pipeline, see pruning in `07-pruning`, distillation in `10-distillation-pruned-mamaylm`, and GPTQ in `11-prunning-kd-quantization`. The latter two notebooks use checkpoints from the Hub. See the [checkpoint map](../models/README.md), [distillation runbook](../docs/kd-mamaylm-runbook.md), and [saved results](../results/README.md).

## Early experiments used by the web demo

| Notebook | Purpose |
| --- | --- |
| [02-knowledge-distillation.ipynb](02-knowledge-distillation.ipynb) | Distill a BERT sentiment classifier into TinyBERT on SST-2. |
| [03-pruning-notebook.ipynb](03-pruning-notebook.ipynb) | Explore structured pruning of Gemma-3-270M-IT and save the pruned checkpoint. |
| [04-quantization-intro.ipynb](04-quantization-intro.ipynb) | Compare quantization methods on Gemma-3-270M-IT and export the baseline and HQQ checkpoints. |
| [05-generalised-knowledge-distillation.ipynb](05-generalised-knowledge-distillation.ipynb) | Distill Qwen2-1.5B-Instruct into Qwen2-0.5B-Instruct on Ukrainian XL-Sum. |
