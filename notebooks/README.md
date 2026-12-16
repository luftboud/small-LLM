# Experiment notebooks

Install the runtime and `dev` groups using `uv sync --locked`, or run `python -m pip install -e . -r requirements.txt -r requirements-dev.txt` from the repository root. See the [quick start](../README.md#quick-start) and prepare the [datasets](../data/README.md).

From the repository root, activate `.venv` and run `jupyter notebook notebooks/`. Use the kernel from that environment. Quantization notebooks have setup cells for packages specific to their checkpoint format or GPU, such as HQQ, LLM Compressor, and bitsandbytes.

If you created `.venv` with `uv` and the selected notebook runs `%pip install`, install `pip` into that environment first with `uv pip install --python .venv/bin/python pip`. Use a separate GPU environment for notebooks whose setup cells upgrade pinned packages.

### Evaluation prerequisites

- Notebooks `08-baseline-evaluation`, `12-model-evaluation`, and `14-evaluation` use local checkpoints under `models/`. Use the [checkpoint map](../models/README.md) to download or build the variants you plan to score. These notebooks include cells configured for CUDA.
- Install `hqq` in the notebook kernel for HQQ loading or compression, and `compressed-tensors` for GPTQ checkpoint loading. The setup cells in `08-baseline-evaluation` and `12-model-evaluation` are commented examples. The baseline requires only the shared runtime environment.
- In `09-distillation-mamaylm`, the committed CSVs are sufficient for the results tables. The checkpoint download and generation cells need local KD/GKD checkpoints or both Hub IDs configured under `distillation.hub.repos` in [`config/default.yaml`](../config/default.yaml). Skip those cells to review the tables alone.
- Run the [batch IFEval script](../run_ifeval.sh) with `bash run_ifeval.sh` from the repository root after setting up the checkpoints, CUDA environment, and `python3` notebook kernel. It runs notebooks in place and writes result tables under `results/evaluation/`. Check `logs/ifeval_*.log` for individual failures.

## MamayLM experiments

| Notebook | Purpose |
| --- | --- |
| [01-data-exploration.ipynb](01-data-exploration.ipynb) | Inspect Ukrainian datasets, splits, and prompt formats. |
| [06-quantization.ipynb](06-quantization.ipynb) | Build GPTQ and HQQ W4A16 checkpoints for MamayLM-4B. |
| [07-quantization-hqq.ipynb](07-quantization-hqq.ipynb) | Run the standalone HQQ experiment and save its checkpoint. |
| [08-baseline-evaluation.ipynb](08-baseline-evaluation.ipynb) | Evaluate the uncompressed MamayLM baseline on IFEval. |
| [09-distillation-mamaylm.ipynb](09-distillation-mamaylm.ipynb) | Inspect KD and GKD runs from MamayLM-4B to Gemma-3-1B-IT. Reads the saved distillation tables and includes inference cells. |
| [10-distillation-pruned-mamaylm.ipynb](10-distillation-pruned-mamaylm.ipynb) | Apply logit KD from full MamayLM to the pruned MamayLM student. |
| [11-pruning.ipynb](11-pruning.ipynb) | Evaluate block and attention head pruning, combine selected removals, and try calibration through retraining. |
| [12-model-evaluation.ipynb](12-model-evaluation.ipynb) | Evaluate GPTQ and HQQ checkpoints on IFEval with calibration rows excluded. |
| [13-quantization-usage.ipynb](13-quantization-usage.ipynb) | Load the baseline and quantized checkpoints, try prompts, and compare reported sizes. |
| [14-evaluation.ipynb](14-evaluation.ipynb) | Run and inspect the shared XL-Sum, MMLU, IFEval, and latency evaluation. |
| [15-prunning-quantization.ipynb](15-prunning-quantization.ipynb) | Quantize the pruned MamayLM checkpoint with GPTQ and save the result. |
| [16-prunning-kd-quantization.ipynb](16-prunning-kd-quantization.ipynb) | Quantize the pruned and distilled MamayLM checkpoint with GPTQ and evaluate the combined pipeline. |

For the three-stage pipeline, see pruning in `11-pruning`, distillation in `10-distillation-pruned-mamaylm`, and GPTQ in `16-prunning-kd-quantization`. The latter two notebooks use checkpoints from the Hub. See the [checkpoint map](../models/README.md), [distillation runbook](../docs/kd-mamaylm-runbook.md), and [saved results](../results/README.md).

## Early experiments used by the web demo

| Notebook | Purpose |
| --- | --- |
| [02-knowledge-distillation.ipynb](02-knowledge-distillation.ipynb) | Distill a BERT sentiment classifier into TinyBERT on SST-2. |
| [03-pruning-notebook.ipynb](03-pruning-notebook.ipynb) | Explore structured pruning of Gemma-3-270M-IT and save the pruned checkpoint. |
| [04-quantization-intro.ipynb](04-quantization-intro.ipynb) | Compare quantization methods on Gemma-3-270M-IT and export the baseline and HQQ checkpoints. |
| [05-generalised-knowledge-distillation.ipynb](05-generalised-knowledge-distillation.ipynb) | Distill Qwen2-1.5B-Instruct into Qwen2-0.5B-Instruct on Ukrainian XL-Sum. |
