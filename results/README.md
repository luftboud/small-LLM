# Experiment results

Start with [`evaluation/metrics.csv`](evaluation/metrics.csv) for the shared comparison of the MamayLM baseline, the individual compression methods, the combined pipelines, and the Gemma-3-1B-IT variants.

| Path | What it contains |
| --- | --- |
| [`evaluation/metrics.csv`](evaluation/metrics.csv) | One row per model with ROUGE-L, MMLU, IFEval, footprint, latency, and available confidence intervals and settings. |
| [`evaluation/`](evaluation/) | Per-model XL-Sum, MMLU, IFEval, and latency records. [`eval_split_indices.csv`](evaluation/eval_split_indices.csv) identifies sampled rows and [`ifeval_calibration.csv`](evaluation/ifeval_calibration.csv) lists the IFEval exclusions. |
| [`distillation/`](distillation/) | Teacher and student compatibility checks, data split indices, sweeps, training logs, predictions, and scores for MamayLM-to-Gemma-3-1B distillation. |
| [`quantization/`](quantization/) | Earlier baseline, GPTQ, and HQQ comparisons with ROUGE-L and 5-shot MMLU accuracy. |
| [`demo_metrics.json`](demo_metrics.json) | Snapshot displayed by the local demo for its BERT, Qwen, and Gemma 270M pairs. |

The shared benchmark reports XL-Sum ROUGE-L on 500 articles and MMLU on 2,000 questions. IFEval uses 509 prompts after calibration exclusions. Exact MMLU scores the generated option index as written. Parsed MMLU extracts the first digit. Model size is the reported memory footprint in decimal MB. TTFT is time to the first generated token. Compare latency across runs with the same GPU and generation settings.

See [evaluation commands and metric definitions](../docs/evaluation.md), the [combined evaluation notebook](../notebooks/14-evaluation.ipynb), and the [distillation runbook](../docs/kd-mamaylm-runbook.md). Use `--out-dir` before the evaluation subcommand to save a new run separately from these committed tables.
