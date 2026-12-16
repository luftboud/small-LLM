# small-LLM · Compression of Ukrainian language models

Ukrainian Catholic University Artificial Intelligence course project. We compare how quantization, structured pruning, and knowledge distillation affect the size, inference speed, and Ukrainian-language performance of MamayLM-Gemma-3-4B-IT.

Browse our published checkpoints on [Hugging Face · small-mamay](https://huggingface.co/small-mamay).

## Approach

| Experiment | What we compare |
| --- | --- |
| Quantization | MamayLM-4B with 4-bit weights and 16-bit activations (GPTQ and HQQ) |
| Structured pruning | Removing transformer blocks and selected attention query heads from MamayLM-4B |
| Knowledge distillation | Training Gemma-3-1B-IT from MamayLM-4B with logit KD or generalized KD (GKD) |
| Combined compression | Pruned MamayLM with GPTQ, with and without an intermediate logit KD stage |

Ukrainian XL-Sum measures summarization, MMLU-ukr measures 5-shot multiple-choice accuracy, and IFEval-ukr measures instruction following. The evaluation also records model size and inference latency. See the [data card](data/README.md) and [evaluation guide](docs/evaluation.md) for the splits and protocol.

## Results

| Model | Size (MB) | XL-Sum ROUGE-L | MMLU exact | IFEval prompt strict |
| --- | ---: | ---: | ---: | ---: |
| MamayLM-4B | 8,600 | 0.1068 | 53.35% | 50.88% |
| GPTQ W4A16 | 3,837 | 0.1051 | 51.30% | 48.72% |
| HQQ W4A16 | 3,787 | 0.1017 | 50.10% | 49.71% |
| Pruned MamayLM | 7,871 | 0.0724 | 2.10% | 15.13% |
| Pruned + GPTQ | 3,649 | 0.0671 | 12.75% | 13.16% |
| Pruned + KD + GPTQ | 3,649 | 0.2215 | 25.25% | 13.95% |
| Gemma-3-1B-IT | 2,000 | 0.0835 | 31.95% | 30.45% |
| Gemma-3-1B-IT + logit KD | 2,000 | 0.1939 | 25.80% | 19.25% |
| Gemma-3-1B-IT + GKD | 2,000 | 0.1018 | 25.40% | 24.36% |

The results cover 500 XL-Sum articles, 2,000 MMLU questions, and 509 IFEval prompts after excluding 32 calibration rows. MMLU exact requires the generated answer to match the option index. See the [full results](results/evaluation/metrics.csv) for parsed MMLU, confidence intervals, latency, and VRAM.

GPTQ alone reduced MamayLM's reported size by about 55% and scored within 2.2 percentage points of the baseline on both MMLU exact and strict IFEval. Adding KD before quantizing the pruned model raised ROUGE-L from 0.0671 to 0.2215 and MMLU exact from 12.75% to 25.25%. The pruned and distilled variant scored below the uncompressed baseline on MMLU and IFEval.

## Quick start

From a checkout of the repository, use Python 3.12 or newer, excluding 3.14.1, which the pinned torchvision release excludes. The compression notebooks use CUDA for GPU runs.

For model loading, inference, and evaluation, install the runtime dependencies and activate the environment.

```bash
uv sync --locked --no-dev
source .venv/bin/activate
```

For notebooks, compression and distillation experiments, tests, and Git hooks, use `uv sync --locked` to include `dev`. CI installs only the `lint` group, which has Black, Flake8, and isort.

Install with `pip` if you are working from the requirements files or the lockfile needs to be regenerated.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e . -r requirements.txt
```

For the full development environment with `pip`, install both files in the same command with `python -m pip install -e . -r requirements.txt -r requirements-dev.txt`.

When changing dependencies, update `pyproject.toml` and the corresponding requirements file, then run `uv lock` and commit the regenerated `uv.lock`.

The evaluation and distillation scripts import `ignite.metrics` from the `pytorch-ignite` distribution pinned in `requirements.txt`. If an existing environment raises `ModuleNotFoundError: No module named 'ignite.metrics'`, use a fresh environment with those requirements.

For gated or private checkpoints, run `hf auth login` or export `HF_TOKEN` in the shell that runs evaluation. Download the Ukrainian XL-Sum Parquet files and run a small baseline evaluation into a separate output directory. The CLI also loads MMLU-ukr and IFEval-ukr from Hugging Face when it builds the evaluation splits.

```bash
hf download csebuetnlp/xlsum --repo-type dataset --revision refs/convert/parquet \
  --include 'ukrainian/**' --local-dir data/raw/xlsum

python -m scripts.run_evaluation --out-dir results/evaluation-smoke evaluate \
  --model INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0 --name mamaylm-4b \
  --metrics xlsum --n-xlsum 8 --xlsum-max-new-tokens 32
```

See the [notebook index](notebooks/README.md) for training dependencies and local checkpoint prerequisites, and the [checkpoint map](models/README.md) for model paths. The [local web demo](app/README.md) uses earlier BERT, Qwen, and Gemma 270M experiments.

## Repository structure

| Path | Contents |
| --- | --- |
| [`notebooks/`](notebooks/README.md) | Data exploration, compression experiments, and evaluation |
| [`src/ifeval/`](src/ifeval/) | Ukrainian IFEval scoring and instruction checks |
| [`src/small_llm/`](src/small_llm/) | Inference helpers used by the web demo |
| [`scripts/`](scripts/) | Distillation, shared data preparation, evaluation, and blind human scoring |
| [`config/default.yaml`](config/default.yaml) | Distillation settings and web demo checkpoint paths |
| [`data/`](data/README.md) | Dataset sources, splits, and local download instructions |
| [`models/`](models/README.md) | Checkpoint locations and loaders |
| [`results/`](results/README.md) | Benchmark scores, split indices, predictions, and training logs |
| [`app/`](app/README.md) | Zero Cycles web demo |
| [`tests/`](tests/) | Tests for scoring, distillation losses, the demo, and Git conventions |
| [`docs/`](docs/) | Runbooks, [proposal](docs/proposal/README.md), [poster](docs/poster/README.md), and [slides](docs/slides/README.md) |

## Team

| Member | Contribution | Responsibilities |
| --- | ---: | --- |
| [Iia Maharyta](https://github.com/luftboud) | 1/3 | Knowledge distillation, UI, CI |
| [Vladyslav Danylyshyn](https://github.com/D-VLAD1) | 1/3 | Pruning, repository |
| [Oksana Moskviak](https://github.com/okqsna) | 1/3 | Data exploration, quantization |

## Contributing

See [branch naming, pull requests, and local checks](docs/CONTRIBUTING.md).

## AI usage

The team used Cursor for CI and code review, and ChatGPT for code review, research, and documentation drafts. The team reviewed the changes and cross-checked technical references against the relevant documentation and tutorials.

## License and citation

Project code is [MIT licensed](LICENSE). Datasets and checkpoints follow their respective terms. See the [data card](data/README.md) and [checkpoint map](models/README.md). To cite this project, use [`CITATION.cff`](CITATION.cff).

The project started from the [UCU AI course template](https://github.com/ucu-ai-course/project-template).
