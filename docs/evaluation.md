# Evaluating a model

Every model in the project (baseline MamayLM-4B, quantized, pruned, distilled) is scored with
one protocol, so the rows of `results/evaluation/metrics.csv` can be compared directly.
Everything runs through `scripts/run_evaluation.py`; the building blocks live in
`scripts/evaluation.py`, `src/ifeval/scoring.py` and `scripts/stats.py`.

## What is measured

| Metric (`--metrics`) | Data | Columns in `metrics.csv` | Per-example file |
|---|---|---|---|
| `xlsum` | 500 rows of XL-Sum `ukrainian/test` (seed 42) | `xlsum_rougeL` + 95% CI, `batched_tokens_per_s` | `xlsum_<name>.csv` |
| `mmlu` | 2000 rows of `mmlu_ukr` test, 5-shot (demos from `dev`, seed 42) | `mmlu_acc` (exact answer), `mmlu_acc_parsed` (first digit) + CIs | `mmlu_<name>.csv` |
| `ifeval` | 541 prompts by default, or 509 with the committed calibration exclusions | `ifeval_prompt_strict`, `ifeval_inst_strict` (+ `_loose`) + CIs | `ifeval_<name>.csv` |
| `latency` | first 50 rows of the XL-Sum set, batch size 1 | `ttft_ms_median`, `ttft_ms_p90`, `decode_tokens_per_s_median`, `single_request_tokens_per_s`, `latency_peak_vram_mb` | `latency_<name>.csv` |

Each row records `size_mb` from `model.get_memory_footprint()`, `device`, `evaluated_at`, and `settings_<metric>` for the metrics run. CUDA runs also record peak VRAM for generation metrics.

- **ROUGE-L**: greedy summary (max 256 new tokens), Unicode word tokens, F-measure with
  `alpha=0.5`, averaged over examples.
- **MMLU**: greedy, max 8 new tokens. `mmlu_acc` counts only an exact `"2"`-style answer
  (as in the quantization notebook); `mmlu_acc_parsed` takes the first digit of the answer.
- **IFEval**: greedy, max 1024 new tokens; the official instruction checks decide pass/fail.
  *Prompt-level* = share of prompts with every instruction followed; *instruction-level* =
  share of instructions followed across the evaluated prompts. Strict is the headline number. Ukrainian-specific
  details: [`src/ifeval/README.md`](../src/ifeval/README.md).
- **Latency**: per prompt, TTFT = wall time of `generate(max_new_tokens=1)` (prefill + first
  token); then exactly 128 tokens are generated (EOS is blocked, so every model produces the
  same length) and decode speed = 127 / (total − TTFT). Three warm-up prompts are not timed.
  Compare latency only between runs on the same GPU.
- **CIs**: 1000 bootstrap resamples of the examples, 95%.

The row indices of every subset go to `eval_split_indices.csv`.

## Setup

Use Python 3.12 or newer, excluding 3.14.1. Run this from the project root with a current lockfile:

```bash
uv sync --locked --no-dev
source .venv/bin/activate
hf download csebuetnlp/xlsum --repo-type dataset --revision refs/convert/parquet \
  --include "ukrainian/**" --local-dir data/raw/xlsum
```

For gated or private checkpoints, run `hf auth login` or export `HF_TOKEN` in the evaluation shell. For the `pip` setup, see the [root quick start](../README.md#quick-start). See the [notebook prerequisites](../notebooks/README.md#evaluation-prerequisites) for checkpoint-specific packages.

The CLI prepares XL-Sum, MMLU-ukr, and IFEval-ukr splits even when `--metrics` selects one metric. The two Ukrainian benchmarks are read from the Hugging Face Hub on first use. NLTK's
`punkt_tab` is downloaded automatically the first time IFEval counts sentences.

The CLI defaults to CUDA when available and CPU otherwise. Full runs are intended for a CUDA GPU. Set `EVAL_DEVICE=cpu` to force CPU execution.

## One model, all metrics

```bash
python -m scripts.run_evaluation --out-dir results/evaluation-rerun evaluate \
  --model INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0 --name mamaylm-4b \
  --exclude-ifeval results/evaluation/ifeval_calibration.csv
```

`--model` is a Hugging Face id or a local folder with a saved checkpoint
(`models/mamaylm-gemma3-4b-gptq-w4a16`, `models/gemma3-1b-kd-mamaylm`, ...). `--name` is the
row label in `metrics.csv`; rerunning with the same name replaces that row. Gemma 3 VLM
checkpoints such as MamayLM are loaded with `AutoModelForImageTextToText`, others with
`AutoModelForCausalLM`, in `--dtype bfloat16` by default.

See the [saved benchmark](../results/evaluation/metrics.csv) for recorded latency and the quick check below for a smaller run.

## One metric at a time

`--metrics` takes any subset; the other columns of the model's existing row are kept.

```bash
python -m scripts.run_evaluation evaluate --model <path> --name <name> --metrics xlsum
python -m scripts.run_evaluation evaluate --model <path> --name <name> --metrics mmlu
python -m scripts.run_evaluation evaluate --model <path> --name <name> --metrics ifeval
python -m scripts.run_evaluation evaluate --model <path> --name <name> --metrics latency
python -m scripts.run_evaluation evaluate --model <path> --name <name> --metrics ifeval latency
```

## Several models in one go

```bash
python -m scripts.run_evaluation --out-dir results/evaluation-rerun evaluate \
  --exclude-ifeval results/evaluation/ifeval_calibration.csv --models \
  mamaylm-4b=INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0 \
  gptq-w4a16=models/mamaylm-gemma3-4b-gptq-w4a16 \
  gemma3-1b=google/gemma-3-1b-it \
  kd=models/gemma3-1b-kd-mamaylm \
  gkd=models/gemma3-1b-gkd-mamaylm
```

Models are loaded one at a time and freed before the next. Use the [evaluation notebook](../notebooks/14-evaluation.ipynb) for HQQ and custom pruned checkpoints, which have their own loaders.

## From a notebook (model already in memory)

For a model that was just quantized or pruned and is not saved to disk:

```python
from scripts.run_evaluation import evaluate_model

row = evaluate_model(model, tokenizer, "hqq-w4a16")                       # all metrics
row = evaluate_model(model, tokenizer, "hqq-w4a16", metrics=("ifeval",))  # one metric
```

Options are the same as on the command line, as keyword arguments (`n_xlsum=500`,
`batch_size=8`, `ifeval_max_new_tokens=1024`, `out_dir=...`, ...).

## Options

| Option | Default | Meaning |
|---|---|---|
| `--n-xlsum` / `--n-mmlu` | 500 / 2000 | subset sizes (keep the defaults for reported numbers) |
| `--mmlu-shots` | 5 | in-context examples |
| `--n-latency` | 50 | prompts for TTFT and single-request speed |
| `--batch-size` | 8 | batched generation for XL-Sum, MMLU, IFEval; lower on out-of-memory |
| `--xlsum-max-new-tokens` / `--mmlu-max-new-tokens` / `--ifeval-max-new-tokens` | 256 / 8 / 1024 | generation limits |
| `--latency-new-tokens` | 128 | tokens generated per latency prompt |
| `--n-bootstrap` | 1000 | bootstrap resamples for CIs |
| `--exclude-ifeval` | — | CSV with an `index` column of ifeval_ukr rows to skip |
| `--out-dir` (before the command) | `results/evaluation` | where every table goes |

A quick check that everything runs, before a long job:

```bash
python -m scripts.run_evaluation --out-dir results/evaluation-smoke evaluate \
  --model INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0 --name smoke \
  --metrics xlsum mmlu latency --n-xlsum 8 --n-mmlu 16 --n-latency 3 \
  --xlsum-max-new-tokens 32 --latency-new-tokens 16
```

### IFEval and GPTQ calibration

GPTQ calibration in the quantization notebook samples prompts from IFEval-ukr. For the committed benchmark, pass `--exclude-ifeval results/evaluation/ifeval_calibration.csv` for every model. To evaluate another calibration run, save its source row indices and apply that file consistently.

  ```python
  calibration_records["ifeval"].index.to_frame(name="index").to_csv("ifeval_calibration_new.csv", index=False)
  ```
  ```bash
  python -m scripts.run_evaluation --out-dir results/evaluation-rerun evaluate \
    --model INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0 --name mamaylm-4b \
    --metrics ifeval --exclude-ifeval ifeval_calibration_new.csv
  ```

## After all models are scored

### Pareto frontier

```bash
python -m scripts.run_evaluation pareto --x size_mb --y xlsum_rougeL
python -m scripts.run_evaluation pareto --x size_mb --y ifeval_prompt_strict
python -m scripts.run_evaluation pareto --x ttft_ms_median --y mmlu_acc
python -m scripts.run_evaluation pareto --x single_request_tokens_per_s --y xlsum_rougeL --maximize-x
```

Each call writes `pareto_<y>_vs_<x>.png` (points with CIs, frontier as a staircase) and
`pareto_<y>_vs_<x>.csv` with an `on_pareto_frontier` column. A model is on the frontier when
no other model is at least as good on both axes and strictly better on one. In a notebook:
`scripts.evaluation.plot_pareto(ax, df, x, y, y_ci=(low, high))`.

### Blind human evaluation

Raters get [`blind-eval-rater-guide.md`](blind-eval-rater-guide.md) (in Ukrainian): how to run
the interface, its keys, and the 1–5 scale for both criteria with a description of every score.

1. Build the anonymised table from the saved predictions (nothing is regenerated, no GPU is
   needed; all models must have been scored on `xlsum` and `ifeval` with the same settings):
   ```bash
   python -m scripts.run_evaluation --out-dir results/evaluation blind-export --names mamaylm-4b gptq-w4a16 kd --n-xlsum 30 --n-ifeval 20
   ```
   This writes `blind_eval.csv` (one row per prompt and answer; answers are labelled A, B,
   C, ... in a new random order for every prompt) and `blind_eval_key.csv` (which letter is
   which model). **Do not open the key before scoring.** The prompts are drawn with a fixed
   seed, so the same `--n-xlsum`/`--n-ifeval` always give the same prompts.

   **Every `blind-export` overwrites both files in `--out-dir`.** Once raters have started,
   a new export would leave their scores without a key. Move each round into its own folder
   right after exporting, and use that folder from then on:
   ```bash
   mkdir -p results/evaluation/blind_round && mv results/evaluation/blind_eval.csv results/evaluation/blind_eval_key.csv results/evaluation/blind_round/
   ```
2. Each rater scores their own copy: `fluency` and `correctness` 1–5, optionally `comment`.
   The terminal interface shows one prompt with all its answers, saves after every score and
   resumes where the rater stopped when rerun with the same `--out`:
   ```bash
   python -m scripts.blind_eval_tui results/evaluation/blind_round/blind_eval.csv --out results/evaluation/blind_round/blind_eval_rater1.csv
   ```
   Keys: ↑/↓ pick an answer and criterion, ←/→ or 1–5 set the score (0 clears it), `w`/`s`
   scroll the text (`W`/`S`, PgUp/PgDn or space by a page), Enter/`n` next prompt, `p`
   previous, `c` comment, `q` quit. The letter keys also work on the Ukrainian layout.
   Filling `blind_eval.csv` copies in a spreadsheet works too; keep `item_id` and `letter`
   unchanged.
   - *fluency*: natural, grammatical Ukrainian;
   - *correctness*: does the answer do what the prompt asks (summary faithful to the article,
     instructions followed).
3. Aggregate. `--out-dir` is the folder with `blind_eval_key.csv`; the outputs go there too.
   `--baseline` is the model the others are compared with (default `mamaylm-4b`; when it was
   not rated, the pairwise table is skipped):
   ```bash
   python -m scripts.run_evaluation --out-dir results/evaluation/blind_round blind-aggregate --scores results/evaluation/blind_round/blind_eval_rater1.csv results/evaluation/blind_round/blind_eval_rater2.csv --baseline mamaylm-4b
   ```
   Raters' files are matched to the key by `item_id` and `letter`; each file name is the
   rater's id. Writes:
   - `human_eval.csv`: mean score per model, criterion and task (`source`: `all`, `xlsum`,
     `ifeval`) with 95% CI and the number of ratings. The CI resamples whole prompts, since
     the answers and raters of one prompt are not independent.
   - `human_eval_pairwise.csv`: every model against `--baseline` on the same prompts: mean
     per-prompt difference (raters averaged) with a paired-bootstrap 95% CI, the two-sided
     Wilcoxon signed-rank p-value, and how many prompts the model won, tied or lost. A CI
     that excludes 0 means the model is reliably better or worse.
   - `human_eval_agreement.csv` (two or more raters): Krippendorff's alpha (ordinal and
     interval; about 0.67 is the usual lowest acceptable value, 0.8 is good), and the share of
     rater pairs giving the same score or scores at most 1 apart. Low agreement means the
     means above should be read with care.

   Example for a separate round of the 1B models (5 + 5 prompts), kept in its own folder:
   ```bash
   python -m scripts.run_evaluation --out-dir results/evaluation blind-export --names gemma3-1b kd --n-xlsum 5 --n-ifeval 5
   ```
   ```bash
   mkdir -p results/evaluation/blind_1b && mv results/evaluation/blind_eval.csv results/evaluation/blind_eval_key.csv results/evaluation/blind_1b/
   ```
   ```bash
   python -m scripts.blind_eval_tui results/evaluation/blind_1b/blind_eval.csv --out results/evaluation/blind_1b/blind_eval_rater1.csv
   ```
   ```bash
   python -m scripts.run_evaluation --out-dir results/evaluation/blind_1b blind-aggregate --scores results/evaluation/blind_1b/blind_eval_rater1.csv --baseline gemma3-1b
   ```

## Output files (`results/evaluation/`)

| File | Contents |
|---|---|
| `metrics.csv` | one row per model, every metric with CIs, size, VRAM, settings |
| `eval_split_indices.csv` | source row indices of every evaluation subset |
| `xlsum_<name>.csv` | article prompt, reference, generated summary, ROUGE-L |
| `mmlu_<name>.csv` | subject, correct answer, model output, both scores |
| `ifeval_<name>.csv` | prompt, response, instruction ids, pass/fail per instruction |
| `latency_<name>.csv` | per prompt: prompt tokens, TTFT, total time, decode tokens/s |
| `pareto_<y>_vs_<x>.png/.csv` | Pareto plot and frontier membership |
| `blind_eval.csv`, `blind_eval_key.csv`, `human_eval*.csv` | human evaluation |
