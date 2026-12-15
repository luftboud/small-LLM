# Zero Cycles web demo

Local site for the Zero Cycles demo. The pages follow the Figma frames: home, method
cards, and a prompt screen. 

## Running the demo

[The server](server.py) uses the inference helpers in [`src/small_llm/demo.py`](../src/small_llm/demo.py). Install the [runtime environment](../README.md#quick-start), then run from the repository root and open [localhost:8000](http://127.0.0.1:8000).

```bash
source .venv/bin/activate
python app/server.py
```

## Checkpoints

Paths are relative to the repository root and come from the `demo` section of [`config/default.yaml`](../config/default.yaml).

The site serves pages and stored metrics before weights are installed. To generate answers for a tab, provide both local checkpoints listed below. The quantization tab also requires `hqq` in the server environment and uses the Gemma 270M notebook's `qmodel.pt` export.

| Tab | Baseline directory | Compressed directory | Notebook that saves the checkpoints |
| --- | --- | --- | --- |
| BERT | `models/bert-base-sst2-teacher` | `models/tiny-bert-best` | [BERT distillation](../notebooks/02-knowledge-distillation.ipynb) |
| Qwen | `models/qwen2-1.5b-teacher` | `models/gkd-qwen2-0.5b-xlsum` | [Qwen GKD](../notebooks/05-generalised-knowledge-distillation.ipynb) |
| Gemma pruning | `models/gemma-baseline` | `models/best_pruned_model` | [Baseline export](../notebooks/04-quantization-intro.ipynb) and [pruning](../notebooks/03-pruning-notebook.ipynb) |
| Gemma quantization | `models/gemma-baseline` | `models/gemma-hqq-xlsum` | [Quantization intro](../notebooks/04-quantization-intro.ipynb) |

The displayed metrics are read from [`results/demo_metrics.json`](../results/demo_metrics.json). For the MamayLM benchmark and combined pipelines, see the [evaluation results](../results/README.md).

## Blind human evaluation
The blind rating page is at http://127.0.0.1:8000/blind-evaluation, also linked from
the methods page. Evaluators see a task and anonymous answers, and rate fluency and
correctness from 1 to 5. No model weights are needed.

Click **Start evaluation** to get a random selection of saved answers. The default
configuration uses `mamaylm-4b`, `gptq-w4a16` and `pruned-combined`, with 15 XL-Sum
and 15 IFEval tasks per evaluator. Set `blind_evaluation.models`, `n_xlsum` and
`n_ifeval` in `config/default.yaml` to change these defaults. All selected models
must have matching task IDs and prompts in their `xlsum_<model>.csv` and
`ifeval_<model>.csv` files in `predictions_dir`. Available tasks are used when a
requested count exceeds the saved pool.

No model is loaded and no shell command is run by the page. The CLI exporter and
web page share the same anonymization function. Task selection is random for each
new session; letter assignments are shuffled separately for each task and fixed
within a saved pool. Shared task IDs and mappings allow scores from different
selections to be aggregated correctly.

Opening the page only checks for an existing session. Each browser gets a separate
evaluator cookie after clicking Start. Its selected tasks, order and ratings are
saved together and survive server restarts and prediction-file changes. A completed
evaluator can review, download their CSV or click **Start new evaluation** for a
fresh selection. Previous ratings are kept. Use another browser profile for another
evaluator sharing the same computer.

On the last task, **Зберегти результати** saves a completed copy in
`completed_dir` (default `results/blind-human-evaluation`) as `1.csv`, `2.csv`, etc.
The matching private keys are `1-key.csv`, `2-key.csv`, etc. Repeating the save,
downloading the results or saving edited ratings reuses that evaluation's number.
The browser download also has the short numbered filename. Incomplete evaluations
remain in the session storage below until all answers are rated.

Files are written under `sessions_dir` (default `results/evaluation/blind_web`):

- `POOL_ID/blind_eval.csv`: the full anonymous answer pool.
- `POOL_ID/blind_eval_key.csv`: the private model mapping, never sent to the browser.
- `POOL_ID/raters/rater_*.csv`: each evaluator's selection and ratings.

The pool ID identifies the source predictions, selected models and anonymization
seed. Changed inputs create a new pool for new sessions. Existing sessions keep
their original tasks. The previous `blind_r1` export and its ratings are untouched.

Aggregate raters from one pool with the existing command, replacing `POOL_ID`
with the generated folder name. Keep different pools separate:

```bash
python -m scripts.run_evaluation --out-dir results/evaluation/blind_web/POOL_ID blind-aggregate \
  --scores results/evaluation/blind_web/POOL_ID/raters/rater_*.csv \
  --baseline mamaylm-4b
```
