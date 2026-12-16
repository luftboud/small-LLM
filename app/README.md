# Zero Cycles web demo

Local site for the Zero Cycles demo. The pages follow the Figma frames: home, method
cards, and a prompt screen. 
The planned demo compares the original MamayLM-Gemma-3-4B-IT with four variants from the project. Each comparison uses the same Ukrainian prompt and shows the baseline and compressed model responses side by side.

The shared baseline is [MamayLM-Gemma-3-4B-IT-v1.0](https://huggingface.co/INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0). See the [checkpoint map](../models/README.md) for local paths and the [benchmark table](../results/evaluation/metrics.csv) for size, ROUGE-L, MMLU, IFEval, and latency.

## Running the existing server

The current backend serves the earlier BERT, Qwen, and Gemma 270M comparisons using the `demo` settings in [`config/default.yaml`](../config/default.yaml). To open it, install the [runtime environment](../README.md#quick-start) and run from the repository root.

```bash
source .venv/bin/activate
python app/server.py
```

Open [localhost:8000](http://127.0.0.1:8000).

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
