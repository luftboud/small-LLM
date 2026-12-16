# app/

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

Local site for the Zero Cycles demo. The pages follow the Figma frames: home, method
cards, and a prompt screen. Distillation has BERT and Qwen tabs. Pruning and
quantization each have one Gemma tab.

```bash
source .venv/bin/activate
python app/server.py
```

Opens at http://127.0.0.1:8000. Stop it with `Ctrl+C`.

The site reads weights only from the directories in `config/default.yaml`:

| Role | BERT | Qwen | Gemma pruning | Gemma quantization |
|---|---|---|---|---|
| Base | `models/bert-base-sst2-teacher` | `models/qwen2-1.5b-teacher` | `models/gemma-baseline` | `models/gemma-baseline` |
| Compressed | `models/tiny-bert-best` | `models/gkd-qwen2-0.5b-xlsum` | `models/best_pruned_model` | `models/gemma-hqq-xlsum` |

Each directory needs a transformers `config.json` and a weight file. If a directory is
empty, Send explains that instead of printing a traceback. Loss, accuracy, ROUGE,
size, and parameter counts come from `results/demo_metrics.json` and do not
change with the prompt. Each row compares the base and compressed model saved
for that tab.
