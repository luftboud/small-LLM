# IFEval checks for `INSAIT-Institute/ifeval_ukr`

`instructions.py`, `instructions_registry.py`, `instructions_util.py` and `utils.py` are the
official IFEval instruction checks, copied from
[EleutherAI lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)
0.4.13 (`lm_eval/tasks/ifeval/`, MIT). The checks themselves come from Google Research's
[`instruction_following_eval`](https://github.com/google-research/google-research/tree/master/instruction_following_eval)
(Apache 2.0, licence headers kept). They run locally on generated text; nothing is sent anywhere.

Changes to the copied files: import paths, black/isort formatting, and `punkt_tab` (NLTK) is
downloaded on the first sentence count instead of at import time.

`scoring.py` is ours: it reads the dataset rows, generates greedy answers and reports
prompt-level and instruction-level accuracy, strict and loose, with 95% bootstrap CIs.

## Adaptations for Ukrainian

- `change_case:english_lowercase` / `english_capital` also require `langdetect` to return
  `en`. All 25 `english_capital` prompts of ifeval_ukr ask for an English answer, but 10 of
  the 39 `english_lowercase` prompts do not ("Напиши листа другу, використовуючи лише малі
  літери"). For prompts that do not mention English, only the letter case is checked.
- Dataset `kwargs` hold floats (`3.0`) and numpy arrays; they are converted to ints and lists.
- Word counts use `\w+`, which handles Cyrillic. Sentence counts use NLTK's English Punkt
  model, which splits Ukrainian text on `.`, `!`, `?` reasonably but may miss abbreviations.

## Usage

```python
from scripts.data_prep import load_ifeval
from scripts.ifeval.scoring import evaluate_ifeval

summary, per_prompt = evaluate_ifeval(model, tokenizer, load_ifeval(), max_new_tokens=1024)
```

GPTQ calibration samples ifeval prompts by default. Either call
`prepare_calibration_data(..., include_ifeval=False)`, or pass the calibration prompts as
`exclude_index` for **every** compared model so all of them are scored on the same set.
