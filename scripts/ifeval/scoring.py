"""IFEval strict/loose accuracy for INSAIT-Institute/ifeval_ukr.

The instruction checks are the official ones (vendored in this package). Two things
differ from running them on the English IFEval:

* `kwargs` read from the parquet file hold floats (3.0) and numpy arrays; they are
  turned into ints and lists before the checks see them.
* `change_case:english_capital` / `english_lowercase` also require langdetect to say
  "en". Every english_capital prompt in ifeval_ukr asks for English, but 10 of the 39
  english_lowercase prompts do not ("Напиши листа другу, використовуючи лише малі
  літери"), so a correct Ukrainian answer would always fail. For prompts that do not
  mention English, only the letter case is checked.

Metrics (Zhou et al. 2023): prompt-level = share of prompts with every instruction
followed; instruction-level = share of all instructions followed. "Loose" also accepts
the response with markdown asterisks or its first/last line removed.
"""

import json
import re
import sys

import numpy as np
import pandas as pd
from tqdm import tqdm

from scripts.evaluation import _generate_batch, _prepare_batches
from scripts.ifeval.instructions_registry import INSTRUCTION_DICT
from scripts.prompt_formation import ifeval_prompt_formation, prompt_chat_formation
from scripts.stats import bootstrap_ci, bootstrap_ratio_ci

_ASKS_ENGLISH = re.compile(r"англійськ", re.IGNORECASE)
_CASE_ONLY = {
    "change_case:english_capital": str.isupper,
    "change_case:english_lowercase": str.islower,
}


def _normalize_kwargs(kwargs):
    clean = {}
    for key, value in kwargs.items():
        if value is None:
            continue
        if isinstance(value, np.ndarray):
            value = value.tolist()
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        if value:  # the official harness drops falsy values as well
            clean[key] = value
    return clean


def follows(instruction_id, kwargs, prompt, response):
    """True if `response` follows one instruction (strict)."""
    if not response.strip():
        return False
    if instruction_id in _CASE_ONLY and not _ASKS_ENGLISH.search(prompt):
        return _CASE_ONLY[instruction_id](response)
    instruction = INSTRUCTION_DICT[instruction_id](instruction_id)
    instruction.build_description(**_normalize_kwargs(kwargs))
    args = instruction.get_instruction_args()
    if args and "prompt" in args:
        instruction.build_description(prompt=prompt)
    return bool(instruction.check_following(response))


def _loose_variants(response):
    lines = response.split("\n")
    variants = [
        response,
        "\n".join(lines[1:]).strip(),
        "\n".join(lines[:-1]).strip(),
        "\n".join(lines[1:-1]).strip(),
    ]
    return variants + [variant.replace("*", "") for variant in variants]


def score_response(prompt, instructions, response):
    """Strict and loose results for every instruction of one prompt.

    `instructions` is the list returned by `ifeval_prompt_formation`:
    [{"instruction": id, "kwargs": {...}}, ...].
    """
    strict, loose = [], []
    variants = _loose_variants(response)
    for item in instructions:
        instruction_id, kwargs = item["instruction"], item["kwargs"]
        strict.append(follows(instruction_id, kwargs, prompt, response))
        loose.append(any(follows(instruction_id, kwargs, prompt, variant) for variant in variants))
    return strict, loose


def score_responses(ifeval_df, responses):
    """Per-prompt table for already generated responses (aligned with ifeval_df rows)."""
    rows = []
    for (index, record), response in zip(ifeval_df.iterrows(), responses):
        prompt, instructions = ifeval_prompt_formation(record)
        strict, loose = score_response(prompt, instructions, response)
        rows.append(
            {
                "index": index,
                "key": record.get("key", index),
                "prompt": prompt,
                "response": response,
                "instruction_ids": json.dumps([i["instruction"] for i in instructions]),
                "strict": json.dumps(strict),
                "loose": json.dumps(loose),
                "n_instructions": len(instructions),
                "n_strict": sum(strict),
                "n_loose": sum(loose),
                "prompt_strict": all(strict),
                "prompt_loose": all(loose),
            }
        )
    return pd.DataFrame(rows)


def summarize(per_prompt, n_bootstrap=1000, seed=0):
    """Prompt- and instruction-level accuracy (strict and loose) with 95% bootstrap CIs."""
    summary = {"ifeval_n_prompts": len(per_prompt)}
    for mode in ("strict", "loose"):
        prompt_scores = per_prompt[f"prompt_{mode}"].astype(float)
        low, high = bootstrap_ci(prompt_scores, n_bootstrap, seed)
        summary[f"ifeval_prompt_{mode}"] = float(prompt_scores.mean())
        summary[f"ifeval_prompt_{mode}_ci_low"] = low
        summary[f"ifeval_prompt_{mode}_ci_high"] = high

        followed, total = per_prompt[f"n_{mode}"], per_prompt["n_instructions"]
        low, high = bootstrap_ratio_ci(followed, total, n_bootstrap, seed)
        summary[f"ifeval_inst_{mode}"] = float(followed.sum() / total.sum())
        summary[f"ifeval_inst_{mode}_ci_low"] = low
        summary[f"ifeval_inst_{mode}_ci_high"] = high
    return summary


def evaluate_ifeval(
    model,
    tokenizer,
    ifeval_df,
    max_new_tokens=1024,
    batch_size=8,
    exclude_index=(),
    n_bootstrap=1000,
    seed=0,
):
    """Generate greedy answers for ifeval_ukr prompts and score them.

    `exclude_index` drops prompts by dataframe index, e.g. the ones a quantization
    method used for calibration (see `scripts.data_prep.calibration_evaluation`);
    drop the same prompts for every model that is compared.
    Returns (summary dict, per-prompt DataFrame).
    """
    frame = ifeval_df.drop(index=list(exclude_index), errors="ignore")
    texts = [
        prompt_chat_formation(tokenizer, ifeval_prompt_formation(record)[0])
        for _, record in frame.iterrows()
    ]
    encoded, order = _prepare_batches(tokenizer, texts, batch_size, sort_by_length=True)
    responses = [None] * len(texts)
    for start in tqdm(
        range(0, len(order), batch_size),
        desc="IFEval",
        unit="batch",
        file=sys.__stderr__,
        mininterval=10,
    ):
        batch = order[start : start + batch_size]
        for index, response in zip(
            batch, _generate_batch(model, tokenizer, encoded, batch, max_new_tokens)
        ):
            responses[index] = response
    per_prompt = score_responses(frame, responses)
    return summarize(per_prompt, n_bootstrap, seed), per_prompt
