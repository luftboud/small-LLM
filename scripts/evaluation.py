import re
import string
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from ignite.metrics import RougeL
from tqdm.auto import tqdm

from scripts.prompt_formation import mmlu_prompt_formation
from scripts.stats import bootstrap_ci, bootstrap_ratio_ci


class UnicodeWordTokenizer:
    def tokenize(self, text):
        text = unicodedata.normalize("NFC", text).lower()
        text = text.replace("’", "'").replace("ʼ", "'")
        return re.findall(r"[^\W_]+(?:'[^\W_]+)*", text)


@torch.inference_mode()
def evaluate_mmlu(model, tokenizer, eval_df, demos, max_new_tokens=8):
    model.eval()

    history = []
    for demo in demos.to_dict("records"):
        prompt, answer = mmlu_prompt_formation(demo)
        history.extend(
            [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": str(answer)},
            ]
        )

    correct = 0
    progress = tqdm(
        eval_df.to_dict("records"), desc="MMLU evaluation", unit="sample", mininterval=1.0
    )

    for evaluated, row in enumerate(progress, start=1):
        prompt, answer = mmlu_prompt_formation(row)
        text = tokenizer.apply_chat_template(
            [*history, {"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = tokenizer(text, add_special_tokens=False, return_tensors="pt").to(model.device)

        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            return_dict_in_generate=False,
        )
        prompt_length = inputs["input_ids"].shape[1]
        prediction = tokenizer.decode(output[0, prompt_length:], skip_special_tokens=True).strip()

        correct += prediction == str(answer)
        progress.set_postfix(accuracy=f"{correct / evaluated:.4f}", refresh=False)

        if evaluated % 20 == 0 or evaluated == len(eval_df):
            tqdm.write(
                f"MMLU: evaluated {evaluated}/{len(eval_df)} samples | "
                f"accuracy: {correct / evaluated:.4f}"
            )

    return correct / len(eval_df)


@torch.inference_mode()
def _generate_batch(model, tokenizer, encoded, indices, max_new_tokens):
    padding_side = tokenizer.padding_side
    try:
        tokenizer.padding_side = "left"
        inputs = tokenizer.pad(
            [{key: values[index] for key, values in encoded.items()} for index in indices],
            padding=True,
            return_tensors="pt",
        )
    finally:
        tokenizer.padding_side = padding_side

    inputs = inputs.to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        num_beams=1,
        use_cache=True,
        pad_token_id=tokenizer.pad_token_id,
        return_dict_in_generate=False,
    )

    prompt_length = inputs["input_ids"].shape[1]
    predictions = tokenizer.batch_decode(outputs[:, prompt_length:], skip_special_tokens=True)
    return [prediction.strip() for prediction in predictions]


def _prepare_batches(tokenizer, texts, batch_size, sort_by_length):
    if not texts:
        raise ValueError("Evaluation data is empty.")
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    if tokenizer.pad_token_id is None:
        raise ValueError("Set tokenizer.pad_token before batched generation.")

    encoded = tokenizer(
        texts, add_special_tokens=False, padding=False, truncation=False, return_attention_mask=True
    )
    indices = list(range(len(texts)))
    if sort_by_length:
        indices.sort(key=lambda index: len(encoded["input_ids"][index]), reverse=True)
    return encoded, indices


@torch.inference_mode()
def evaluate_rouge(model, tokenizer, dataset, max_new_tokens=2048):
    model.eval()
    word_tokenizer = UnicodeWordTokenizer()
    rouge_l = RougeL(alpha=0.5)

    progress = tqdm(
        dataset, total=len(dataset), desc="XL-Sum evaluation", unit="sample", mininterval=1.0
    )

    for evaluated, record in enumerate(progress, start=1):
        inputs = tokenizer(record["text"], add_special_tokens=False, return_tensors="pt").to(
            model.device
        )

        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            return_dict_in_generate=False,
        )

        prompt_length = inputs["input_ids"].shape[1]
        prediction = tokenizer.decode(outputs[0, prompt_length:], skip_special_tokens=True).strip()

        pred_tokens = word_tokenizer.tokenize(prediction)
        ref_tokens = word_tokenizer.tokenize(record["reference"])
        rouge_l.update(([pred_tokens], [[ref_tokens]]))

        if evaluated % 20 == 0 or evaluated == len(dataset):
            tqdm.write(f"XL-Sum: evaluated {evaluated}/{len(dataset)} samples")

    return {"rougeL": rouge_l.compute()["Rouge-L-F"]}


@torch.inference_mode()
def evaluate_rouge_batch(
    model, tokenizer, dataset, max_new_tokens=2048, batch_size=4, sort_by_length=True
):
    model.eval()
    word_tokenizer = UnicodeWordTokenizer()
    rouge_l = RougeL(alpha=0.5)

    records = list(dataset)
    texts = [record["text"] for record in records]
    encoded, indices = _prepare_batches(tokenizer, texts, batch_size, sort_by_length)

    with tqdm(
        total=len(records), desc="XL-Sum evaluation", unit="sample", mininterval=1.0
    ) as progress:

        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start : start + batch_size]
            predictions = _generate_batch(model, tokenizer, encoded, batch_indices, max_new_tokens)

            for index, prediction in zip(batch_indices, predictions):
                pred_tokens = word_tokenizer.tokenize(prediction)
                ref_tokens = word_tokenizer.tokenize(records[index]["reference"])
                rouge_l.update(([pred_tokens], [[ref_tokens]]))

            progress.update(len(batch_indices))

    return {"rougeL": rouge_l.compute()["Rouge-L-F"]}


def _synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _timed_generate(model, inputs, pad_token_id, new_tokens):
    _synchronize(model.device)
    start = time.perf_counter()
    outputs = model.generate(
        **inputs,
        max_new_tokens=new_tokens,
        min_new_tokens=new_tokens,
        do_sample=False,
        num_beams=1,
        use_cache=True,
        pad_token_id=pad_token_id,
        return_dict_in_generate=False,
    )
    _synchronize(model.device)
    return time.perf_counter() - start, outputs.shape[1] - inputs["input_ids"].shape[1]


@torch.inference_mode()
def measure_latency(model, tokenizer, texts, new_tokens=128, warmup=3):
    """Single-request latency, as a user of the model would see it.

    `texts` are chat-formatted prompts (e.g. the "text" field of the first 50 rows of the
    fixed XL-Sum evaluation set). For every prompt, batch size 1, greedy:

    * TTFT: wall time of `generate(max_new_tokens=1)` = prefill + first token.
    * decode speed: exactly `new_tokens` tokens are generated (`min_new_tokens` stops
      an early EOS, so every model produces the same length), and
      tokens/s = (new_tokens - 1) / (total time - TTFT).

    Returns (summary dict, per-prompt DataFrame).
    """
    if not texts:
        raise ValueError("No prompts for the latency measurement.")
    if new_tokens < 2:
        raise ValueError("new_tokens must be at least 2.")
    model.eval()
    pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    encoded = [
        tokenizer(text, add_special_tokens=False, return_tensors="pt").to(model.device)
        for text in texts
    ]

    for inputs in encoded[:warmup]:
        _timed_generate(model, inputs, pad_token_id, 1)
        _timed_generate(model, inputs, pad_token_id, new_tokens)

    if model.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(model.device)

    rows = []
    for index, inputs in enumerate(encoded):
        ttft, _ = _timed_generate(model, inputs, pad_token_id, 1)
        total, generated = _timed_generate(model, inputs, pad_token_id, new_tokens)
        rows.append(
            {
                "prompt_index": index,
                "prompt_tokens": inputs["input_ids"].shape[1],
                "generated_tokens": generated,
                "ttft_ms": ttft * 1000,
                "total_ms": total * 1000,
                "decode_tokens_per_s": (generated - 1) / max(total - ttft, 1e-9),
            }
        )
    per_prompt = pd.DataFrame(rows)

    summary = {
        "latency_n_prompts": len(per_prompt),
        "latency_new_tokens": new_tokens,
        "ttft_ms_median": float(per_prompt["ttft_ms"].median()),
        "ttft_ms_p90": float(per_prompt["ttft_ms"].quantile(0.9)),
        "decode_tokens_per_s_median": float(per_prompt["decode_tokens_per_s"].median()),
        "single_request_tokens_per_s": float(
            per_prompt["generated_tokens"].sum() / (per_prompt["total_ms"].sum() / 1000)
        ),
    }
    if model.device.type == "cuda":
        summary["latency_peak_vram_mb"] = torch.cuda.max_memory_allocated(model.device) / 2**20
    return summary, per_prompt


def export_blind_eval(
    items,
    responses,
    items_path,
    key_path,
    criteria=("fluency", "correctness"),
    seed=0,
):
    """Write an anonymised table for blind human evaluation, and its key separately.

    `items` is a list of dicts with at least "source" and "prompt" (an optional
    "reference" is copied too); `responses` maps model name -> list of responses
    aligned with `items`. For every item the models get letters A, B, C, ... in a new
    random order, and the rows are sorted by item and letter, so neither the order nor
    the letter says which model wrote the answer. Raters fill the empty criterion
    columns (1-5) in `items_path`; `key_path` maps (item_id, letter) to the model and
    must not be shown to them.
    """
    models = list(responses)
    if not models:
        raise ValueError("No model responses to export.")
    for model_name in models:
        if len(responses[model_name]) != len(items):
            raise ValueError(
                f"{model_name}: {len(responses[model_name])} responses for {len(items)} items."
            )
    if len(models) > 26:
        raise ValueError("At most 26 models fit into the letters A-Z.")

    rng = np.random.default_rng(seed)
    item_order = rng.permutation(len(items))
    blind_rows, key_rows = [], []
    for item_number, item_index in enumerate(item_order, start=1):
        item = items[item_index]
        item_id = f"item_{item_number:03d}"
        for letter_index, model_index in enumerate(rng.permutation(len(models))):
            letter = string.ascii_uppercase[letter_index]
            model_name = models[model_index]
            blind_rows.append(
                {
                    "item_id": item_id,
                    "source": item["source"],
                    "prompt": item["prompt"],
                    "reference": item.get("reference", ""),
                    "letter": letter,
                    "response": responses[model_name][item_index],
                    **{criterion: "" for criterion in criteria},
                    "comment": "",
                }
            )
            key_rows.append(
                {
                    "item_id": item_id,
                    "letter": letter,
                    "model": model_name,
                    "item_index": int(item_index),
                }
            )

    blind, key = pd.DataFrame(blind_rows), pd.DataFrame(key_rows)
    for path, frame in ((items_path, blind), (key_path, key)):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
    return blind, key


def _merge_blind_key(scored, key, criteria):
    merged = scored.merge(key[["item_id", "letter", "model"]], on=["item_id", "letter"])
    if len(merged) != len(scored):
        raise ValueError("Some scored rows do not match the key (item_id, letter).")
    merged = merged.copy()
    for criterion in criteria:
        merged[criterion] = pd.to_numeric(merged[criterion], errors="coerce")
    if "source" not in merged:
        merged["source"] = "all"
    return merged


def _by_source(merged, by_source):
    """("all", every row) first, then one group per task (xlsum, ifeval) if asked."""
    groups = [("all", merged)]
    if by_source:
        groups += [(source, part) for source, part in merged.groupby("source", sort=True)]
    return groups


def aggregate_blind_eval(
    scored, key, criteria=("fluency", "correctness"), n_bootstrap=1000, seed=0, by_source=False
):
    """Mean score per model and criterion with 95% bootstrap CIs.

    `scored` is the filled-in table from `export_blind_eval` (several raters can be
    concatenated, e.g. with a "rater" column); `key` is its key file. The CI resamples whole
    prompts (`item_id`): the answers and raters of one prompt are not independent, so
    resampling single ratings would make the interval too narrow. With `by_source`, a
    `source` column holds "all" and then one row per task (xlsum, ifeval) for every model.
    """
    merged = _merge_blind_key(scored, key, criteria)
    rows = []
    for source, part in _by_source(merged, by_source):
        for model_name, group in part.groupby("model", sort=True):
            row = {"model": model_name, **({"source": source} if by_source else {})}
            for criterion in criteria:
                rated = group.dropna(subset=[criterion])
                per_item = rated.groupby("item_id")[criterion].agg(["sum", "count"])
                low, high = bootstrap_ratio_ci(
                    per_item["sum"], per_item["count"], n_bootstrap, seed
                )
                values = rated[criterion]
                row[f"{criterion}_mean"] = float(values.mean()) if len(values) else float("nan")
                row[f"{criterion}_ci_low"] = low
                row[f"{criterion}_ci_high"] = high
                row[f"{criterion}_n"] = len(values)
            rows.append(row)
    return pd.DataFrame(rows)


def compare_blind_eval(
    scored, key, baseline, criteria=("fluency", "correctness"), n_bootstrap=1000, seed=0
):
    """Every model against `baseline` on the same prompts: paired score difference.

    Per prompt, each model's score is the mean over raters; the difference to the baseline's
    answer on that prompt is averaged over prompts both have. The 95% CI resamples prompts
    (paired bootstrap), and `p_wilcoxon` is the two-sided Wilcoxon signed-rank test on the
    per-prompt differences. `better/tied/worse` count prompts where the model beat, matched or
    lost to the baseline. One row per model, criterion and task ("all", xlsum, ifeval).
    """
    from scipy.stats import wilcoxon

    merged = _merge_blind_key(scored, key, criteria)
    if baseline not in set(merged["model"]):
        raise ValueError(f"Baseline {baseline!r} is not among the rated models.")
    rows = []
    for source, part in _by_source(merged, by_source=True):
        for criterion in criteria:
            per_item = part.groupby(["item_id", "model"])[criterion].mean().unstack("model")
            for model_name in sorted(per_item.columns.drop(baseline)):
                diff = (per_item[model_name] - per_item[baseline]).dropna().to_numpy()
                low, high = bootstrap_ci(diff, n_bootstrap, seed)
                p_value = float("nan")
                if len(diff) and np.any(diff != 0):
                    p_value = float(wilcoxon(diff, zero_method="zsplit").pvalue)
                rows.append(
                    {
                        "model": model_name,
                        "baseline": baseline,
                        "source": source,
                        "criterion": criterion,
                        "diff_mean": float(diff.mean()) if len(diff) else float("nan"),
                        "diff_ci_low": low,
                        "diff_ci_high": high,
                        "p_wilcoxon": p_value,
                        "better": int((diff > 0).sum()),
                        "tied": int((diff == 0).sum()),
                        "worse": int((diff < 0).sum()),
                        "n_prompts": len(diff),
                    }
                )
    return pd.DataFrame(rows)


def krippendorff_alpha(ratings, level="ordinal"):
    """Krippendorff's alpha for a units x raters matrix (NaN = not rated).

    `level` is "ordinal" (the 1-5 scale is ordered but its steps need not be equal) or
    "interval". 1 is perfect agreement, 0 is agreement at chance level, below 0 is worse.
    """
    ratings = np.asarray(ratings, dtype=float)
    ratings = ratings[(~np.isnan(ratings)).sum(axis=1) >= 2]  # units rated by 2+ raters
    values = np.unique(ratings[~np.isnan(ratings)])
    if len(values) < 2:
        return float("nan")
    index = {value: i for i, value in enumerate(values)}
    coincidence = np.zeros((len(values), len(values)))
    for unit in ratings:
        unit = unit[~np.isnan(unit)]
        counts = np.bincount([index[v] for v in unit], minlength=len(values)).astype(float)
        coincidence += (np.outer(counts, counts) - np.diag(counts)) / (len(unit) - 1)
    totals = coincidence.sum(axis=1)
    n = totals.sum()
    if level == "interval":
        distance = np.subtract.outer(values, values) ** 2
    elif level == "ordinal":
        cumulative = np.cumsum(totals)
        distance = np.zeros_like(coincidence)
        for c in range(len(values)):
            for k in range(len(values)):
                low, high = min(c, k), max(c, k)
                between = cumulative[high] - (cumulative[low - 1] if low else 0)
                distance[c, k] = (between - (totals[c] + totals[k]) / 2) ** 2
    else:
        raise ValueError("level must be 'ordinal' or 'interval'.")
    observed = (coincidence * distance).sum() / n
    expected = (np.outer(totals, totals) * distance).sum() / (n * (n - 1))
    return float(1 - observed / expected) if expected else float("nan")


def blind_eval_agreement(scored, criteria=("fluency", "correctness"), rater="rater"):
    """How consistently raters scored the same answers, per criterion.

    Krippendorff's alpha (ordinal and interval) over answers rated by at least two raters,
    plus the share of rater pairs that gave the same score and scores at most 1 apart.
    """
    if rater not in scored or scored[rater].nunique() < 2:
        raise ValueError("Agreement needs a `rater` column with at least two raters.")
    rows = []
    for criterion in criteria:
        table = scored.assign(score=pd.to_numeric(scored[criterion], errors="coerce"))
        matrix = table.pivot_table(
            index=["item_id", "letter"], columns=rater, values="score", aggfunc="first"
        )
        shared = matrix[matrix.notna().sum(axis=1) >= 2]
        gaps = []
        for _, unit in shared.iterrows():
            unit = unit.dropna().to_numpy()
            gaps += [abs(a - b) for i, a in enumerate(unit) for b in unit[i + 1 :]]
        gaps = np.asarray(gaps)
        rows.append(
            {
                "criterion": criterion,
                "alpha_ordinal": krippendorff_alpha(shared, "ordinal"),
                "alpha_interval": krippendorff_alpha(shared, "interval"),
                "exact_agreement": float((gaps == 0).mean()) if len(gaps) else float("nan"),
                "within_one": float((gaps <= 1).mean()) if len(gaps) else float("nan"),
                "n_answers": len(shared),
                "n_raters": int(matrix.columns.size),
            }
        )
    return pd.DataFrame(rows)


def pareto_frontier(df, x, y, minimize_x=True):
    """Boolean mask of the models no other model beats on both axes.

    `y` is quality (higher is better). `x` is a cost to minimise (size, VRAM, TTFT) or,
    with minimize_x=False, a benefit to maximise (tokens/s). A model is dominated when
    another one is at least as good on both axes and strictly better on one.
    """
    xs = df[x].to_numpy(dtype=float)
    ys = df[y].to_numpy(dtype=float)
    if not minimize_x:
        xs = -xs
    on_frontier = np.ones(len(df), dtype=bool)
    for i in range(len(df)):
        no_worse = (xs <= xs[i]) & (ys >= ys[i])
        better = (xs < xs[i]) | (ys > ys[i])
        if np.any(no_worse & better):
            on_frontier[i] = False
    return pd.Series(on_frontier, index=df.index, name="on_pareto_frontier")


def plot_pareto(
    ax,
    df,
    x,
    y,
    label="model",
    minimize_x=True,
    y_ci=None,
    xlabel=None,
    ylabel=None,
):
    """Scatter of all models with the Pareto frontier drawn as a staircase.

    `y_ci` is an optional (low, high) pair of column names for error bars. The
    staircase is the edge of the region the frontier models dominate.
    """
    mask = pareto_frontier(df, x, y, minimize_x)
    if y_ci is not None:
        low, high = y_ci
        yerr = np.vstack([df[y] - df[low], df[high] - df[y]])
        ax.errorbar(df[x], df[y], yerr=yerr, fmt="none", ecolor="0.6", capsize=3, zorder=1)
    ax.scatter(df.loc[~mask, x], df.loc[~mask, y], color="0.55", zorder=2, label="dominated")
    ax.scatter(df.loc[mask, x], df.loc[mask, y], color="C3", zorder=3, label="Pareto frontier")

    frontier = df.loc[mask].sort_values(x)
    ax.step(
        frontier[x],
        frontier[y],
        where="post" if minimize_x else "pre",
        color="C3",
        linewidth=1.5,
        zorder=2,
    )
    for _, row in df.iterrows():
        ax.annotate(
            str(row[label]),
            (row[x], row[y]),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=8,
        )
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel or y)
    ax.legend(loc="best", fontsize=8)
    return mask
