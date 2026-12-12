"""Evaluation protocol shared by every model in the distillation experiments.

Every model (teacher, base student, distilled students, later the pruned/quantized
MamayLM) is scored on the same fixed prompts with the same greedy decoding, and
every per-example score is kept so confidence intervals can be bootstrapped.
"""

from __future__ import annotations

import re
import time

import numpy as np
import pandas as pd
import torch
from ignite.metrics import RougeL
from tqdm.auto import tqdm

from scripts.evaluation import UnicodeWordTokenizer, _generate_batch, _prepare_batches

_DIGIT = re.compile(r"\d")


def chat_prompt(tokenizer, prompt, history=()):
    messages = [*history, {"role": "user", "content": prompt}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def mmlu_history(demos):
    history = []
    for demo in demos.to_dict("records"):
        history.append({"role": "user", "content": demo["prompt"]})
        history.append({"role": "assistant", "content": str(demo["answer"])})
    return history


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.inference_mode()
def generate_all(model, tokenizer, texts, max_new_tokens, batch_size, desc):
    """Greedy, batched, left-padded generation. Returns predictions and generated-token stats."""
    model.eval()
    encoded, indices = _prepare_batches(tokenizer, texts, batch_size, sort_by_length=True)
    predictions = [None] * len(texts)
    n_tokens, seconds = 0, 0.0
    with tqdm(total=len(texts), desc=desc, unit="sample", mininterval=1.0) as progress:
        for start in range(0, len(indices), batch_size):
            batch = indices[start : start + batch_size]
            _sync(model.device)
            began = time.perf_counter()
            outputs = _generate_batch(model, tokenizer, encoded, batch, max_new_tokens)
            _sync(model.device)
            seconds += time.perf_counter() - began
            for index, prediction in zip(batch, outputs):
                predictions[index] = prediction
                n_tokens += len(tokenizer(prediction, add_special_tokens=False)["input_ids"])
            progress.update(len(batch))
    return predictions, {"generated_tokens": n_tokens, "generation_seconds": seconds}


def rouge_l_per_example(predictions, references):
    """ROUGE-L F per example; their mean equals ignite's corpus RougeL (it averages per sample)."""
    word_tokenizer = UnicodeWordTokenizer()
    scores = []
    for prediction, reference in zip(predictions, references):
        metric = RougeL(alpha=0.5)
        metric.update(
            ([word_tokenizer.tokenize(prediction)], [[word_tokenizer.tokenize(reference)]])
        )
        scores.append(metric.compute()["Rouge-L-F"])
    return scores


def evaluate_xlsum(model, tokenizer, eval_df, max_new_tokens, batch_size):
    texts = [chat_prompt(tokenizer, prompt) for prompt in eval_df["prompt"]]
    predictions, stats = generate_all(
        model, tokenizer, texts, max_new_tokens, batch_size, "XL-Sum evaluation"
    )
    scores = rouge_l_per_example(predictions, eval_df["reference"].tolist())
    frame = pd.DataFrame(
        {
            "dataset": "xlsum",
            "index": eval_df["index"].values,
            "prediction": predictions,
            "reference": eval_df["reference"].values,
            "score": scores,
        }
    )
    return frame, stats


def evaluate_mmlu(model, tokenizer, eval_df, demos, max_new_tokens, batch_size):
    history = mmlu_history(demos)
    texts = [chat_prompt(tokenizer, prompt, history) for prompt in eval_df["prompt"]]
    predictions, stats = generate_all(
        model, tokenizer, texts, max_new_tokens, batch_size, "MMLU evaluation"
    )
    answers = eval_df["answer"].astype(str).tolist()
    strict = [prediction == answer for prediction, answer in zip(predictions, answers)]
    parsed = []
    for prediction, answer in zip(predictions, answers):
        digit = _DIGIT.search(prediction)
        parsed.append(digit is not None and digit.group() == answer)
    frame = pd.DataFrame(
        {
            "dataset": "mmlu",
            "index": eval_df["index"].values,
            "subject": eval_df["subject"].values,
            "prediction": predictions,
            "reference": answers,
            "score": np.asarray(strict, dtype=float),
            "score_parsed": np.asarray(parsed, dtype=float),
        }
    )
    return frame, stats


def bootstrap_ci(values, n_samples=1000, seed=0, level=0.95):
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n_samples, len(values)), replace=True).mean(axis=1)
    tail = (1 - level) / 2 * 100
    return float(np.percentile(means, tail)), float(np.percentile(means, 100 - tail))


def model_footprint(model):
    return {
        "params_m": sum(p.numel() for p in model.parameters()) / 1e6,
        "size_mb": model.get_memory_footprint() / 1_000_000,
    }


def evaluate_model(name, model, tokenizer, data, eval_cfg, seed):
    """Run the full protocol on one model. Returns (metrics row, predictions frame)."""
    device = model.device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    xlsum, xlsum_stats = evaluate_xlsum(
        model,
        tokenizer,
        data["eval_xlsum"],
        eval_cfg["xlsum_max_new_tokens"],
        eval_cfg["batch_size"],
    )
    mmlu, _ = evaluate_mmlu(
        model,
        tokenizer,
        data["eval_mmlu"],
        data["mmlu_demos"],
        eval_cfg["mmlu_max_new_tokens"],
        eval_cfg["batch_size"],
    )

    n_boot = eval_cfg["bootstrap_samples"]
    rouge_lo, rouge_hi = bootstrap_ci(xlsum["score"], n_boot, seed)
    mmlu_lo, mmlu_hi = bootstrap_ci(mmlu["score"], n_boot, seed)
    parsed_lo, parsed_hi = bootstrap_ci(mmlu["score_parsed"], n_boot, seed)

    row = {
        "model": name,
        **model_footprint(model),
        "rougeL": xlsum["score"].mean(),
        "rougeL_ci_low": rouge_lo,
        "rougeL_ci_high": rouge_hi,
        "mmlu_acc": mmlu["score"].mean(),
        "mmlu_ci_low": mmlu_lo,
        "mmlu_ci_high": mmlu_hi,
        "mmlu_acc_parsed": mmlu["score_parsed"].mean(),
        "mmlu_parsed_ci_low": parsed_lo,
        "mmlu_parsed_ci_high": parsed_hi,
        "gen_tokens_per_s": xlsum_stats["generated_tokens"]
        / max(xlsum_stats["generation_seconds"], 1e-9),
        "peak_vram_gb": (
            torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else None
        ),
        "n_xlsum": len(xlsum),
        "n_mmlu": len(mmlu),
        "batch_size": eval_cfg["batch_size"],
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else device.type,
        "timestamp": pd.Timestamp.now().isoformat(timespec="seconds"),
    }
    predictions = pd.concat([xlsum, mmlu], ignore_index=True)
    predictions.insert(0, "model", name)
    return row, predictions


def quick_score(model, tokenizer, data, eval_cfg):
    """Cheap score for the hyperparameter sweep (validation data only, no test data)."""
    xlsum, _ = evaluate_xlsum(
        model,
        tokenizer,
        data["sweep_xlsum"],
        eval_cfg["xlsum_max_new_tokens"],
        eval_cfg["batch_size"],
    )
    mmlu, _ = evaluate_mmlu(
        model,
        tokenizer,
        data["sweep_mmlu"],
        data["mmlu_demos"],
        eval_cfg["mmlu_max_new_tokens"],
        eval_cfg["batch_size"],
    )
    return {
        "val_rougeL": xlsum["score"].mean(),
        "val_mmlu_acc": mmlu["score"].mean(),
        "val_mmlu_acc_parsed": mmlu["score_parsed"].mean(),
    }


def upsert_csv(path, row, key="model"):
    """Replace the row with the same key (re-running an evaluation overwrites it)."""
    frame = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        old = old[old[key] != row[key]]
        frame = pd.concat([old, frame], ignore_index=True)
    frame.to_csv(path, index=False, encoding="utf-8")
    return frame
