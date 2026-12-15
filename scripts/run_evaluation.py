"""One evaluation protocol for every compressed model (quantization, pruning, KD).

Command line (see docs/evaluation.md):

    python -m scripts.run_evaluation evaluate --model <path or hub id> --name <label>
    python -m scripts.run_evaluation evaluate --model ... --name ... --metrics ifeval latency
    python -m scripts.run_evaluation blind-export --names teacher gptq kd
    python -m scripts.run_evaluation blind-aggregate --scores rater1.csv rater2.csv
    python -m scripts.run_evaluation pareto --x size_mb --y xlsum_rougeL

From a notebook, for a model that is already in memory (e.g. just quantized):

    from scripts.run_evaluation import evaluate_model
    row = evaluate_model(model, tokenizer, "gptq-w4a16")

Every model is scored on the same fixed subsets (seeded, indices saved in
eval_split_indices.csv), and its row is upserted into metrics.csv.
"""

import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from ignite.metrics import RougeL
from tqdm.auto import tqdm

from scripts.data_prep import clean_xlsum, load_ifeval, load_mmlu, load_xlsum
from scripts.evaluation import (
    UnicodeWordTokenizer,
    _generate_batch,
    _prepare_batches,
    aggregate_blind_eval,
    blind_eval_agreement,
    compare_blind_eval,
    export_blind_eval,
    measure_latency,
    plot_pareto,
)
from scripts.ifeval.scoring import evaluate_ifeval
from scripts.prompt_formation import (
    mmlu_prompt_formation,
    prompt_chat_formation,
    xlsum_prompt_formation,
)
from scripts.stats import bootstrap_ci

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results" / "evaluation"
ALL_METRICS = ("xlsum", "mmlu", "ifeval", "latency")
SEED = 42

DEFAULTS = {
    "n_xlsum": 500,
    "n_mmlu": 2000,
    "mmlu_shots": 5,
    "n_latency": 50,
    "batch_size": 8,
    "xlsum_max_new_tokens": 256,
    "mmlu_max_new_tokens": 8,
    "ifeval_max_new_tokens": 1024,
    "latency_new_tokens": 128,
    "n_bootstrap": 1000,
}


def _sample(df, n):
    if n is None or n >= len(df):
        return df
    return df.sample(n=n, random_state=SEED).sort_index()


def evaluation_sets(n_xlsum=500, n_mmlu=2000, mmlu_shots=5, exclude_ifeval=None):
    """The fixed subsets every model is scored on (same seed => same rows)."""
    xlsum = _sample(clean_xlsum(load_xlsum(PROJECT_ROOT, "test")), n_xlsum)
    mmlu = _sample(load_mmlu("test"), n_mmlu)
    demos = load_mmlu("dev").sample(n=mmlu_shots, random_state=SEED)
    ifeval = load_ifeval()
    if exclude_ifeval:
        ifeval = ifeval.drop(index=list(exclude_ifeval), errors="ignore")
    return {"xlsum": xlsum, "mmlu": mmlu, "mmlu_demos": demos, "ifeval": ifeval}


def save_split_indices(sets, out_dir):
    rows = [
        {"split": name, "source_index": index}
        for name, frame in sets.items()
        for index in frame.index
    ]
    pd.DataFrame(rows).to_csv(Path(out_dir) / "eval_split_indices.csv", index=False)


def _generate(model, tokenizer, texts, batch_size, max_new_tokens, desc):
    encoded, order = _prepare_batches(tokenizer, texts, batch_size, sort_by_length=True)
    outputs = [None] * len(texts)
    start_time = time.perf_counter()
    for start in tqdm(range(0, len(order), batch_size), desc=desc, unit="batch"):
        batch = order[start : start + batch_size]
        for index, text in zip(
            batch, _generate_batch(model, tokenizer, encoded, batch, max_new_tokens)
        ):
            outputs[index] = text
    return outputs, time.perf_counter() - start_time


def score_xlsum(model, tokenizer, xlsum, batch_size, max_new_tokens, n_bootstrap):
    prompts = [xlsum_prompt_formation(record) for _, record in xlsum.iterrows()]
    texts = [prompt_chat_formation(tokenizer, prompt) for prompt, _ in prompts]
    predictions, seconds = _generate(model, tokenizer, texts, batch_size, max_new_tokens, "XL-Sum")

    words = UnicodeWordTokenizer()
    scores = []
    for (_, reference), prediction in zip(prompts, predictions):
        metric = RougeL(alpha=0.5)  # per example; their mean equals the corpus value
        metric.update(([words.tokenize(prediction)], [[words.tokenize(reference)]]))
        scores.append(metric.compute()["Rouge-L-F"])

    low, high = bootstrap_ci(scores, n_bootstrap)
    generated = sum(len(tokenizer(p, add_special_tokens=False)["input_ids"]) for p in predictions)
    summary = {
        "xlsum_rougeL": float(np.mean(scores)),
        "xlsum_rougeL_ci_low": low,
        "xlsum_rougeL_ci_high": high,
        "xlsum_n": len(scores),
        "batched_tokens_per_s": generated / seconds,
    }
    table = pd.DataFrame(
        {
            "source_index": xlsum.index,
            "prompt": [prompt for prompt, _ in prompts],
            "reference": [reference for _, reference in prompts],
            "prediction": predictions,
            "rougeL": scores,
        }
    )
    return summary, table


def _mmlu_history(demos):
    history = []
    for demo in demos.to_dict("records"):
        prompt, answer = mmlu_prompt_formation(demo)
        history += [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": str(answer)},
        ]
    return history


def score_mmlu(model, tokenizer, mmlu, demos, batch_size, max_new_tokens, n_bootstrap):
    history = _mmlu_history(demos)
    prompts = [mmlu_prompt_formation(record) for record in mmlu.to_dict("records")]
    texts = [
        tokenizer.apply_chat_template(
            [*history, {"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for prompt, _ in prompts
    ]
    predictions, _ = _generate(model, tokenizer, texts, batch_size, max_new_tokens, "MMLU")

    answers = [str(answer) for _, answer in prompts]
    strict = [float(p == a) for p, a in zip(predictions, answers)]
    parsed = []
    for prediction, answer in zip(predictions, answers):
        digit = re.search(r"\d", prediction)
        parsed.append(float(digit is not None and digit.group() == answer))

    summary = {"mmlu_n": len(strict)}
    for name, values in (("mmlu_acc", strict), ("mmlu_acc_parsed", parsed)):
        low, high = bootstrap_ci(values, n_bootstrap)
        summary.update({name: float(np.mean(values)), f"{name}_ci_low": low})
        summary[f"{name}_ci_high"] = high
    table = pd.DataFrame(
        {
            "source_index": mmlu.index,
            "subject": mmlu["subject"].to_numpy() if "subject" in mmlu else "",
            "answer": answers,
            "prediction": predictions,
            "correct": strict,
            "correct_parsed": parsed,
        }
    )
    return summary, table


def upsert_row(path, row, key="model"):
    path = Path(path)
    frame = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if len(frame) and key in frame:
        frame = frame[frame[key] != row[key]]
    frame = pd.concat([frame, pd.DataFrame([row])], ignore_index=True)
    frame.to_csv(path, index=False)
    return frame


def evaluate_model(
    model,
    tokenizer,
    name,
    metrics=ALL_METRICS,
    out_dir=RESULTS_DIR,
    sets=None,
    exclude_ifeval=None,
    **settings,
):
    """Run the chosen metrics on one model and upsert its row into metrics.csv.

    `metrics` is any subset of ("xlsum", "mmlu", "ifeval", "latency"); a rerun with a
    subset keeps the other columns of the model's existing row. Per-example tables go
    to `<out_dir>/<metric>_<name>.csv`.
    """
    options = {**DEFAULTS, **settings}
    unknown = set(metrics) - set(ALL_METRICS)
    if unknown:
        raise ValueError(f"Unknown metrics: {sorted(unknown)}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if sets is None:
        sets = evaluation_sets(
            options["n_xlsum"], options["n_mmlu"], options["mmlu_shots"], exclude_ifeval
        )
    save_split_indices(sets, out_dir)

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    metrics_path = out_dir / "metrics.csv"
    previous = pd.read_csv(metrics_path) if metrics_path.exists() else pd.DataFrame()
    row = {}
    if len(previous) and "model" in previous and (previous["model"] == name).any():
        row = previous[previous["model"] == name].iloc[0].dropna().to_dict()
    row.update(
        {
            "model": name,
            "size_mb": model.get_memory_footprint() / 1e6,
            "evaluated_at": time.strftime("%Y-%m-%d %H:%M"),
            "device": str(model.device),
        }
    )
    if model.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(model.device)

    if "xlsum" in metrics:
        summary, table = score_xlsum(
            model,
            tokenizer,
            sets["xlsum"],
            options["batch_size"],
            options["xlsum_max_new_tokens"],
            options["n_bootstrap"],
        )
        row.update(summary)
        table.to_csv(out_dir / f"xlsum_{name}.csv", index=False)
    if "mmlu" in metrics:
        summary, table = score_mmlu(
            model,
            tokenizer,
            sets["mmlu"],
            sets["mmlu_demos"],
            options["batch_size"],
            options["mmlu_max_new_tokens"],
            options["n_bootstrap"],
        )
        row.update(summary)
        table.to_csv(out_dir / f"mmlu_{name}.csv", index=False)
    if "ifeval" in metrics:
        summary, table = evaluate_ifeval(
            model,
            tokenizer,
            sets["ifeval"],
            max_new_tokens=options["ifeval_max_new_tokens"],
            batch_size=options["batch_size"],
            n_bootstrap=options["n_bootstrap"],
        )
        row.update(summary)
        table.to_csv(out_dir / f"ifeval_{name}.csv", index=False)
    if model.device.type == "cuda" and set(metrics) - {"latency"}:
        row["peak_vram_mb"] = torch.cuda.max_memory_allocated(model.device) / 2**20
    if "latency" in metrics:
        texts = [
            prompt_chat_formation(tokenizer, xlsum_prompt_formation(record)[0])
            for _, record in sets["xlsum"].head(options["n_latency"]).iterrows()
        ]
        summary, table = measure_latency(
            model, tokenizer, texts, new_tokens=options["latency_new_tokens"]
        )
        row.update(summary)
        table.to_csv(out_dir / f"latency_{name}.csv", index=False)

    for metric in metrics:  # settings of the run that produced each metric
        row[f"settings_{metric}"] = json.dumps(options)
    upsert_row(metrics_path, row)
    return row


def load_model(model_id, dtype="bfloat16"):
    """Load a causal LM or a Gemma 3 VLM (MamayLM) with its tokenizer."""
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
    )

    device = os.environ.get("EVAL_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    config = AutoConfig.from_pretrained(model_id)
    is_vlm = any("ConditionalGeneration" in arch for arch in config.architectures or [])
    model_class = AutoModelForImageTextToText if is_vlm else AutoModelForCausalLM
    model = model_class.from_pretrained(
        model_id, dtype=getattr(torch, dtype), device_map={"": device}
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    return model, tokenizer


def blind_export(names, out_dir=RESULTS_DIR, n_xlsum=30, n_ifeval=20, seed=SEED):
    """Anonymised table for raters, built from the saved predictions (no generation)."""
    out_dir = Path(out_dir)
    xlsum = {name: pd.read_csv(out_dir / f"xlsum_{name}.csv") for name in names}
    ifeval = {name: pd.read_csv(out_dir / f"ifeval_{name}.csv") for name in names}
    first = names[0]
    for name in names[1:]:
        if not xlsum[name]["source_index"].equals(xlsum[first]["source_index"]):
            raise ValueError(f"{name} and {first} were scored on different XL-Sum rows.")
        if not ifeval[name]["index"].equals(ifeval[first]["index"]):
            raise ValueError(f"{name} and {first} were scored on different IFEval rows.")

    rng = np.random.default_rng(seed)
    x_rows = np.sort(rng.choice(len(xlsum[first]), min(n_xlsum, len(xlsum[first])), False))
    i_rows = np.sort(rng.choice(len(ifeval[first]), min(n_ifeval, len(ifeval[first])), False))
    items = [{"source": "xlsum", "prompt": xlsum[first]["prompt"][i]} for i in x_rows] + [
        {"source": "ifeval", "prompt": ifeval[first]["prompt"][i]} for i in i_rows
    ]
    responses = {
        name: list(xlsum[name]["prediction"].iloc[x_rows].fillna(""))
        + list(ifeval[name]["response"].iloc[i_rows].fillna(""))
        for name in names
    }
    return export_blind_eval(
        items,
        responses,
        out_dir / "blind_eval.csv",
        out_dir / "blind_eval_key.csv",
        seed=seed,
    )


def blind_aggregate(score_files, out_dir=RESULTS_DIR, baseline="mamaylm-4b"):
    """Human scores per model and task, paired comparison with `baseline`, rater agreement."""
    out_dir = Path(out_dir)
    scored = pd.concat(
        [
            pd.read_csv(path, keep_default_na=False).assign(rater=Path(path).stem)
            for path in score_files
        ],
        ignore_index=True,
    )
    key = pd.read_csv(out_dir / "blind_eval_key.csv")
    results = {"human_eval": aggregate_blind_eval(scored, key, by_source=True)}
    if baseline in set(key["model"]):
        results["human_eval_pairwise"] = compare_blind_eval(scored, key, baseline)
    if scored["rater"].nunique() >= 2:
        results["human_eval_agreement"] = blind_eval_agreement(scored)
    for name, table in results.items():
        table.to_csv(out_dir / f"{name}.csv", index=False)
    return results


def pareto(x, y, out_dir=RESULTS_DIR, minimize_x=True):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    frame = pd.read_csv(out_dir / "metrics.csv").dropna(subset=[x, y])
    ci = (f"{y}_ci_low", f"{y}_ci_high")
    fig, ax = plt.subplots(figsize=(7, 5))
    mask = plot_pareto(
        ax, frame, x, y, minimize_x=minimize_x, y_ci=ci if set(ci) <= set(frame) else None
    )
    fig.tight_layout()
    fig.savefig(out_dir / f"pareto_{y}_vs_{x}.png", dpi=150)
    frame.assign(on_pareto_frontier=mask)[["model", x, y, "on_pareto_frontier"]].to_csv(
        out_dir / f"pareto_{y}_vs_{x}.csv", index=False
    )
    return frame.assign(on_pareto_frontier=mask)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("evaluate", help="score one model")
    run.add_argument("--model", help="local path or Hugging Face id")
    run.add_argument("--name", help="row label in metrics.csv")
    run.add_argument(
        "--models",
        nargs="+",
        metavar="NAME=PATH",
        help="several models one after another, instead of --model/--name",
    )
    run.add_argument("--metrics", nargs="+", default=list(ALL_METRICS), choices=ALL_METRICS)
    run.add_argument("--dtype", default="bfloat16")
    run.add_argument(
        "--exclude-ifeval",
        type=Path,
        help="CSV with an `index` column of ifeval_ukr rows to skip (e.g. GPTQ calibration)",
    )
    for key, value in DEFAULTS.items():
        run.add_argument(f"--{key.replace('_', '-')}", type=type(value), default=value)

    export = commands.add_parser("blind-export", help="anonymised CSV for human evaluation")
    export.add_argument("--names", nargs="+", required=True)
    export.add_argument("--n-xlsum", type=int, default=30)
    export.add_argument("--n-ifeval", type=int, default=20)

    aggregate = commands.add_parser("blind-aggregate", help="mean human scores per model")
    aggregate.add_argument("--scores", nargs="+", required=True, type=Path)
    aggregate.add_argument(
        "--baseline", default="mamaylm-4b", help="model the others are compared with, pairwise"
    )

    front = commands.add_parser("pareto", help="Pareto plot from metrics.csv")
    front.add_argument("--x", default="size_mb")
    front.add_argument("--y", default="xlsum_rougeL")
    front.add_argument("--maximize-x", action="store_true", help="for tokens/s")

    args = parser.parse_args(argv)
    if args.command == "evaluate":
        if args.models:
            jobs = [spec.split("=", 1) for spec in args.models]
            if any(len(job) != 2 for job in jobs):
                parser.error("--models takes NAME=PATH pairs")
        elif args.model and args.name:
            jobs = [(args.name, args.model)]
        else:
            parser.error("give --model and --name, or --models NAME=PATH ...")
        exclude = None
        if args.exclude_ifeval:
            exclude = pd.read_csv(args.exclude_ifeval)["index"].tolist()
        settings = {key: getattr(args, key) for key in DEFAULTS}
        sets = evaluation_sets(
            settings["n_xlsum"], settings["n_mmlu"], settings["mmlu_shots"], exclude
        )
        for name, path in jobs:
            print(f"=== {name}: {path}")
            model, tokenizer = load_model(path, args.dtype)
            row = evaluate_model(
                model, tokenizer, name, tuple(args.metrics), args.out_dir, sets=sets, **settings
            )
            print(pd.Series(row).filter(regex="^(?!settings)").to_string())
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    elif args.command == "blind-export":
        blind, _ = blind_export(args.names, args.out_dir, args.n_xlsum, args.n_ifeval)
        print(f"{len(blind)} rows -> {args.out_dir / 'blind_eval.csv'}")
    elif args.command == "blind-aggregate":
        results = blind_aggregate(args.scores, args.out_dir, args.baseline)
        for name, table in results.items():
            print(f"\n== {name}.csv\n{table.round(3).to_string(index=False)}")
        if "human_eval_pairwise" not in results:
            print(f"\n(no pairwise comparison: {args.baseline!r} was not rated)")
        if "human_eval_agreement" not in results:
            print("(no rater agreement: it needs at least two raters' files)")
    else:
        frame = pareto(args.x, args.y, args.out_dir, not args.maximize_x)
        print(frame[["model", args.x, args.y, "on_pareto_frontier"]].to_string(index=False))


if __name__ == "__main__":
    main()
