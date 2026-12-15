"""Shared evaluation metrics: IFEval scoring, latency, blind human eval, Pareto frontier."""

import numpy as np
import pandas as pd
import pytest
import torch
from transformers import BatchEncoding, LlamaConfig, LlamaForCausalLM

from scripts.evaluation import (
    aggregate_blind_eval,
    blind_eval_agreement,
    compare_blind_eval,
    export_blind_eval,
    krippendorff_alpha,
    measure_latency,
    pareto_frontier,
)
from scripts.ifeval.scoring import follows, score_responses, summarize
from scripts.stats import bootstrap_ci, bootstrap_ratio_ci

THREE_PARAGRAPHS = (
    "Київ — столиця України.\n\n***\n\nМісто стоїть на Дніпрі.\n\n***\n\nТут багато парків."
)


def ifeval_frame():
    # kwargs as they come from the parquet file: floats and None for unused fields
    return pd.DataFrame(
        {
            "key": [1, 2],
            "prompt": ["Напиши про Київ трьома абзацами без ком.", "Напиши листа малими літерами."],
            "instruction_id_list": [
                ["length_constraints:number_paragraphs", "punctuation:no_comma"],
                ["change_case:english_lowercase"],
            ],
            "kwargs": [
                [{"num_paragraphs": 3.0, "relation": None}, {"num_paragraphs": None}],
                [{"num_paragraphs": None}],
            ],
        }
    )


def test_official_checks_on_ukrainian_text():
    assert follows(
        "length_constraints:number_paragraphs", {"num_paragraphs": 3.0}, "", THREE_PARAGRAPHS
    )
    assert not follows(
        "length_constraints:number_paragraphs", {"num_paragraphs": 2}, "", THREE_PARAGRAPHS
    )
    assert follows("punctuation:no_comma", {}, "", THREE_PARAGRAPHS)
    assert not follows("punctuation:no_comma", {}, "", "Київ, Львів")
    assert not follows("punctuation:no_comma", {}, "", "   ")


def test_lowercase_check_needs_english_only_when_the_prompt_asks_for_it():
    instruction = "change_case:english_lowercase"
    assert follows(instruction, {}, "Напиши листа малими літерами.", "привіт друже")
    assert not follows(instruction, {}, "Напиши листа малими літерами.", "Привіт друже")
    english_prompt = "Відповідайте англійською мовою лише малими літерами."
    assert not follows(instruction, {}, english_prompt, "привіт друже, як справи у тебе сьогодні")
    assert follows(instruction, {}, english_prompt, "hello my friend, how are you doing today")


def test_prompt_and_instruction_level_accuracy():
    frame = ifeval_frame()
    per_prompt = score_responses(
        frame, [THREE_PARAGRAPHS.replace("Дніпрі", "Дніпрі, гарно"), "привіт"]
    )
    assert per_prompt["n_strict"].tolist() == [1, 1]
    assert per_prompt["prompt_strict"].tolist() == [False, True]
    summary = summarize(per_prompt, n_bootstrap=50)
    assert summary["ifeval_prompt_strict"] == pytest.approx(0.5)
    assert summary["ifeval_inst_strict"] == pytest.approx(2 / 3)
    assert summary["ifeval_n_prompts"] == 2


def test_loose_accepts_markdown_and_first_line():
    frame = ifeval_frame().iloc[[1]]
    per_prompt = score_responses(frame, ["Ось лист:\n**привіт друже**"])
    assert not per_prompt["prompt_strict"].item()
    assert per_prompt["prompt_loose"].item()


def test_bootstrap_cis_cover_the_estimate():
    values = np.r_[np.ones(30), np.zeros(70)]
    low, high = bootstrap_ci(values, 500)
    assert low < 0.3 < high
    low, high = bootstrap_ratio_ci([1, 2, 0], [2, 2, 1], 500)
    assert low <= 3 / 5 <= high


def test_pareto_frontier():
    df = pd.DataFrame(
        {
            "model": ["teacher", "student", "kd", "bad"],
            "size_mb": [8000, 2000, 2000, 3000],
            "rouge": [0.30, 0.18, 0.22, 0.20],
            "tokens_per_s": [20, 80, 80, 50],
        }
    )
    assert pareto_frontier(df, "size_mb", "rouge").tolist() == [True, False, True, False]
    faster = pareto_frontier(df, "tokens_per_s", "rouge", minimize_x=False)
    assert faster.tolist() == [True, False, True, False]


def test_blind_eval_hides_models_and_round_trips(tmp_path):
    items = [{"source": "xlsum", "prompt": f"p{i}", "reference": f"r{i}"} for i in range(6)]
    models = ("teacher", "kd", "gkd")
    responses = {name: [f"answer {m}-{i}" for i in range(6)] for m, name in enumerate(models)}
    blind, key = export_blind_eval(
        items, responses, tmp_path / "blind.csv", tmp_path / "key.csv", seed=1
    )
    assert "model" not in blind.columns
    assert not blind.apply(lambda row: row.astype(str).str.contains("teacher").any(), axis=1).any()
    assert len(blind) == 18 and blind.groupby("item_id")["letter"].nunique().eq(3).all()
    first_letters = key[key["letter"] == "A"]["model"]
    assert first_letters.nunique() > 1  # the order changes between items

    scored = pd.read_csv(tmp_path / "blind.csv", keep_default_na=False)
    names = scored.merge(key, on=["item_id", "letter"])["model"]
    scored["fluency"] = names.map({"teacher": 5, "kd": 4, "gkd": 3}).to_numpy()
    scored["correctness"] = 4
    result = aggregate_blind_eval(scored, pd.read_csv(tmp_path / "key.csv"), n_bootstrap=50)
    means = result.set_index("model")["fluency_mean"].to_dict()
    assert means == {"gkd": 3.0, "kd": 4.0, "teacher": 5.0}
    assert result["fluency_n"].eq(6).all()


def _rated_blind_table(tmp_path, scores_by_model, raters=("r1",)):
    """Blind table for 4 xlsum + 4 ifeval prompts, scored per model, one copy per rater."""
    items = [{"source": "xlsum" if i < 4 else "ifeval", "prompt": f"p{i}"} for i in range(8)]
    responses = {name: [f"{name} {i}" for i in range(8)] for name in scores_by_model}
    blind, key = export_blind_eval(
        items, responses, tmp_path / "blind.csv", tmp_path / "key.csv", seed=3
    )
    item_index = blind.merge(key, on=["item_id", "letter"])
    frames = []
    for rater in raters:
        scored = blind.copy()
        for criterion in ("fluency", "correctness"):
            scored[criterion] = [
                scores_by_model[model](index, rater)
                for model, index in zip(item_index["model"], item_index["item_index"])
            ]
        frames.append(scored.assign(rater=rater))
    return pd.concat(frames, ignore_index=True), key


def test_blind_eval_splits_tasks_and_compares_with_baseline(tmp_path):
    scores = {
        "teacher": lambda i, r: 5,
        "kd": lambda i, r: 4 if i < 4 else 2,  # fine on summaries, poor on instructions
        "gptq": lambda i, r: 5,
    }
    scored, key = _rated_blind_table(tmp_path, scores)
    table = aggregate_blind_eval(scored, key, by_source=True, n_bootstrap=50)
    kd = table[table["model"] == "kd"].set_index("source")["fluency_mean"]
    assert kd.to_dict() == {"all": 3.0, "ifeval": 2.0, "xlsum": 4.0}

    pairs = compare_blind_eval(scored, key, "teacher", n_bootstrap=50)
    kd_all = pairs.query("model == 'kd' and source == 'all' and criterion == 'fluency'").iloc[0]
    assert kd_all["diff_mean"] == -2.0 and kd_all["worse"] == 8 and kd_all["n_prompts"] == 8
    assert kd_all["diff_ci_high"] < 0 and kd_all["p_wilcoxon"] < 0.05
    gptq = pairs.query("model == 'gptq' and source == 'all' and criterion == 'fluency'").iloc[0]
    assert gptq["diff_mean"] == 0 and gptq["tied"] == 8 and np.isnan(gptq["p_wilcoxon"])
    with pytest.raises(ValueError, match="Baseline"):
        compare_blind_eval(scored, key, "missing")


def test_blind_eval_ci_resamples_prompts_not_single_ratings(tmp_path):
    # the same 2 raters agree on every prompt: 16 ratings carry only 8 prompts of evidence
    scores = {"teacher": lambda i, r: 1 + i % 5, "kd": lambda i, r: 1 + (i * 3) % 5}
    scored, key = _rated_blind_table(tmp_path, scores, raters=("r1", "r2"))
    row = aggregate_blind_eval(scored, key, n_bootstrap=2000).set_index("model").loc["teacher"]
    values = scored.merge(key, on=["item_id", "letter"]).query("model == 'teacher'")["fluency"]
    naive_low, naive_high = bootstrap_ci(values, 2000)
    assert row["fluency_ci_high"] - row["fluency_ci_low"] > naive_high - naive_low


def test_rater_agreement(tmp_path):
    same = {"teacher": lambda i, r: 1 + i % 5, "kd": lambda i, r: 5 - i % 5}
    scored, _ = _rated_blind_table(tmp_path, same, raters=("r1", "r2", "r3"))
    agreement = blind_eval_agreement(scored).set_index("criterion").loc["fluency"]
    assert agreement["alpha_ordinal"] == pytest.approx(1.0)
    assert agreement["exact_agreement"] == 1.0 and agreement["n_raters"] == 3
    with pytest.raises(ValueError, match="two raters"):
        blind_eval_agreement(scored[scored["rater"] == "r1"])


def test_krippendorff_alpha_matches_the_reference_implementation():
    # values from the `krippendorff` package (0.8.x) on the same matrix (units x raters)
    nan = float("nan")
    ratings = [[1, 1, nan], [2, 2, 3], [3, 3, 3], [4, 5, 4], [5, 4, 5], [2, 3, nan], [1, 2, 1]]
    assert krippendorff_alpha(ratings, "ordinal") == pytest.approx(0.8707345286292655)
    assert krippendorff_alpha(ratings, "interval") == pytest.approx(0.8628048780487805)


class _TinyTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def __call__(self, text, add_special_tokens=False, return_tensors="pt"):
        ids = [2 + ord(char) % 60 for char in text]
        return BatchEncoding(
            {
                "input_ids": torch.tensor([ids]),
                "attention_mask": torch.ones(1, len(ids), dtype=torch.long),
            }
        )


def test_latency_generates_a_fixed_length():
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        eos_token_id=1,
        pad_token_id=0,
    )
    model = LlamaForCausalLM(config)
    summary, per_prompt = measure_latency(
        model, _TinyTokenizer(), ["привіт", "як справи"], new_tokens=6, warmup=1
    )
    assert per_prompt["generated_tokens"].eq(6).all()
    assert (per_prompt["ttft_ms"] > 0).all() and (
        per_prompt["total_ms"] > per_prompt["ttft_ms"]
    ).all()
    assert summary["latency_n_prompts"] == 2
    assert summary["decode_tokens_per_s_median"] > 0
