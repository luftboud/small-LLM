"""Terminal blind-eval interface: loading, resuming and saving a rater's file."""

import pandas as pd
import pytest

from scripts.blind_eval_tui import (
    first_unscored,
    load_session,
    save_session,
    scored_count,
    step_score,
    wrap,
)
from scripts.evaluation import aggregate_blind_eval, export_blind_eval


@pytest.fixture
def blind(tmp_path):
    items = [{"source": "xlsum", "prompt": f"Стаття {i}"} for i in range(3)]
    responses = {name: [f"{name} {i}" for i in range(3)] for name in ("teacher", "kd")}
    export_blind_eval(items, responses, tmp_path / "blind.csv", tmp_path / "key.csv", seed=1)
    return tmp_path / "blind.csv"


def test_scores_survive_a_restart_and_feed_aggregation(blind, tmp_path):
    out = tmp_path / "rater1.csv"
    table = load_session(blind, out)
    assert scored_count(table) == 0 and first_unscored(table) == 0

    first_item = table["item_id"] == table["item_id"].iloc[0]
    table.loc[first_item, ["fluency", "correctness"]] = "4"
    table.loc[table.index[0], "comment"] = "трохи русизмів"
    save_session(table, out)

    resumed = load_session(blind, out)
    assert scored_count(resumed) == 2 and first_unscored(resumed) == 1
    assert resumed.loc[0, "comment"] == "трохи русизмів"
    assert list(resumed.columns) == list(pd.read_csv(blind).columns)
    assert not (tmp_path / "rater1.csv.tmp").exists()

    scored = pd.read_csv(out, keep_default_na=False)
    result = aggregate_blind_eval(scored, pd.read_csv(tmp_path / "key.csv"), n_bootstrap=20)
    assert result["fluency_n"].tolist() == [1, 1] and result["fluency_mean"].eq(4).all()


def test_a_file_from_another_table_is_refused(blind, tmp_path):
    other = pd.read_csv(blind, dtype=str, keep_default_na=False)
    other.loc[0, "item_id"] = "item_999"
    other.to_csv(tmp_path / "other.csv", index=False)
    with pytest.raises(ValueError, match="different blind table"):
        load_session(blind, tmp_path / "other.csv")


def test_arrows_step_through_one_to_five():
    assert step_score("", 1) == "1" and step_score("", -1) == "5"
    assert step_score("3", 1) == "4" and step_score("5", 1) == "5" and step_score("1", -1) == "1"


def test_wrap_keeps_paragraphs():
    assert wrap("перший абзац\n\nдругий", 40) == ["перший абзац", "", "другий"]
