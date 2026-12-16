"""The demo compares four configured models using saved evaluation metrics."""

import json
from pathlib import Path

from app.server import Handler
from model_origin.demo import (
    classification_label,
    client_boot,
    gemma_prompt,
    load_demo_config,
    load_report,
    run_pair,
    summarize_prompt,
    weights_present,
)

ROOT = Path(__file__).resolve().parents[1]


def test_summarize_prompt_matches_the_notebook_wrapper():
    prompt = summarize_prompt("Короткий текст статті.", "Нічний трамвай")

    assert prompt.startswith("Підсумуй цю статтю:\n ")
    assert "Назва: Нічний трамвай\n " in prompt
    assert prompt.endswith("Текст статті: \nКороткий текст статті.\n ")


def test_summarize_prompt_without_a_title_skips_the_heading():
    prompt = summarize_prompt("Лише текст.")

    assert "Назва:" not in prompt
    assert "Текст статті: \nЛише текст.\n " in prompt


def test_summarize_prompt_stops_at_three_thousand_characters():
    prompt = summarize_prompt("а" * 4000)

    body = prompt.split("Текст статті: \n", 1)[1]
    assert body == ("а" * 3000) + "\n "


def test_gemma_prompt_matches_the_notebook_wrapper():
    prompt = gemma_prompt("  Нічний   трамвай\u200e  ")

    assert prompt == "Підсумуй цю статтю:\nНічний трамвай\n"
    assert "Назва:" not in prompt


def test_classification_label_uses_the_design_wording():
    assert classification_label(0, {0: "NEGATIVE"}) == "0 (negative review)"
    assert classification_label(1, {"1": "POSITIVE"}) == "1 (positive review)"


def test_default_model_directories():
    config = load_demo_config()
    expected = {
        "pruning": "mamaylm-gemma3-4b-pruned",
        "quantization": "mamaylm-gemma3-4b-gptq-w4a16",
        "distillation": "gemma3-1b-kd-mamaylm",
        "pipeline": "mamaylm-pruned-gptq-kd-w4a16",
    }
    for method, folder in expected.items():
        paths = getattr(config, method)
        assert paths.base == ROOT / "models" / "gemma-baseline"
        assert paths.compressed == ROOT / "models" / folder


def test_reports_match_evaluation_csv():
    import csv

    payload = json.loads((ROOT / "results/demo_metrics.json").read_text())
    with (ROOT / "results/evaluation/metrics.csv").open() as stream:
        models = {row["model"]: row for row in csv.DictReader(stream)}
    expected = {
        "pruning": "pruned-combined",
        "quantization": "gptq-w4a16",
        "distillation": "kd",
        "pipeline": "pruned-kd-gptq",
    }
    columns = [
        ("Розмір, GB", "size_mb", 2, 1000),
        ("ROUGE-L", "xlsum_rougeL", 4, 1),
        ("MMLU accuracy", "mmlu_acc", 4, 1),
        ("IFEval prompt strict", "ifeval_prompt_strict", 4, 1),
        ("Peak VRAM, GB", "latency_peak_vram_mb", 2, 1024),
        ("Швидкість, tok/s", "decode_tokens_per_s_median", 2, 1),
    ]
    assert set(payload) == set(expected) == set(load_report())
    for method, compressed in expected.items():
        report = payload[method]
        assert report["baseline"] == "mamaylm-4b"
        assert report["compressed"] == compressed
        assert len(report["rows"]) == len(columns)
        for row, (name, column, digits, divisor) in zip(report["rows"], columns):
            assert row["name"] == name
            for role, model in [("base", "mamaylm-4b"), ("compressed", compressed)]:
                assert row[role] == f"{float(models[model][column]) / divisor:.{digits}f}"


def test_method_pages_and_model_tabs():
    expected = {
        "pruning": "small-mamay/mamaylm-gemma3-4b-pruned",
        "quantization": "small-mamay/mamaylm-gemma3-4b-gptq-w4a16",
        "distillation": "small-mamay/gemma3-1b-kd-mamaylm",
        "pipeline": "small-mamay/mamaylm-pruned-gptq-kd-w4a16",
    }
    for method, label in expected.items():
        boot = client_boot(method)
        assert boot["wired"] is True
        assert boot["pair"] == method
        assert set(boot["pairs"]) == {method}
        assert boot["pairs"][method]["label"] == label
        assert len(boot["pairs"][method]["examples"]) == 3
        assert set(boot["metrics"]) == {method}
        assert len(boot["metrics"][method]) == 6
        handler = Handler.__new__(Handler)
        handler.path = f"/method/{method}"
        responses = []
        handler._send = lambda status, content_type, body: responses.append((status, body))
        handler.do_GET()
        status, body = responses[0]
        page = body.decode()
        assert status == 200
        assert label in page and "Зимовий ярмарок у Львові" in page
        assert "BERT" not in page and "Qwen" not in page
        assert "__BOOT__" not in page


def test_model_api_routes_to_configured_models(monkeypatch):
    from io import BytesIO

    from model_origin import demo

    config = load_demo_config()
    monkeypatch.setattr(demo, "weights_present", lambda path: True)
    monkeypatch.setattr(demo, "_keep_pair", lambda name: None)
    calls = []

    def infer(paths, text, cfg, kind):
        calls.append((paths, text, kind))
        return {"base": "Original answer", "compressed": "Compressed answer", "error": None}

    monkeypatch.setattr(demo, "_run_pipeline", infer)
    for method in ("pruning", "quantization", "distillation", "pipeline"):
        handler = Handler.__new__(Handler)
        handler.path = "/api/infer"
        data = json.dumps({"pair": method, "text": "  Стаття.  "}).encode()
        handler.headers = {"Content-Length": str(len(data))}
        handler.rfile = BytesIO(data)
        responses = []
        handler._json = lambda status, body: responses.append((status, body))
        handler.do_POST()
        assert responses[0][0] == 200
        assert responses[0][1]["compressed"] == "Compressed answer"
        assert calls[-1] == (getattr(config, method), "Стаття.", method)
    for legacy in ("bert", "qwen"):
        assert run_pair(legacy, "Text")["error"] == "Choose a model."


def test_missing_weights_are_a_message(tmp_path):
    from dataclasses import replace

    from model_origin.demo import ModelPaths

    config = load_demo_config()
    for method in ("pruning", "quantization", "distillation", "pipeline"):
        empty = replace(config, **{method: ModelPaths(tmp_path / "base", tmp_path / "compressed")})
        result = run_pair(method, "Короткий текст.", config=empty)
        assert result["base"] is None
        assert "base" in result["error"]
        assert "Traceback" not in result["error"]
        assert run_pair(method, "   ")["error"] == "Enter a prompt first."


def test_weight_detection(tmp_path):
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "README.md").write_text("card")
    assert not weights_present(folder)
    (folder / "config.json").write_text("{}")
    assert not weights_present(folder)
    (folder / "model.safetensors").write_bytes(b"")
    assert weights_present(folder)
