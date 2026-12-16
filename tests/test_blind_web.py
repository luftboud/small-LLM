"""Random saved-answer sessions stay blind, resumable and CSV-compatible."""

import csv
import io
import json
import tempfile
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from app.server import Handler
from model_origin.blind_eval import FIELDS, BlindEvaluation
from scripts.blind_data import prediction_pool


class BlindWebTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.predictions = self.root / "predictions"
        self.sessions = self.root / "sessions"
        self.predictions.mkdir()
        self.models = ("baseline", "compressed")
        for source, index, answer in (
            ("xlsum", "source_index", "prediction"),
            ("ifeval", "index", "response"),
        ):
            for model in self.models:
                path = self.predictions / f"{source}_{model}.csv"
                with path.open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=[index, "prompt", answer])
                    writer.writeheader()
                    writer.writerows(
                        {
                            index: i,
                            "prompt": f"Task {source} {i}",
                            answer: f"{model} output {source} {i}",
                        }
                        for i in range(10)
                    )
        self.service = self.make_service()

    def make_service(self):
        return BlindEvaluation(self.predictions, self.sessions, self.models, 1, 1)

    def request(self, method, path, body=None, cookie=""):
        handler = Handler.__new__(Handler)
        handler.path = path
        raw = json.dumps(body or {}).encode()
        handler.headers = {"Content-Length": str(len(raw)), "Cookie": cookie}
        handler.rfile = io.BytesIO(raw)
        replies = []
        handler._send = lambda status, kind, data, headers=None: replies.append(
            (status, kind, data, headers or {})
        )
        handler.send_error = lambda status: replies.append((status, "", b"", {}))
        with patch("app.server._blind_service", return_value=self.service):
            getattr(handler, "do_" + method)()
        return replies[0]

    def test_start_is_explicit_and_resume_is_read_only(self):
        status, _, raw, _ = self.request("GET", "/api/blind/session")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw), {"started": False})
        self.assertFalse(self.sessions.exists())
        status, _, raw, headers = self.request("POST", "/api/blind/session")
        self.assertEqual(status, 200)
        cookie = headers["Set-Cookie"].split(";")[0]
        self.assertIn("HttpOnly", headers["Set-Cookie"])
        view = json.loads(raw)
        self.assertEqual(view["rated"], 0)
        self.assertEqual(len(view["items"]), 2)
        self.assertEqual(view["total"], 4)
        self.assertEqual(set(view["items"][0]), {"id", "task", "answers"})
        self.assertEqual(
            set(view["items"][0]["answers"][0]), {"letter", "text", "fluency", "correctness"}
        )
        self.assertNotIn('"model":', raw.decode())
        self.assertNotIn('"seed":', raw.decode())
        self.assertNotIn('"reference":', raw.decode())
        self.assertEqual(self.request("GET", "/api/blind/session", cookie=cookie)[2], raw)
        self.assertEqual(self.request("POST", "/api/blind/session", cookie=cookie)[2], raw)

    def test_http_save_and_download(self):
        _, _, raw, headers = self.request("POST", "/api/blind/session")
        cookie = headers["Set-Cookie"].split(";")[0]
        for item in json.loads(raw)["items"]:
            for answer in item["answers"]:
                for criterion in ("fluency", "correctness"):
                    status, _, result, _ = self.request(
                        "POST",
                        "/api/blind/rating",
                        {
                            "item_id": item["id"],
                            "letter": answer["letter"],
                            "criterion": criterion,
                            "score": 4,
                        },
                        cookie,
                    )
                    self.assertEqual(status, 200)
        self.assertTrue(json.loads(result)["complete"])
        status, kind, raw, _ = self.request("GET", "/api/blind/export", cookie=cookie)
        self.assertEqual(status, 200)
        self.assertIn("text/csv", kind)
        reader = csv.DictReader(io.StringIO(raw.decode()))
        self.assertEqual(reader.fieldnames, list(FIELDS))
        saved = list(reader)
        self.assertEqual(len(saved), 4)
        self.assertTrue(all(row["correctness"] == "4" for row in saved))

    def test_restart_and_changes_do_not_replace_active_session(self):
        token, view = self.service.open()
        first = view["items"][0]
        for answer in first["answers"]:
            for criterion in ("fluency", "correctness"):
                self.service.rate(token, first["id"], answer["letter"], criterion, 5)
        # A saved session works even if predictions later move or change.
        for path in self.predictions.glob("*.csv"):
            path.unlink()
        other = self.make_service()
        resumed = other.current(token)
        self.assertEqual(resumed["rated"], 2)
        self.assertEqual(resumed["resume_index"], 1)
        self.assertEqual(resumed["items"][0]["id"], first["id"])
        self.assertEqual(other.open(token)[1], resumed)

    def test_fresh_selections_and_stable_shared_keys(self):
        tokens, selections = [], set()
        for _ in range(8):
            token, view = self.service.open()
            tokens.append(token)
            selections.add(tuple(item["id"] for item in view["items"]))
            self.assertEqual(
                Counter(item["id"].split("_")[0] for item in view["items"]),
                {"xlsum": 1, "ifeval": 1},
            )
            path = self.service._path(token)
            with (path.parent.parent / "blind_eval_key.csv").open() as stream:
                key = {
                    (row["item_id"], row["letter"]): row["model"] for row in csv.DictReader(stream)
                }
            with path.open() as stream:
                for row in csv.DictReader(stream):
                    model = key[row["item_id"], row["letter"]]
                    self.assertTrue(row["response"].startswith(model + " output"))
        self.assertGreater(len(selections), 1)
        self.assertEqual(len({token.split(".")[0] for token in tokens}), 1)
        self.assertEqual(len(set(tokens)), 8)
        self.assertEqual(len(list(self.sessions.glob("*/blind_eval_key.csv"))), 1)

    def test_new_session_keeps_old_ratings_and_isolated_evaluators(self):
        token, view = self.service.open()
        item = view["items"][0]
        self.service.rate(token, item["id"], "A", "fluency", 5)
        other, fresh = self.service.open(token, new=True)
        self.assertNotEqual(token, other)
        self.assertEqual(fresh["rated"], 0)
        self.assertEqual(self.service.current(token)["items"][0]["answers"][0]["fluency"], 5)
        self.assertIsNone(fresh["items"][0]["answers"][0]["fluency"])

    def test_invalid_ratings_and_unknown_answers(self):
        token, view = self.service.open()
        item = view["items"][0]["id"]
        for score in (0, 6, True, "4", None):
            with self.assertRaises(ValueError):
                self.service.rate(token, item, "A", "fluency", score)
        with self.assertRaises(ValueError):
            self.service.rate(token, "other", "A", "fluency", 4)
        with self.assertRaises(ValueError):
            self.service.download("../../blind_eval_key")
        self.assertEqual(self.request("GET", "/api/blind/export")[0], 400)
        self.assertEqual(self.request("POST", "/api/blind/session", {"new": "yes"})[0], 400)

    def test_concurrent_saves_do_not_lose_ratings(self):
        token, view = self.service.open()
        jobs = [
            (item["id"], answer["letter"], criterion)
            for item in view["items"]
            for answer in item["answers"]
            for criterion in ("fluency", "correctness")
        ]
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [
                pool.submit(self.service.rate, token, item, letter, criterion, 4)
                for item, letter, criterion in jobs
            ]
            for future in futures:
                future.result()
        self.assertTrue(self.service.current(token)["complete"])
        self.assertEqual(list(self.root.rglob("*.tmp")), [])

    def test_inputs_must_have_matching_tasks_and_prompts(self):
        path = self.predictions / "xlsum_compressed.csv"
        original = path.read_text()
        path.write_text(original.replace("Task xlsum 0", "Different task", 1))
        with self.assertRaisesRegex(ValueError, "same tasks and prompts"):
            self.service.open()
        path.unlink()
        self.assertEqual(self.request("POST", "/api/blind/session")[0], 400)
        self.assertFalse(self.sessions.exists())

    def test_changed_predictions_create_new_pool_only_for_new_sessions(self):
        old, old_view = self.service.open()
        path = self.predictions / "xlsum_compressed.csv"
        path.write_text(path.read_text().replace("compressed output", "changed output"))
        new, _ = self.service.open(new=True)
        self.assertNotEqual(old.split(".")[0], new.split(".")[0])
        self.assertEqual(self.service.current(old), old_view)

    def test_pool_is_deterministic_and_uses_all_saved_tasks(self):
        rows, key, digest = prediction_pool(self.predictions, self.models)
        self.assertEqual(len(rows), 40)
        self.assertEqual((rows, key, digest), prediction_pool(self.predictions, self.models))
        self.assertEqual(len({row["item_id"] for row in rows}), 20)
        self.assertGreater(len({row["model"] for row in key if row["letter"] == "A"}), 1)

    def test_private_routes_and_page(self):
        self.assertEqual(self.request("GET", "/results/blind_eval_key.csv")[0], 404)
        self.assertEqual(self.request("GET", "/static/../results/blind_eval_key.csv")[0], 404)
        status, _, page, _ = self.request("GET", "/blind-evaluation")
        self.assertEqual(status, 200)
        self.assertIn("Start evaluation", page.decode())
        self.assertFalse(self.sessions.exists())

    def complete_session(self):
        token, view = self.service.open()
        for item in view["items"]:
            for answer in item["answers"]:
                for criterion in ("fluency", "correctness"):
                    self.service.rate(token, item["id"], answer["letter"], criterion, 4)
        return token

    def test_finished_results_have_sequential_names_and_matching_keys(self):
        first = self.complete_session()
        second = self.complete_session()
        cookie = f"blind_rater={first}"
        status, _, body, _ = self.request("POST", "/api/blind/finish", cookie=cookie)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), {"saved_as": "1.csv"})
        self.assertEqual(self.service.finish(second), {"saved_as": "2.csv"})
        folder = self.service.completed_dir
        with (folder / "1.csv").open() as stream:
            results = list(csv.DictReader(stream))
        with (folder / "1-key.csv").open() as stream:
            keys = {(row["item_id"], row["letter"]): row["model"] for row in csv.DictReader(stream)}
        self.assertEqual(len(results), len(keys))
        for row in results:
            self.assertTrue(row["response"].startswith(keys[row["item_id"], row["letter"]]))
        self.assertEqual(self.make_service().finish(first), {"saved_as": "1.csv"})
        name, data = self.service.download(first)
        self.assertEqual(name, "1.csv")
        self.assertEqual(data, (folder / "1.csv").read_bytes())
        self.assertEqual(
            sorted(path.stem for path in folder.glob("*.csv") if path.stem.isdecimal()), ["1", "2"]
        )

    def test_incomplete_results_cannot_be_submitted(self):
        token, _ = self.service.open()
        with self.assertRaisesRegex(ValueError, "Rate every answer"):
            self.service.finish(token)
        self.assertFalse(self.service.completed_dir.exists())
        self.assertEqual(self.request("POST", "/api/blind/finish")[0], 400)

    def test_concurrent_submissions_have_unique_numbers(self):
        tokens = [self.complete_session() for _ in range(3)]
        with ThreadPoolExecutor(max_workers=4) as pool:
            # Different service instances also coordinate through the file lock.
            futures = [
                pool.submit(self.make_service().finish, token) for token in [*tokens, tokens[0]]
            ]
            results = [future.result()["saved_as"] for future in futures]
        self.assertEqual(set(results), {"1.csv", "2.csv", "3.csv"})
        self.assertEqual(results[0], results[3])

    def test_retry_reuses_reserved_number_and_updates_after_review(self):
        token = self.complete_session()
        write = self.service._write

        def fail_result(path, *args):
            if path.name == "1.csv":
                raise OSError("Temporary write failure")
            return write(path, *args)

        with patch.object(self.service, "_write", side_effect=fail_result):
            with self.assertRaises(OSError):
                self.service.finish(token)
        self.assertEqual(self.service.finish(token), {"saved_as": "1.csv"})
        item = self.service.current(token)["items"][0]
        self.service.rate(token, item["id"], "A", "fluency", 5)
        self.assertEqual(self.service.finish(token), {"saved_as": "1.csv"})
        with (self.service.completed_dir / "1.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        changed = next(row for row in rows if row["item_id"] == item["id"] and row["letter"] == "A")
        self.assertEqual(changed["fluency"], "5")

    def test_existing_numbered_results_are_preserved(self):
        folder = self.service.completed_dir
        folder.mkdir()
        (folder / "1.csv").write_text("Previous results")
        self.assertEqual(self.service.finish(self.complete_session()), {"saved_as": "2.csv"})
        self.assertEqual((folder / "1.csv").read_text(), "Previous results")


if __name__ == "__main__":
    unittest.main()
