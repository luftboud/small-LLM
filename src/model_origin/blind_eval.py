"""Randomized, resumable web sessions built from saved model answers."""

from __future__ import annotations

import csv
import fcntl
import re
import secrets
import threading
from pathlib import Path

from scripts.blind_data import prediction_pool

CRITERIA = ("fluency", "correctness")
FIELDS = (
    "item_id",
    "source",
    "prompt",
    "reference",
    "letter",
    "response",
    "fluency",
    "correctness",
    "comment",
)
KEY_FIELDS = ("item_id", "letter", "model", "item_index")
SESSION_ID = re.compile(r"([a-f0-9]{64})\.([a-f0-9]{32})")


class BlindEvaluation:
    def __init__(
        self,
        predictions_dir,
        sessions_dir,
        models,
        n_xlsum=15,
        n_ifeval=15,
        seed=42,
        completed_dir=None,
    ):
        self.predictions_dir = Path(predictions_dir)
        self.sessions_dir = Path(sessions_dir)
        self.completed_dir = (
            Path(completed_dir)
            if completed_dir
            else self.sessions_dir.parent / "blind-human-evaluation"
        )
        self.models = tuple(models)
        self.counts = {"xlsum": n_xlsum, "ifeval": n_ifeval}
        self.seed = seed
        self.lock = threading.Lock()
        if any(type(n) is not int or n < 0 for n in self.counts.values()) or not sum(
            self.counts.values()
        ):
            raise ValueError("Configure a positive number of evaluation tasks.")

    def _path(self, token):
        match = SESSION_ID.fullmatch(token) if isinstance(token, str) else None
        if match is None:
            raise ValueError("Please start an evaluation session first.")
        pool_id, rater_id = match.groups()
        return self.sessions_dir / pool_id / "raters" / f"rater_{rater_id}.csv"

    @staticmethod
    def _write(path, rows, fields=FIELDS):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".csv.tmp")
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)

    def _load(self, token):
        path = self._path(token)
        if not path.is_file():
            raise ValueError("Please start an evaluation session first.")
        with path.open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream)), path

    @staticmethod
    def _view(rows):
        items = {}
        rated = 0
        for row in rows:
            scores = {
                key: int(row[key]) if row[key] in ("1", "2", "3", "4", "5") else None
                for key in CRITERIA
            }
            rated += all(value is not None for value in scores.values())
            item = items.setdefault(
                row["item_id"],
                {
                    "id": row["item_id"],
                    "task": row["prompt"],
                    "answers": [],
                },
            )
            item["answers"].append(
                {
                    "letter": row["letter"],
                    "text": row["response"],
                    **scores,
                }
            )
        tasks = list(items.values())
        resume = next(
            (
                index
                for index, item in enumerate(tasks)
                if any(answer[key] is None for answer in item["answers"] for key in CRITERIA)
            ),
            0,
        )
        return {
            "started": True,
            "items": tasks,
            "resume_index": resume,
            "rated": rated,
            "total": len(rows),
            "complete": rated == len(rows),
        }

    def current(self, token):
        """Return a saved session without creating files or re-reading predictions."""
        with self.lock:
            try:
                rows, _ = self._load(token)
            except ValueError:
                return {"started": False}
            return self._view(rows)

    def open(self, token="", new=False):
        with self.lock:
            if not new:
                try:
                    saved, _ = self._load(token)
                except ValueError:
                    pass
                else:
                    return token, self._view(saved)
            rows, key, pool_id = prediction_pool(self.predictions_dir, self.models, self.seed)
            folder = self.sessions_dir / pool_id
            # A shared, stable mapping lets the existing aggregator combine raters safely.
            if not (folder / "blind_eval_key.csv").exists():
                self._write(folder / "blind_eval.csv", rows)
                self._write(folder / "blind_eval_key.csv", key, KEY_FIELDS)
            grouped = {}
            for row in rows:
                grouped.setdefault(row["item_id"], []).append(row)
            rng = secrets.SystemRandom()
            selected = []
            for source, count in self.counts.items():
                available = [
                    item for item, answers in grouped.items() if answers[0]["source"] == source
                ]
                selected.extend(rng.sample(available, min(count, len(available))))
            if not selected:
                raise ValueError("No saved answers are available for the selected tasks.")
            rng.shuffle(selected)
            session = [row for item in selected for row in grouped[item]]
            token = f"{pool_id}.{secrets.token_hex(16)}"
            self._write(self._path(token), session)
            return token, self._view(session)

    def rate(self, token, item_id, letter, criterion, score):
        if criterion not in CRITERIA or type(score) is not int or not 1 <= score <= 5:
            raise ValueError("Choose a fluency or correctness score from 1 to 5.")
        with self.lock:
            rows, path = self._load(token)
            row = next(
                (row for row in rows if row["item_id"] == item_id and row["letter"] == letter), None
            )
            if row is None:
                raise ValueError("This answer does not belong to the evaluation session.")
            row[criterion] = str(score)
            self._write(path, rows)
            view = self._view(rows)
            return {key: value for key, value in view.items() if key != "items"}

    def _finish(self, token):
        rows, path = self._load(token)
        if not self._view(rows)["complete"]:
            raise ValueError("Rate every answer before saving the results.")
        with (path.parent.parent / "blind_eval_key.csv").open(encoding="utf-8") as stream:
            pairs = {(row["item_id"], row["letter"]) for row in rows}
            key = [
                row for row in csv.DictReader(stream) if (row["item_id"], row["letter"]) in pairs
            ]
        if len(key) != len(rows):
            raise ValueError("The saved model key does not match this evaluation.")
        self.completed_dir.mkdir(parents=True, exist_ok=True)
        # Serialize numbering across threads and server processes.
        with (self.completed_dir / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            receipt = path.with_suffix(".number")
            if receipt.exists():
                number = int(receipt.read_text())
            else:
                counter = self.completed_dir / ".counter"
                previous = int(counter.read_text()) if counter.exists() else 0
                existing = [
                    int(file.stem)
                    for file in self.completed_dir.glob("*.csv")
                    if file.stem.isdecimal()
                ]
                number = max([previous, *existing]) + 1
                temporary = counter.with_suffix(".tmp")
                temporary.write_text(str(number))
                temporary.replace(counter)
                # Record the reserved number before writing, so retries reuse it.
                temporary = receipt.with_suffix(".number.tmp")
                temporary.write_text(str(number))
                temporary.replace(receipt)
            self._write(self.completed_dir / f"{number}-key.csv", key, KEY_FIELDS)
            self._write(self.completed_dir / f"{number}.csv", rows)
        return {"saved_as": f"{number}.csv"}

    def finish(self, token):
        with self.lock:
            return self._finish(token)

    def download(self, token):
        with self.lock:
            result = self._finish(token)
            path = self.completed_dir / result["saved_as"]
            return path.name, path.read_bytes()
