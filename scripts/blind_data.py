"""Prepare blind-evaluation data from saved answers without loading models."""

import csv
import hashlib
import io
import json
import re
import string
from pathlib import Path

import numpy as np


def anonymize(items, responses, criteria=("fluency", "correctness"), seed=0):
    """Shared anonymization for CLI exports and the web answer pool."""
    models = list(responses)
    if not models:
        raise ValueError("No model responses to export.")
    if len(models) > 26:
        raise ValueError("At most 26 models fit into the letters A-Z.")
    for name in models:
        if len(responses[name]) != len(items):
            raise ValueError(f"{name}: {len(responses[name])} responses for {len(items)} items.")
    rng = np.random.default_rng(seed)
    rows, key = [], []
    for number, index in enumerate(rng.permutation(len(items)), start=1):
        item = items[index]
        item_id = item.get("item_id", f"item_{number:03d}")
        for letter_index, model_index in enumerate(rng.permutation(len(models))):
            letter = string.ascii_uppercase[letter_index]
            name = models[model_index]
            rows.append(
                {
                    "item_id": item_id,
                    "source": item["source"],
                    "prompt": item["prompt"],
                    "reference": item.get("reference", ""),
                    "letter": letter,
                    "response": responses[name][index],
                    **{criterion: "" for criterion in criteria},
                    "comment": "",
                }
            )
            key.append(
                {
                    "item_id": item_id,
                    "letter": letter,
                    "model": name,
                    "item_index": int(index),
                }
            )
    return rows, key


def prediction_pool(directory, names, seed=42):
    """Check task alignment and build a stable pool/key from the selected CSVs."""
    if not names or len(set(names)) != len(names) or len(names) > 26:
        raise ValueError("Configure between 1 and 26 different evaluation models.")
    if any(not re.fullmatch(r"[A-Za-z0-9_-]+", name) for name in names):
        raise ValueError("Evaluation model names must match the saved prediction filenames.")
    digest = hashlib.sha256(json.dumps([names, seed]).encode())
    items = []
    responses = {name: [] for name in names}
    for source, id_column, answer_column in (
        ("xlsum", "source_index", "prediction"),
        ("ifeval", "index", "response"),
    ):
        first = None
        for name in names:
            path = Path(directory) / f"{source}_{name}.csv"
            try:
                raw = path.read_bytes()
            except FileNotFoundError:
                raise ValueError(
                    "Saved evaluation answers are not available for all models."
                ) from None
            digest.update(raw)
            reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
            if not {id_column, "prompt", answer_column}.issubset(reader.fieldnames or []):
                raise ValueError("Saved evaluation answers have missing columns.")
            table = list(reader)
            identities = [(row[id_column], row["prompt"]) for row in table]
            if len({row[id_column] for row in table}) != len(table):
                raise ValueError("Saved evaluation answers contain duplicate task IDs.")
            if first is None:
                first = identities
                items.extend(
                    {
                        "item_id": f"{source}_{row[id_column]}",
                        "source": source,
                        "prompt": row["prompt"],
                    }
                    for row in table
                )
            elif identities != first:
                raise ValueError("The models must have answers for the same tasks and prompts.")
            responses[name].extend(row[answer_column] or "" for row in table)
    if not items:
        raise ValueError("No saved evaluation tasks are available.")
    rows, key = anonymize(items, responses, seed=seed)
    return rows, key, digest.hexdigest()
