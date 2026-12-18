"""Frozen GLM-OCR panels, decoding settings, and request order. Standard library only."""

import hashlib
import json
import random
from pathlib import Path

from prepare import DATA, panel_splits, read_csv, require

SEED = 20261213
LOOPS = (197, 595, 839)
WARM = (20, 40)
# Seven exploratory checks chosen after observing the original held-out outputs.
TARGETED = (178, 183, 605, 721, 880, 4, 359)
DIRECT = ("cont", "eos575", "rp575")
SETTINGS = dict(
    ce=("ce", 0.0, 1.0),
    ul=("ul", 0.0, 1.0),
    eos475=("ul", 4.75, 1.0),
    eos575=("ul", 5.75, 1.0),
    rp=("ul", 0.0, 1.1),
    rp475=("ul", 4.75, 1.1),
    rp575=("ul", 5.75, 1.1),
    cont=("cont", 0.0, 1.0),
)
HIER_SHA = "8a8f6cb6dd706b457b822634e9f19b7f51cc9813729d57401a3bb6ea45abd438"


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def prediction_hash(row):
    fields = [row[k] for k in ("output_token_ids", "delivered_output", "stop_reason")]
    return hashlib.sha256(
        json.dumps(fields, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def transfer():
    panel = read_csv(DATA / "panel.csv")
    fit, ranks = panel_splits(panel)
    require(set(WARM) <= fit and set(LOOPS) <= ranks, "Unexpected timing controls")
    rows = read_csv(DATA / "paddle_panel.csv")
    require([int(r["rank"]) for r in rows] == sorted(ranks), "Paddle panel mismatch")
    for r in rows:
        orig = panel[int(r["rank"]) - 1]
        require(
            orig["family"] == "textocr-v01:" + r["image_id"]
            and r["stratum"] == orig["stratum"],
            "Cross-model mismatch",
        )
    return sorted(ranks)


def hiertext_panel():
    rows = read_csv(DATA / "hiertext_panel.csv")
    require(
        [int(r["rank"]) for r in rows] == list(range(1, 1001)),
        "Incomplete HierText panel",
    )
    require(len({r["image_id"] for r in rows}) == 1000, "Duplicate test image")
    return rows


def timing_order(ranks):
    """Randomize blocks of eight, rotating the condition order within each block."""
    rng = random.Random(SEED)
    ranks = list(ranks)
    rng.shuffle(ranks)
    requests = []
    for start in range(0, len(ranks), 8):
        labels = list(SETTINGS)
        rng.shuffle(labels)
        rotations = list(range(8))
        rng.shuffle(rotations)
        for i, rank in enumerate(ranks[start : start + 8]):
            j = rotations[i]
            requests.extend((0, rank, k) for k in labels[j:] + labels[:j])
    for rep in (1, 2):
        for rank in rng.sample(LOOPS, 3):
            requests.extend((rep, rank, k) for k in rng.sample(list(SETTINGS), 8))
    return requests
