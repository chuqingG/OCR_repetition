"""Recompute the HierText adjacent-line comparison or audit the per-pair CSV.

Run with no arguments to check the included records. To rebuild them from
the original GLM-OCR runs, supply --annotations, --inputs and --predictions.
The CSV uses one-based image ranks and zero-based paragraph and line indices.
It contains counts, never the actual labels or generated text.
"""

import argparse
import csv
import gzip
import hashlib
import json
import re
import unicodedata
from collections import Counter
from itertools import pairwise
from pathlib import Path

BASE = Path(__file__).resolve().parent / "data"
WORD = re.compile(r"[^\W_]+")
CONDITIONS = ("cont", "eos575", "rp575")
FIELDS = (
    "rank",
    "paragraph",
    "first_line",
    "targets",
    *CONDITIONS,
    "eos575_stop",
    "rp575_stop",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def norm(word):
    return unicodedata.normalize("NFKC", word).casefold()


def windows(annotation, height):
    def eligible(word):
        text = norm(word["text"]).strip()
        if (
            word["legible"]
            and len(text) >= 4
            and WORD.fullmatch(text)
            and any(c.isalpha() for c in text)
        ):
            return text

    counts = Counter(
        eligible(w)
        for p in annotation["paragraphs"]
        for line in p["lines"]
        for w in line["words"]
    )
    scale = height / annotation["image_height"]
    for i, p in enumerate(annotation["paragraphs"]):
        lines = []
        for line in p["lines"]:
            kept = set()
            for w in line["words"]:
                t = eligible(w)
                if t and counts[t] == 1:
                    ys = [pt[1] for pt in w["vertices"]]
                    if (max(ys) - min(ys)) * scale >= 20:
                        kept.add(t)
            lines.append(kept)
        for j, (left, right) in enumerate(pairwise(lines)):
            if min(len(left), len(right)) >= 2:
                yield i, j, left | right


def rebuild(annotations, inputs, predictions):
    with gzip.open(annotations, "rt", encoding="utf-8") as f:
        by_id = {a["image_id"]: a for a in json.load(f)["annotations"]}
    ordered = sorted(
        by_id,
        key=lambda uid: hashlib.sha256(
            ("20261208|hiertext|" + uid).encode("utf-8")
        ).digest(),
    )
    with inputs.open(encoding="utf-8") as f:
        panel = {r["rank"]: r for r in map(json.loads, f)}
    require(
        len(ordered) == 1634 and set(panel) == set(range(1, 1001)), "Unexpected panel"
    )
    seen, rows = set(), []
    with predictions.open(encoding="utf-8") as f:
        for r in map(json.loads, f):
            rank = r["rank"]
            require(
                rank not in seen
                and r["technical_status"] == "OK"
                and r["split"] == "TEST",
                "Invalid request",
            )
            seen.add(rank)
            uid = ordered[rank - 1]
            ref = panel[rank]
            require(
                r["family_id"] == ref["family_id"] == "hiertext:" + uid
                and r["input_sha256"] == ref["input_sha256"],
                "Input identity mismatch",
            )
            pred = r["predictions"]
            words = {
                k: set(WORD.findall(norm(pred[k]["delivered_output"])))
                for k in CONDITIONS
            }
            for i, j, targets in windows(by_id[uid], ref["grid"][1] * 14):
                rows.append(
                    (
                        rank,
                        i,
                        j,
                        len(targets),
                        *(len(targets & words[k]) for k in CONDITIONS),
                        pred["eos575"]["stop_reason"],
                        pred["rp575"]["stop_reason"],
                    )
                )
    require(seen == set(panel), "Missing predictions")
    return sorted(rows)


def summarize(rows):
    images, missed, reverse, same, ended = (set() for _ in range(5))
    pairs = set()
    stops = {}
    missed_pairs = same_pairs = 0
    for rank, p, j, n, cont, delay, penalty, stop_d, stop_p in rows:
        key = rank, p, j
        require(
            key not in pairs
            and n >= 4
            and all(0 <= m <= n for m in (cont, delay, penalty)),
            "Bad pair",
        )
        require(
            stop_d in ("length", "eos")
            and stop_p in ("length", "eos")
            and stops.setdefault(rank, (stop_d, stop_p)) == (stop_d, stop_p),
            "Stop reasons disagree within an image",
        )
        pairs.add(key)
        images.add(rank)
        if cont == n and penalty == 0:
            missed.add(rank)
            missed_pairs += 1
            if delay == 0:
                same.add(rank)
                same_pairs += 1
            if stop_d == stop_p == "eos":
                ended.add(rank)
        if penalty == n and cont == 0:
            reverse.add(rank)
    return dict(
        eligible_images=len(images),
        eligible_pairs=len(rows),
        cont_all_penalty_none_images=len(missed),
        reverse_images=len(reverse),
        same_pair_missing_without_penalty_images=len(same),
        both_decoders_stopped_with_eos_images=len(ended),
        cont_all_penalty_none_pairs=missed_pairs,
        same_pairs_missing_without_penalty=same_pairs,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for which in ("annotations", "inputs", "predictions"):
        parser.add_argument("--" + which, type=Path)
    parser.add_argument("--records", type=Path, default=BASE / "adjacent_lines.csv")
    parser.add_argument(
        "--write",
        action="store_true",
        help="Create a new records file from the three input files",
    )
    args = parser.parse_args()
    sources = args.annotations, args.inputs, args.predictions
    if (any(sources) or args.write) and not all(sources):
        parser.error("Supply all three input files to recompute")
    if args.write:
        with args.records.open("x", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(FIELDS)
            w.writerows(rebuild(*sources))
    with args.records.open(encoding="utf-8", newline="") as f:
        csv_rows = csv.reader(f)
        require(tuple(next(csv_rows)) == FIELDS, "Unexpected CSV fields")
        records = [(*map(int, x[:7]), *x[7:]) for x in csv_rows]
    if all(sources) and not args.write:
        require(records == rebuild(*sources), "Per-pair counts disagree")
    print(json.dumps(summarize(records), indent=2))
