"""Reduce TextOCR annotations, native predictions and EOS traces to per-image counts."""

import argparse
import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter
from itertools import takewhile
from pathlib import Path

from decoding import CAP, EOS, GRID, replay

DATA = Path(__file__).resolve().parent / "data"
STUDY = json.loads((DATA / "study.json").read_text(encoding="utf-8"))
ARMS = dict(start="START", ce="CE_GUARD", ul="CE_UL_GUARD", cont="CE_UL_CONT_GUARD")
WORD = re.compile(r"[^\W_]+")


def require(test, message):
    if not test:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def panel_splits(panel):
    """Use only source IDs for ordering. Never fit on extra diagnostic images."""
    require([int(x["rank"]) for x in panel] == list(range(1, 1024)), "Panel ranks changed")
    require(len({x["family"] for x in panel}) == len(panel), "Repeated source")

    def first(rows, salt, suffix, n):
        def key(row):
            return hashlib.sha256((salt + row["family"] + suffix).encode("utf-8")).digest()

        return {int(x["rank"]) for x in sorted(rows, key=key)[:n]}

    fit = first(panel, "VAL1023_FIXED_SENTINEL_20261210|", ":original", 64)
    excluded = fit | set(STUDY["diagnostic_ranks"])
    transfer = set()
    for group in {x["stratum"] for x in panel}:
        pool = [x for x in panel if x["stratum"] == group and int(x["rank"]) not in excluded]
        transfer.update(first(pool, "paa-transfer-v1|", "", 32))
    require(len(transfer) == 128 and len(excluded) == 69, "Unexpected panel composition")
    return fit, transfer


def norm(text):
    return unicodedata.normalize("NFKC", text).casefold()


def select_panel(official):
    """Rebuild the study order using annotations and frozen pre-inference exclusions."""
    flags = read_csv(DATA / "exclusions.csv")
    prior = {r["image_id"] for r in flags if r["prior_panel"] == "1" or r["product_candidate"] == "1"}
    duplicate = {r["image_id"] for r in flags if r["post_selection_duplicate"] == "1"}
    seed = "20261210|textocr-expanded-val-v1|"
    pools = {k: [] for k in ("real_repeat", "sparse_1_5", "dense_30_plus", "medium_6_29")}
    available = set(official["imgs"]) - prior
    require(len(available) == 2773, "Changed TextOCR source pool")
    for uid in sorted(available, key=lambda x: hashlib.sha256((seed + x).encode("utf-8")).digest()):
        keys = official["imgToAnns"][uid]
        words = Counter(
            "".join(c for c in norm(official["anns"][k]["utf8_string"]) if c.isalnum()) for k in keys
        )
        if any(len(word) >= 3 and n >= 3 for word, n in words.items()):
            pools["real_repeat"].append(uid)
        if keys:
            group = (
                "sparse_1_5"
                if len(keys) <= 5
                else "dense_30_plus"
                if len(keys) >= 30
                else "medium_6_29"
            )
            pools[group].append(uid)
    chosen = {}
    for group, pool in pools.items():
        ids = [uid for uid in pool if uid not in chosen][:256]
        require(len(ids) == 256, "Incomplete stratum")
        chosen.update(dict.fromkeys(ids, group))
    require(len(duplicate) == 1 and duplicate <= chosen.keys(), "Missing fixed duplicate")
    return [("textocr-v01:" + uid, group) for uid, group in chosen.items() if uid not in duplicate]


def targets(official, case):
    uid = case["family"].split(":")[-1]
    scale = int(case["input_height"]) / official["imgs"][uid]["height"]
    refs = {k: set() for k in ("w4", "w3", "w5", "height20")}
    for key in official["imgToAnns"][uid]:
        ann = official["anns"][key]
        word = norm(ann["utf8_string"]).strip()
        if not WORD.fullmatch(word) or not any(c.isalpha() for c in word):
            continue
        for size in (3, 4, 5):
            if len(word) >= size:
                refs[f"w{size}"].add(word)
        if len(word) >= 4 and ann["bbox"][3] * scale >= 20:
            refs["height20"].add(word)
    return refs


def relation(a, b):
    if a == b:
        return "same"
    n = min(len(a), len(b))
    if a[:n] != b[:n]:
        return "fork"
    return "long" if len(b) > len(a) else "short"


def completed(text, prefix=None):
    """Use full-output word boundaries. Truncating 'parking' cannot create 'park'."""
    full = norm(text)
    end = len(full)
    if prefix is not None:
        cut = norm(prefix.rstrip("\ufffd"))
        end = sum(1 for _ in takewhile(lambda pair: pair[0] == pair[1], zip(full, cut)))
    return {m[0] for m in WORD.finditer(full) if m.end() <= end}


def content(ids, stop):
    require(0 < len(ids) <= CAP and not set(EOS).intersection(ids[:-1]), "Bad token sequence")
    if stop == "eos" and ids[-1] in EOS:
        return ids[:-1]
    if stop == "length" and len(ids) == CAP and ids[-1] not in EOS:
        return ids
    raise ValueError("Invalid termination or incomplete generation")


def terminal_copies(ids):
    """Count adjacent copies of the final token pair. Visual support is a separate judgment."""
    if len(ids) < 2:
        return 0
    copies = 0
    for end in range(len(ids), 1, -2):
        if ids[end - 2 : end] != ids[-2:]:
            break
        copies += 1
    return copies


def check_input(row, case, fingerprint):
    rank = int(case["rank"])
    require(
        row["technical_status"] == "OK"
        and row["split"] == "DEV"
        and row["eval_rank_one_based"] == rank
        and row["family_id"] == case["family"]
        and row["input_sha256"] == fingerprint
        and fingerprint
        and row["model_revision"] == STUDY["model_revision"]
        and row["template_sha256"] == STUDY["template_sha256"]
        and row["prompt_text"] == "Text Recognition:"
        and row["prompt_order"] == "image_first_then_text",
        f"Invalid or mismatched input at rank {rank}",
    )


def score_pair(rank, arms, refs, decode):
    row = dict(rank=rank)
    ids, text, words = {}, {}, {}
    for arm, pred in arms.items():
        raw, stop = pred["output_token_ids"], pred["stop_reason"]
        ids[arm] = content(raw, stop)
        text[arm] = decode(ids[arm])
        require(text[arm] == pred.get("delivered_output", text[arm]), f"Decode mismatch {rank}")
        words[arm] = completed(text[arm])
        row[arm + "_tokens"], row[arm + "_stop"] = len(raw), stop
    row["ul_cont_path"] = relation(ids["ul"], ids["cont"])
    row["ce_ul_path"] = relation(ids["ce"], ids["ul"])
    simple = ["".join(c for c in norm(text[k]) if c.isalnum()) for k in ("ul", "cont")]
    row["ul_cont_simple"] = relation(*simple)
    budget = min(len(ids["ul"]), len(ids["cont"]))
    for k in ("ul", "cont"):
        words[k + "_cut"] = completed(text[k], decode(ids[k][:budget]))
    for tag, vocab in refs.items():
        row[tag + "_ref"] = len(vocab)
        for name, types in words.items():
            if tag == "w4" or name not in ("ce", "start"):
                row[tag + "_" + name] = len(vocab & types)
    return row


def sweep_rows(path, selected, baseline, decode, penalty, calibration=False):
    rows, seen = [], set()
    for entry in read_jsonl(path):
        rank = entry["eval_rank_one_based"]
        require(rank not in seen and rank in baseline, "Unexpected trajectory rank")
        seen.add(rank)
        case, fingerprint, refs, raw_ul, raw_cont = baseline[rank]
        check_input(entry, case, fingerprint)
        require(entry.get("repetition_penalty_generated_only", 1.0) == penalty, "Wrong penalty")
        if rank not in selected:
            require(rank in STUDY["diagnostic_ranks"], "Unplanned image in sweep")
        trace = entry["longest_trace"]
        paths = entry["paths"]
        if calibration:
            require(tuple(p["bias"] for p in paths) == GRID, "Calibration grid changed")
        require(len(trace) == len(paths[-1]["output_token_ids"]), "Incomplete trajectory")
        for pred in paths:
            offset = pred["bias"]
            ids, stop = replay(trace, offset)
            require(
                (ids, stop) == (pred["output_token_ids"], pred["stop_reason"]), f"Replay failed {rank}"
            )
            if offset == 0 and penalty == 1:
                require(ids == raw_ul, "Zero offset differs from UL")
            body = content(ids, stop)
            text = decode(body)
            require(text == pred.get("delivered_output", text), "Trace decode mismatch")
            if rank in selected:
                rows.append(
                    dict(
                        rank=rank,
                        penalty=penalty,
                        offset=offset,
                        hits=len(refs & completed(text)),
                        tokens=len(ids),
                        stop=stop,
                        same_cont=int(ids == raw_cont),
                        terminal_pair_copies=terminal_copies(body),
                    )
                )
        if entry.get("direct_check"):
            direct = entry["direct_check"]
            observed = (direct["output_token_ids"], direct["stop_reason"])
            require(
                observed == replay(trace, direct["bias"]) == replay(direct["trace"], direct["bias"]),
                "Independent greedy run disagrees",
            )
    require(selected <= seen, "Missing trajectories")
    return rows


def probes(files):
    groups = {}
    for path in files:
        for r in read_jsonl(path):
            if r["arm"] not in ARMS.values() or r["arm"] == "START":
                continue
            key = r["kind"], r["view_id"], r["input_sha256"], r["target_token_id"]
            arms = groups.setdefault(key, {})
            require(r["arm"] not in arms, "Repeated diagnostic")
            arms[r["arm"]] = r
    out = []
    for index, (key, group) in enumerate(sorted(groups.items()), 1):
        row = dict(index=index, group=key[0])
        for k in ("ce", "ul", "cont"):
            row[k + "_target"] = group[ARMS[k]]["target_logprob"]
            row[k + "_eos"] = group[ARMS[k]]["eos_total_logprob"]
        out.append(row)
    return out


def check_annotations(official, panel):
    counts = read_csv(DATA / "counts.csv")
    for case, row in zip(panel, counts, strict=True):
        require(case["rank"] == row["rank"], "Rank mismatch")
        for k, words in targets(official, case).items():
            require(len(words) == int(row[k + "_ref"]), f"Changed targets: {case['family']} {k}")
    print(f"All four annotation filters agree on {len(panel)} images.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument(
        "--check-annotations", action="store_true", help="Verify selection and reference counts"
    )
    files = ("tokenizer", *ARMS, "calibration", "transfer", "penalty", "out")
    for arg in files:
        parser.add_argument("--" + arg, type=Path)
    parser.add_argument("--probes", type=Path, nargs="+")
    args = parser.parse_args()
    if not args.check_annotations and not all(getattr(args, k) for k in files):
        parser.error("supply --check-annotations or all prediction files, --tokenizer and --out")
    for path, key in [(args.annotations, "annotation_sha256"), (args.tokenizer, "tokenizer_sha256")]:
        if path is None:
            continue
        with path.open("rb") as f:
            require(
                hashlib.file_digest(f, "sha256").hexdigest() == STUDY[key], f"Unexpected {path.name}"
            )
    official = json.loads(args.annotations.read_text(encoding="utf-8"))
    panel = read_csv(DATA / "panel.csv")
    require(select_panel(official) == [(r["family"], r["stratum"]) for r in panel], "Selection changed")
    fit, transfer = panel_splits(panel)
    if args.check_annotations:
        return check_annotations(official, panel)
    from tokenizers import Tokenizer

    decode = Tokenizer.from_file(str(args.tokenizer)).decode
    sources = [read_jsonl(getattr(args, k)) for k in ARMS]
    baseline, counts = {}, []
    fingerprints = hashlib.sha256()
    for case, *values in zip(panel, *sources, strict=True):
        rank = int(case["rank"])
        arms = dict(zip(ARMS, values, strict=True))
        fingerprint = arms["start"]["input_sha256"]
        fingerprints.update(fingerprint.encode("ascii"))
        for arm, record in arms.items():
            check_input(record, case, fingerprint)
            require(record["arm"] == ARMS[arm], "Arm mismatch")
            cfg = record.get("effective_config", {})
            require(
                not record.get("processors")
                and not cfg.get("do_sample")
                and cfg.get("num_beams", 1) == 1,
                "Expected unmodified greedy output",
            )
        refs = targets(official, case)
        counts.append(score_pair(rank, arms, refs, decode))
        baseline[rank] = (
            case,
            fingerprint,
            refs["w4"],
            arms["ul"]["output_token_ids"],
            arms["cont"]["output_token_ids"],
        )
    require(fingerprints.hexdigest() == STUDY["ordered_input_hashes_sha256"], "Input tensors changed")
    sweeps = sweep_rows(args.calibration, fit, baseline, decode, 1.0, calibration=True)
    sweeps += sweep_rows(args.transfer, transfer, baseline, decode, 1.0)
    sweeps += sweep_rows(args.penalty, transfer, baseline, decode, 1.1)
    args.out.mkdir(parents=True, exist_ok=False)
    write_csv(args.out / "counts.csv", counts)
    write_csv(args.out / "offsets.csv", sweeps)
    if args.probes:
        write_csv(args.out / "probes.csv", probes(args.probes))
    print(f"Scored {len(counts)} images and {len(sweeps)} eligible sweep records.")


if __name__ == "__main__":
    main()
