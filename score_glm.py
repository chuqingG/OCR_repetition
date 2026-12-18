"""Score GLM-OCR native runs. Keep fresh outputs separate from fixed review labels."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

from adjacent_lines import FIELDS, summarize, windows
from decoding import replay
from prepare import (
    ARMS,
    DATA,
    STUDY,
    WORD,
    completed,
    content,
    norm,
    read_csv,
    read_jsonl,
    relation,
    require,
    targets,
    terminal_copies,
    write_csv,
)
from protocol import (
    DIRECT,
    HIER_SHA,
    SETTINGS,
    TARGETED,
    WARM,
    hiertext_panel,
    prediction_hash,
    read,
    save,
    sha,
    timing_order,
    transfer,
)


def terms(sample, rank, reference, seen):
    a, b = (reference & seen[name] for name in ("cont", "rp575"))
    return dict(
        sample=sample,
        rank=rank,
        eligible=len(reference),
        shared=len(a & b),
        cont_only=len(a - b),
        rp575_only=len(b - a),
    )


def verify_text(pred, decode):
    ids = content(pred["output_token_ids"], pred["stop_reason"])
    require(decode(ids) == pred["delivered_output"], "Decoded tokens disagree")
    return ids


def contract(folder):
    spec = read(folder / "contract.json")
    require(not spec.get("smoke"), "A smoke test cannot stand in for the study panel")
    require(
        spec["settings"] == {k: list(v) for k, v in SETTINGS.items()},
        "Unexpected settings",
    )
    return spec, sha(folder / "contract.json")


def latency(folder, annotations, out, decode):
    spec, digest = contract(folder)
    requests = folder / "requests.jsonl"
    done = read(folder / "done.json")
    require(
        done["contract_sha256"] == digest and done["file_sha256"] == sha(requests),
        "Timing data changed",
    )
    require(
        sha(annotations) == STUDY["annotation_sha256"], "Wrong TextOCR validation file"
    )
    labels = read(annotations)
    panel = read_csv(DATA / "panel.csv")
    hashes = {int(r["rank"]): r for r in read_csv(DATA / "timing_hashes.csv")}
    plan = timing_order(transfer())
    require(spec["schedule"] == [list(x) for x in plan], "Timing order changed")
    warm = list(read_jsonl(folder / "warmup.jsonl"))
    require(
        [(r["rank"], r["setting"]) for r in warm]
        == [(i, k) for i in WARM for k in SETTINGS],
        "Invalid warm-up",
    )
    counts, images = [], {}
    for step, (r, (rep, rank, k)) in enumerate(
        zip(read_jsonl(requests), plan, strict=True), 1
    ):
        require(
            r["technical_status"] == "OK" and r["contract_sha256"] == digest,
            "Failed request",
        )
        require(
            (r["round"], r["rank"], r["setting"], r["step"]) == (rep, rank, k, step),
            "Unexpected request",
        )
        case = panel[rank - 1]
        require(
            r["family_id"] == case["family"]
            and r["input_sha256"] == hashes[rank]["input_sha256"],
            "Input mismatch",
        )
        require(
            r["exact_archive"] == (prediction_hash(r) == hashes[rank][k]),
            "Historical comparison mismatch",
        )
        verify_text(r, decode)
        require(r["tokens"] == len(r["output_token_ids"]), "Token count mismatch")
        parts = [r[x] for x in ("model_ms", "pre_ms", "post_ms")]
        require(
            min(parts) >= 0 and abs(sum(parts) - r["total_ms"]) < 1e-6,
            "Timing components disagree",
        )
        counts.append(
            {
                j: r[j]
                for j in (
                    "rank",
                    "setting",
                    "round",
                    "step",
                    "tokens",
                    "stop_reason",
                    "exact_archive",
                    "total_ms",
                    "model_ms",
                    "pre_ms",
                    "post_ms",
                )
            }
            | dict(stratum=case["stratum"])
        )
        if rep == 0 and k in ("cont", "rp575"):
            images.setdefault(rank, {})[k] = completed(r["delivered_output"])
    write_csv(out / "latency.csv", counts)
    save(
        out / "latency_metadata.json",
        dict(
            hardware=spec["hardware"],
            protocol=spec["protocol"],
            n_warmup=len(warm),
            contract=digest,
            sha256=sha(out / "latency.csv"),
        ),
    )
    return [
        terms("TextOCR", i, targets(labels, panel[i - 1])["w4"], images[i])
        for i in sorted(images)
    ]


def references(annotation, height):
    ref, large = set(), set()
    scale = height / annotation["image_height"]
    for p in annotation["paragraphs"]:
        for line in p["lines"]:
            for w in line["words"]:
                s = norm(w["text"]).strip()
                if (
                    w["legible"]
                    and len(s) >= 4
                    and WORD.fullmatch(s)
                    and any(c.isalpha() for c in s)
                ):
                    ref.add(s)
                    ys = [point[1] for point in w["vertices"]]
                    if (max(ys) - min(ys)) * scale >= 20:
                        large.add(s)
    return ref, large, list(windows(annotation, height))


def score(row, refs, decode):
    ref, large, adj = refs
    rank = row["rank"]
    pred = row["predictions"]
    require(set(pred) == set(SETTINGS), "Missing setting")
    ids, seen = {}, {}
    result = dict(rank=rank, ref=len(ref), large=len(large), windows=len(adj))
    for name, (arm, offset, rp) in SETTINGS.items():
        p = pred[name]
        raw = p["output_token_ids"]
        ids[name] = verify_text(p, decode)
        if arm == "ul":
            trace = row["traces"]["delay" if rp == 1 else "penalty"]
            require(
                replay(trace, offset) == (raw, p["stop_reason"]),
                "Inconsistent prefix replay",
            )
        seen[name] = completed(p["delivered_output"])
        result[name + "_hits"] = len(ref & seen[name])
        result[name + "_large"] = len(large & seen[name])
        result[name + "_tokens"] = len(raw)
        result[name + "_cap"] = int(p["stop_reason"] == "length")
        result[name + "_pairs"] = terminal_copies(ids[name])
        result[name + "_equal"] = int(raw == pred["cont"]["output_token_ids"])
    n = min(len(ids["ul"]), len(ids["cont"]))
    result["path"] = relation(ids["ul"], ids["cont"])
    for k in ("ul", "cont"):
        prefix = completed(pred[k]["delivered_output"], decode(ids[k][:n]))
        result[k + "_cut"] = len(ref & prefix)
        result[k + "_cut_large"] = len(large & prefix)
    for k in ("ul", "eos575", "rp575"):
        result[k + "_none_cont_all"] = sum(
            s <= seen["cont"] and not s & seen[k] for _, _, s in adj
        )
        result[k + "_all_cont_none"] = sum(
            s <= seen[k] and not s & seen["cont"] for _, _, s in adj
        )
    pairs = [
        (
            rank,
            i,
            j,
            len(s),
            *(len(seen[k] & s) for k in ("cont", "eos575", "rp575")),
            pred["eos575"]["stop_reason"],
            pred["rp575"]["stop_reason"],
        )
        for i, j, s in adj
    ]
    return result, terms("HierText", rank, ref, seen), pairs


def verify_panel(annotations):
    require(sha(annotations) == HIER_SHA, "Wrong HierText test annotations")
    with gzip.open(annotations, "rt", encoding="utf-8") as f:
        labels = {x["image_id"]: x for x in json.load(f)["annotations"]}
    panel = hiertext_panel()
    ordered = sorted(
        labels,
        key=lambda uid: hashlib.sha256(
            ("20261208|hiertext|" + uid).encode("utf-8")
        ).digest(),
    )
    require(
        len(ordered) == 1634 and ordered[:1000] == [r["image_id"] for r in panel],
        "Different held-out sample",
    )
    return [references(labels[r["image_id"]], int(r["height"])) for r in panel]


def heldout(folder, annotations, out, decode):
    refs = verify_panel(annotations)
    panel = hiertext_panel()
    spec, digest = contract(folder)
    require(sha(folder / "inputs.jsonl") == spec["inputs"], "Changed model inputs")
    for r, case in zip(read_jsonl(folder / "inputs.jsonl"), panel, strict=True):
        require(
            r["rank"] == int(case["rank"])
            and r["input_sha256"] == case["input_sha256"]
            and r["source_sha256"] == case["sha256"]
            and r["grid"][1] * 14 == int(case["height"]),
            "Wrong panel input",
        )
    order = [
        int(r["rank"])
        for r in sorted(panel, key=lambda r: (-int(r["tokens"]), int(r["rank"])))
    ]
    batches = [order[i : i + 16] for i in range(0, len(order), 16)]
    single = list(range(1, 17))
    require(
        spec["batches"] == batches and spec["sensitivity_singleton_ranks"] == single,
        "Batch assignments changed",
    )
    main, checks, pairs, word_rows, hashes = {}, [], [], [], {}
    for group, directory, ranks in [
        ("test", folder, order),
        ("singleton", folder / "singleton", single),
    ]:
        done = read(directory / "done.json")
        path = directory / "predictions.jsonl"
        require(
            done["contract"] == digest and done["sha256"] == sha(path),
            "Predictions changed",
        )
        counts = []
        for row, rank in zip(read_jsonl(path), ranks, strict=True):
            case = panel[rank - 1]
            require(
                row["rank"] == rank
                and row["contract_sha256"] == digest
                and row["technical_status"] == "OK"
                and row["family_id"] == "hiertext:" + case["image_id"]
                and row["split"] == "TEST"
                and row["input_sha256"] == case["input_sha256"],
                "Invalid held-out prediction",
            )
            rec, word, adj = score(row, refs[rank - 1], decode)
            counts.append(rec)
            if group == "test":
                main[rank] = (rec, row["predictions"])
                word_rows.append(word)
                pairs.extend(adj)
            else:
                prev, baseline = main[rank]
                for k, p in row["predictions"].items():
                    checks.append(
                        dict(
                            rank=rank,
                            setting=k,
                            exact=int(p == baseline[k]),
                            hit_delta=rec[k + "_hits"] - prev[k + "_hits"],
                            token_delta=rec[k + "_tokens"] - prev[k + "_tokens"],
                        )
                    )
        csv_path = out / f"hiertext_{group}.csv"
        write_csv(csv_path, sorted(counts, key=lambda x: x["rank"]))
        hashes[csv_path.name] = sha(csv_path)
    write_csv(out / "batch_check.csv", checks)
    save(
        out / "holdout_metadata.json",
        dict(
            contract=digest,
            records=hashes,
            batch_check=sha(out / "batch_check.csv"),
            model=STUDY["model"],
            revision=STUDY["model_revision"],
            settings=SETTINGS,
        ),
    )
    with (out / "adjacent_lines.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(sorted(pairs))
    print(summarize(pairs))
    return sorted(word_rows, key=lambda x: x["rank"])


def diagnostic(folder, panel_folder, out, decode):
    """Compare native sequences with individual decoding on the fixed diagnostic ranks."""
    spec, digest = contract(folder)
    done = read(folder / "done.json")
    direct = folder / "direct.jsonl"
    require(
        done["sha256"] == sha(direct) and done["contract"] == digest,
        "Direct checks changed",
    )
    require(
        spec["selection"] == list(TARGETED) and spec["conditions"] == list(DIRECT),
        "Wrong diagnostic panel",
    )
    main = {
        x["rank"]: x
        for x in read_jsonl(panel_folder / "predictions.jsonl")
        if x["rank"] in TARGETED
    }
    rows = []
    for (i, k), row in zip(
        ((i, k) for i in TARGETED for k in DIRECT), read_jsonl(direct), strict=True
    ):
        require(
            (row["rank"], row["setting"]) == (i, k)
            and row["contract_sha256"] == digest
            and row.get("technical_status", "OK") == "OK"
            and row["input_sha256"] == main[i]["input_sha256"],
            "Mismatched direct input",
        )
        verify_text(row, decode)
        baseline = main[i]["predictions"][k]
        rows.append(
            dict(
                rank=i,
                setting=k,
                batched_tokens=len(baseline["output_token_ids"]),
                direct_tokens=len(row["output_token_ids"]),
                batched_stop=baseline["stop_reason"],
                direct_stop=row["stop_reason"],
                exact=int(prediction_hash(baseline) == prediction_hash(row)),
            )
        )
    with (out / "targeted.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "timing",
        "hiertext",
        "targeted",
        "annotations-text",
        "annotations-hier",
        "tokenizer",
        "out",
    ):
        p.add_argument("--" + name, required=name in ("tokenizer", "out"), type=Path)
    args = p.parse_args()
    if (
        (args.targeted and not args.hiertext)
        or not (args.timing or args.hiertext)
        or bool(args.timing) != bool(args.annotations_text)
        or bool(args.hiertext) != bool(args.annotations_hier)
    ):
        p.error(
            "Pair --timing with --annotations-text and/or --hiertext with --annotations-hier"
        )
    from tokenizers import Tokenizer

    require(sha(args.tokenizer) == STUDY["tokenizer_sha256"], "Tokenizer mismatch")
    # The original run manifests predate the optional retrained-adapter flag.
    original = {
        arm: STUDY["arms"][ARMS[arm]]["adapter_sha256"] for arm in ("ce", "ul", "cont")
    }
    adapters = [
        read(d / "contract.json").get("adapters", original)
        for d in (args.timing, args.hiertext, args.targeted)
        if d
    ]
    require(
        all(a == adapters[0] for a in adapters),
        "Cannot pool runs with different adapters",
    )
    tokenizer = Tokenizer.from_file(str(args.tokenizer))

    def decode(ids):
        return tokenizer.decode(ids, skip_special_tokens=False)

    args.out.mkdir(exist_ok=False, parents=True)
    rows = []
    if args.timing:
        rows += latency(args.timing, args.annotations_text, args.out, decode)
    if args.hiertext:
        rows += heldout(args.hiertext, args.annotations_hier, args.out, decode)
    if args.targeted:
        diagnostic(args.targeted, args.hiertext, args.out, decode)
    write_csv(args.out / "term_counts.csv", rows)


if __name__ == "__main__":
    main()
