"""Recompute the five manuscript tables and all supplementary numerical comparisons."""

import argparse
import csv
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import adjacent_lines
import analyze
import check_split
import paddle_summary
import supplement
from prepare import DATA, read_csv, require, write_csv
from protocol import SETTINGS, hiertext_panel, read, save, sha, timing_order, transfer
from train import PLAN, check_plan

CONDITIONS = {
    "ce": "CE",
    "ul": "UL",
    "eos475": "UL + 4.75",
    "eos575": "UL + 5.75",
    "rp": "UL + RP",
    "rp475": "UL + 4.75 + RP",
    "rp575": "UL + 5.75 + RP",
    "cont": "Cont",
}


def overlap(data=DATA):
    """Use distinct pairs within each image. Global vocabularies would erase location."""
    results = {}
    grouped = {}
    for row in read_csv(data / "term_counts.csv"):
        i = int(row["rank"])
        records = grouped.setdefault(row["sample"], {})
        require(i not in records, "Duplicate term-count record")
        values = {
            k: int(row[k]) for k in ("eligible", "shared", "cont_only", "rp575_only")
        }
        require(
            min(values.values()) >= 0
            and values["shared"] + values["cont_only"] + values["rp575_only"]
            <= values["eligible"],
            "Impossible term counts",
        )
        records[i] = values
    for sample, records in grouped.items():
        expected = transfer() if sample == "TextOCR" else list(range(1, 1001))
        require(
            sample in ("TextOCR", "HierText") and sorted(records) == expected,
            "Incorrect term panel",
        )
        totals = {
            key: sum(row[key] for row in records.values())
            for key in ("eligible", "shared", "cont_only", "rp575_only")
        }
        results[sample] = dict(
            images=len(records),
            eligible_images=sum(r["eligible"] > 0 for r in records.values()),
            **totals,
        )
    if data.resolve() == DATA:
        counts = {int(r["rank"]): r for r in read_csv(data / "counts.csv")}
        offsets = {
            int(r["rank"]): r
            for r in read_csv(data / "offsets.csv")
            if float(r["penalty"]) == 1.1 and float(r["offset"]) == 5.75
        }
        for i, r in grouped["TextOCR"].items():
            require(
                r["eligible"] == int(counts[i]["w4_ref"])
                and r["shared"] + r["cont_only"] == int(counts[i]["w4_cont"])
                and r["shared"] + r["rp575_only"] == int(offsets[i]["hits"]),
                "TextOCR overlap disagrees",
            )
    if "HierText" in grouped:
        for x in read_csv(data / "hiertext_test.csv"):
            r = grouped["HierText"][int(x["rank"])]
            require(
                r["eligible"] == int(x["ref"])
                and r["shared"] + r["cont_only"] == int(x["cont_hits"])
                and r["shared"] + r["rp575_only"] == int(x["rp575_hits"]),
                "HierText overlap disagrees",
            )
    return results


def paired_lines(data=DATA):
    with (data / "adjacent_lines.csv").open(encoding="utf-8", newline="") as f:
        rows = csv.reader(f)
        require(
            tuple(next(rows)) == adjacent_lines.FIELDS,
            "Unexpected line comparison fields",
        )
        records = [(*map(int, r[:7]), *r[7:]) for r in rows]
    counts = {int(r["rank"]): r for r in read_csv(data / "hiertext_test.csv")}
    per_rank = {}
    for rank, p, j, n, cont, delay, rp, stop_d, stop_p in records:
        c = per_rank.setdefault(rank, [0] * 5)
        c[0] += 1
        for index, (k, v, stop) in enumerate(
            [("eos575", delay, stop_d), ("rp575", rp, stop_p)]
        ):
            require(
                stop == ("length" if int(counts[rank][k + "_cap"]) else "eos"),
                "Inconsistent stop",
            )
            c[1 + 2 * index] += int(cont == n and v == 0)
            c[2 + 2 * index] += int(v == n and cont == 0)
    for i, x in counts.items():
        names = [
            "windows",
            "eos575_none_cont_all",
            "eos575_all_cont_none",
            "rp575_none_cont_all",
            "rp575_all_cont_none",
        ]
        require(
            per_rank.get(i, [0] * 5) == [int(x[k]) for k in names],
            "Line counts disagree",
        )
    return adjacent_lines.summarize(records)


def display(number, digits=2):
    # Remove floating point noise before rounding interpolated percentiles (e.g. 206.55).
    return format(
        Decimal(str(round(number, 10))).quantize(
            Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP
        ),
        "f",
    )


def paper_tables(main, timing, heldout):
    tables = {n: [] for n in range(1, 6)}
    for k, r in main["table1"].items():
        tables[1].append(
            dict(
                checkpoint=CONDITIONS.get(k, "Start"),
                **{
                    x: r.get(x, "---") for x in ("accepted", "negative", "continuation")
                },
                coverage_pct=display(r["coverage_pct"]),
                tokens=r["tokens"],
                caps=r["caps"],
            )
        )
    for axis in ("repair", "recover", "loss", "repeat_loss", "new", "early"):
        row = {"change": axis}
        for arm in ("ul", "cont"):
            for label, grade in zip(
                ("H", "M", "U"),
                ("high_confirmed", "medium_confirmed", "unresolved"),
                strict=True,
            ):
                row[f"{arm}_{label}"] = main["table2"][arm + "_" + axis].get(grade, 0)
        tables[2].append(row)
    for name in ("long", "fork", "same", "short"):
        r = main["table3"][name]
        tables[3].append(
            dict(
                relation=name,
                images=r["images"],
                more=r["more"],
                fewer=r["fewer"],
                net=r["net"],
                contribution_pp=display(r["pp"]),
            )
        )
    for k, label in CONDITIONS.items():
        t = timing["settings"][k]
        row = main["table4"][label.replace(" ", "").lower()]
        require(
            t["tokens"] == row["tokens"] and t["caps"] == row["caps"],
            "Timing and recognition runs differ",
        )
        tables[4].append(
            dict(
                condition=label,
                coverage_pct=display(row["coverage_pct"]),
                matches=row["matches"],
                tokens=row["tokens"],
                p95=display(row["p95"], 1),
                caps=row["caps"],
                time_s=display(t["total"]["mean_ms"] / 1000, 3),
            )
        )
        h = heldout["main"]["words"]["arms"][k]
        lengths = heldout["main"]["settings"][k]
        tables[5].append(
            dict(
                condition=label,
                coverage_pct=display(h["coverage"]),
                delta_pp="---" if k == "cont" else display(h["delta_pp"]),
                matches=h["matches"],
                tokens=lengths["tokens"],
                caps=lengths["caps"],
            )
        )
    return tables


def training_summary(main):
    plan = read(PLAN)
    result = check_plan(plan)
    rows = read_csv(DATA / "updates.csv")
    require(len(rows) == 3 * result["steps"], "Incomplete update records")
    for arm in ("ce", "ul", "cont"):
        history = [row for row in rows if row["arm"] == arm]
        for i, (row, block) in enumerate(zip(history, plan["steps"], strict=True), 1):
            tokens = sum(len(plan["examples"][j]["positions"]) for j in block["ce"])
            require(
                int(row["step"]) == i
                and int(row["ce"]) == len(block["ce"])
                and int(row["ce_tokens"]) == tokens
                and int(row["guard"]) == len(block["guard"])
                and int(row["negative"]) == int(arm != "ce")
                and int(row["visible"]) == (2 if arm == "cont" else 0),
                f"Incorrect training exposure for {arm} at update {i}",
            )
        metrics = dict(
            accepted=sum(float(r["scale"]) > 0 for r in history),
            negative=sum(int(r["negative"]) for r in history),
            continuation=sum(int(r["visible"]) for r in history),
        )
        require(
            all(main["table1"][arm][k] == v for k, v in metrics.items()),
            "Training summary disagrees",
        )
        result[arm] = metrics
    return result


def reproduce():
    manifest = read(DATA / "checksums.json")
    for filename, expected in manifest.items():
        require(sha(DATA / filename) == expected, f"Changed study input {filename}")
    require(len(hiertext_panel()) == 1000, "Unexpected test set")
    require(list(CONDITIONS) == list(SETTINGS), "Condition mapping changed")
    actual = [
        (int(r["round"]), int(r["rank"]), r["setting"])
        for r in read_csv(DATA / "latency.csv")
    ]
    require(actual == timing_order(transfer()), "Request sequence changed")
    main = analyze.analyze()
    timing = supplement.speed()
    h = supplement.heldout()
    stats = dict(
        textocr=main,
        timing=timing,
        heldout=h,
        paddle=paddle_summary.summarize(),
        overlap=overlap(),
        adjacent_lines=paired_lines(),
        training=training_summary(main),
        split_audit=check_split.audit(),
    )
    return paper_tables(main, timing, h), stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, help="New directory for CSV tables and full-precision JSON"
    )
    parser.add_argument(
        "--paired-data",
        type=Path,
        help="Summarize only the paired evidence from score_glm.py",
    )
    args = parser.parse_args()
    if args.paired_data:
        if args.out:
            parser.error(
                "Redirect the JSON from --paired-data to a file or use --out alone for the fixed study"
            )
        stats = {"overlap": overlap(args.paired_data)}
        if (args.paired_data / "adjacent_lines.csv").is_file():
            stats["adjacent_lines"] = paired_lines(args.paired_data)
        print(json.dumps(stats, indent=2))
        return
    tables, stats = reproduce()
    if args.out:
        args.out.mkdir(exist_ok=False, parents=True)
        for n, rows in tables.items():
            write_csv(args.out / f"table{n}.csv", rows)
        save(args.out / "results.json", stats)
    for n, rows in tables.items():
        print(f"\nTable {n}")
        print(" | ".join(rows[0]))
        for r in rows:
            print(" | ".join(map(str, r.values())))
    timing = stats["timing"]["settings"]["eos575"]
    print("\nPaired comparisons")
    print(
        json.dumps(
            dict(
                textocr=stats["textocr"]["coverage"]["w4"]["full"],
                textocr_shared=stats["textocr"]["coverage"]["w4"]["shared"],
                extra_tokens_pct=stats["textocr"]["costs"]["excess_pct"],
                time=timing["vs_cont"],
                three_images_extra_s=timing["excess_three_s"],
                rest_extra_s=timing["excess_rest_s"],
                hiertext=stats["heldout"]["main"]["words"]["diff"],
                adjacent_lines=stats["adjacent_lines"],
                overlap=stats["overlap"],
                paddle_475_to_575=stats["paddle"]["offset_steps"],
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
