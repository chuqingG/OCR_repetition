"""Recompute the TextOCR core analysis and stopping comparisons on CPU."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from decoding import CAP, GRID
from prepare import ARMS, DATA, STUDY, panel_splits, read_csv, require

SEED = 20261212
DRAWS = 5000


def intervals(values, strata):
    """Paired percentile bootstrap. Draw the original number of images per stratum."""
    rng = np.random.default_rng(SEED)
    values = np.asarray(values).reshape(len(strata), -1)
    sums = np.zeros((DRAWS, values.shape[1]))
    for group in sorted(set(strata)):
        group_ids = np.flatnonzero(strata == group)
        for first in range(0, DRAWS, 250):
            ids = rng.choice(group_ids, (250, len(group_ids)))
            sums[first : first + 250] += values[ids].sum(axis=1)
    return np.quantile(100 * sums / len(values), [0.025, 0.975], axis=0).T.tolist()


def coverage(rows, tag):
    eligible = [r for r in rows if int(r[tag + "_ref"])]
    ref, ul, cont, ul_cut, cont_cut = np.array(
        [
            [int(r[tag + "_" + k]) for k in ("ref", "ul", "cont", "ul_cut", "cont_cut")]
            for r in eligible
        ]
    ).T
    for total, cut in ((ul, ul_cut), (cont, cont_cut)):
        require(
            np.all((0 <= cut) & (cut <= total) & (total <= ref)), "Invalid hit count"
        )
    delta, shared = cont - ul, cont_cut - ul_cut
    scores = np.column_stack([delta, shared, delta - shared]) / ref[:, None]
    strata = np.array([r["stratum"] for r in eligible])
    result = dict(
        images=len(ref),
        pairs=int(ref.sum()),
        net_matches=int(delta.sum()),
        shared_matches=int(shared.sum()),
        shared_gains=int((shared > 0).sum()),
        shared_losses=int((shared < 0).sum()),
        shared_coverage={
            k: float(100 * (v / ref).mean())
            for k, v in [("ul", ul_cut), ("cont", cont_cut)]
        },
    )
    for name, point, ci in zip(
        ("full", "shared", "tail"),
        scores.mean(axis=0) * 100,
        intervals(scores, strata),
        strict=True,
    ):
        result[name] = dict(pp=float(point), ci=ci)
    if tag == "w4":
        kinds = np.array([r["ul_cont_path"] for r in eligible])
        result["paths"] = {}
        for key in ("long", "fork", "same", "short"):
            mask = kinds == key
            d = delta[mask]
            result["paths"][key] = dict(
                images=len(d),
                more=int((d > 0).sum()),
                fewer=int((d < 0).sum()),
                net=int(d.sum()),
                pp=float(100 * scores[mask, 0].sum() / len(ref)),
            )
        early = shared[(kinds == "fork") & (delta > 0)]
        result["divergent_final_gains"] = dict(
            total=len(early),
            tied=int((early == 0).sum()),
            behind=int((early < 0).sum()),
        )
    return result


def baseline(rows, arm):
    return [
        dict(
            rank=r["rank"],
            tokens=r[arm + "_tokens"],
            stop=r[arm + "_stop"],
            hits=r["w4_" + arm],
        )
        for r in rows
    ]


def summary(rows, outputs):
    require(
        [r["rank"] for r in rows] == [o["rank"] for o in outputs], "Unpaired outputs"
    )
    rates = []
    for r, o in zip(rows, outputs, strict=True):
        ref, hits = int(r["w4_ref"]), int(o["hits"])
        require(0 <= hits <= ref, "Invalid word count")
        require(
            o["stop"] in ("length", "eos")
            and 0 < int(o["tokens"]) <= CAP
            and (o["stop"] != "length" or int(o["tokens"]) == CAP),
            "Invalid stop",
        )
        if ref:
            rates.append(hits / ref)
    tokens = [int(o["tokens"]) for o in outputs]
    return dict(
        eligible=len(rates),
        targets=sum(int(r["w4_ref"]) for r in rows),
        coverage_pct=100 * sum(rates) / len(rates),
        matches=sum(int(o["hits"]) for o in outputs),
        tokens=sum(tokens),
        p95=float(np.quantile(tokens, 0.95)),
        caps=sum(o["stop"] == "length" for o in outputs),
    )


def compare(rows, outputs):
    result = summary(rows, outputs)
    deltas, strata, caps = [], [], []
    excess = 0
    for row, out in zip(rows, outputs, strict=True):
        ref = int(row["w4_ref"])
        gap = int(out["hits"]) - int(row["w4_cont"])
        if ref:
            deltas.append(gap / ref)
            strata.append(row["stratum"])
        if out["stop"] == "length":
            caps.append(int(row["rank"]))
            excess += int(out["tokens"]) - int(row["cont_tokens"])
    total = result["tokens"] - sum(int(r["cont_tokens"]) for r in rows)
    result.update(
        delta_pp=float(np.mean(deltas) * 100),
        ci=intervals(deltas, np.array(strata))[0],
        mean_absolute_pp=float(100 * np.mean(np.abs(deltas))),
        capped_ranks=caps,
        extra_on_caps=excess,
        extra_elsewhere=total - excess,
    )
    if "same_cont" in outputs[0]:
        result["exact_cont"] = sum(int(x["same_cont"]) for x in outputs)
    return result


def stopping(rows, observations):
    fit, transfer = panel_splits(rows)

    def sample(ranks):
        return [r for r in rows if int(r["rank"]) in ranks]

    calibration, test = sample(fit), sample(transfer)
    by_key = {
        (int(o["rank"]), float(o["penalty"]), float(o["offset"])): o
        for o in observations
    }
    require(len(observations) == len(by_key), "Duplicate measurements")

    def take(panel, offset, penalty=1.0):
        keys = [(int(r["rank"]), penalty, offset) for r in panel]
        require(all(k in by_key for k in keys), "Missing setting or mismatched split")
        return [by_key.pop(k) for k in keys]

    curve = {offset: summary(calibration, take(calibration, offset)) for offset in GRID}
    zero = summary(calibration, baseline(calibration, "ul"))
    require(curve[0.0] == zero, "Calibration baseline mismatch")
    target = summary(calibration, baseline(calibration, "cont"))

    def nearest(metric):
        return min(GRID, key=lambda x: (abs(curve[x][metric] - target[metric]), x))

    cost, cover = nearest("tokens"), nearest("coverage_pct")
    # Recalibration can move on a fresh model. The transfer experiment always uses the original offsets.
    settings = {"ce": baseline(test, "ce")}
    for penalty in (1.0, 1.1):
        for offset in (0.0, 4.75, 5.75):
            name = (
                "ul"
                + (f"+{offset:g}" if offset else "")
                + ("+rp" if penalty > 1 else "")
            )
            settings[name] = take(test, offset, penalty)
    require(not by_key, "Unexpected sweep rows")
    settings["cont"] = baseline(test, "cont")
    for raw, zero in zip(baseline(test, "ul"), settings["ul"], strict=True):
        require(all(raw[k] == zero[k] for k in raw), "Zero-offset replay mismatch")

    results = {name: compare(test, group) for name, group in settings.items()}
    chosen = "ul+5.75"
    plain, penalized = settings[chosen], settings[chosen + "+rp"]
    capped = results[chosen]["capped_ranks"]
    costs = []
    for group in (plain, penalized, settings["cont"]):
        part = [o for o in group if int(o["rank"]) in capped]
        costs.append(
            dict(
                tokens=sum(int(o["tokens"]) for o in part),
                hits=[int(o["hits"]) for o in part],
            )
        )
    strata = Counter()
    deficits = {}
    for r, item in zip(test, penalized, strict=True):
        gap = int(r["w4_cont"]) - int(item["hits"])
        strata[r["stratum"]] -= gap
        deficits[int(r["rank"])] = gap
    worst = max(deficits, key=deficits.get)
    ref = results["cont"]
    extra = results[chosen]["tokens"] - ref["tokens"]
    details = dict(
        excess_tokens=extra,
        excess_pct=100 * extra / ref["tokens"],
        capped_terminal_pairs={
            r["rank"]: int(r["terminal_pair_copies"])
            for r in plain
            if r["stop"] == "length"
        },
        capped_before_after_rp=costs[:2],
        cont_on_same_images=costs[2],
        largest_rp_deficit=dict(rank=worst, matches=deficits[worst]),
        rp_net_matches_by_stratum=dict(strata),
        rp_deficit=ref["matches"] - results[chosen + "+rp"]["matches"],
        original_deficit=ref["matches"] - results[chosen]["matches"],
    )
    return (
        dict(cost_offset=cost, coverage_offset=cover, cont=target, grid=curve),
        results,
        details,
    )


def analyze(data=DATA):
    panel = read_csv(DATA / "panel.csv")
    counts = read_csv(data / "counts.csv")
    require([x["rank"] for x in panel] == [x["rank"] for x in counts], "Panel mismatch")
    rows = [p | r for p, r in zip(panel, counts, strict=True)]
    table1 = {arm: summary(rows, baseline(rows, arm)) for arm in ARMS}
    metrics = {k: coverage(rows, k) for k in ("w4", "w3", "w5", "height20")}
    paths = Counter(r["ul_cont_path"] for r in rows)
    require(set(paths) <= {"long", "short", "same", "fork"}, "Unknown token relation")
    changed = len(rows) - paths["same"]
    impossible = paths["fork"] + paths["short"]
    prefix = dict(
        paths=paths,
        changed=changed,
        unreachable_at_least=impossible,
        lower_bound_pct=100 * impossible / changed if changed else None,
        normalized_forks=sum(
            r["ul_cont_path"] == r["ul_cont_simple"] == "fork" for r in rows
        ),
    )
    calibration, table4, costs = stopping(rows, read_csv(data / "offsets.csv"))
    out = dict(
        table1=table1,
        coverage=metrics,
        table3=metrics["w4"]["paths"],
        prefix=prefix,
        calibration=calibration,
        table4=table4,
        costs=costs,
    )

    # Never transfer visual labels or training results to a new set of predictions.
    if data.resolve() == DATA:
        grades = read_csv(DATA / "reviews.csv")
        require(
            len({g["rank"] for g in grades}) == len(grades)
            and {g["rank"] for g in grades} <= {r["rank"] for r in rows},
            "Invalid review ranks",
        )
        out["table2"] = {
            k: dict(Counter(r[k] for r in grades if r[k] != "identical"))
            for k in grades[0]
            if k != "rank"
        }
        out["reviewed"] = len(grades)
        changed_ranks = {
            x["rank"] for x in rows if x["ce_ul_path"] != "same" or x["ul_cont_path"] != "same"
        }
        require(changed_ranks <= {x["rank"] for x in grades}, "A changed transcript lacks review")
        repairs = [
            {int(r["rank"]) for r in grades if r[arm + "_repair"] == "high_confirmed"}
            for arm in ("ul", "cont")
        ]
        out["paired_review"] = dict(
            changed=len(changed_ranks),
            unchanged_reviewed=len(grades) - len(changed_ranks),
            unchanged_unreviewed=len(rows) - len(grades),
            shared_high_repairs=sorted(repairs[0] & repairs[1]),
            ul_loss_destinations=dict(
                Counter(
                    r["cont_loss"] for r in grades if r["ul_loss"] == "high_confirmed"
                )
            ),
        )
        for k, arm in STUDY["arms"].items():
            key = next(a for a in ARMS if ARMS[a] == k)
            table1[key].update(
                accepted=STUDY["steps"] - arm["accepted_guard_scales"]["0"],
                negative=arm["ul_exposures"],
                continuation=arm["stop_margin_exposures"],
            )
    if (data / "probes.csv").is_file():
        probes = read_csv(data / "probes.csv")
        out["probes"] = {}
        for group in sorted({x["group"] for x in probes}):
            part = [x for x in probes if x["group"] == group]
            out["probes"][group] = {
                k: dict(
                    n=len(part),
                    eos_up=sum(float(x[k + "_eos"]) > float(x["ce_eos"]) for x in part),
                    target_down=sum(
                        float(x[k + "_target"]) < float(x["ce_target"]) for x in part
                    ),
                )
                for k in ("ul", "cont")
            }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument(
        "--json",
        action="store_true",
        help="Include all tables, intervals and the calibration grid",
    )
    args = parser.parse_args()
    result = analyze(args.data)
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    for table in ("table1", "table4"):
        print(f"{table:12}  coverage    matches    tokens    caps")
        for name, s in result[table].items():
            print(
                f"{name:12} {s['coverage_pct']:8.2f}% {s['matches']:10,d} {s['tokens']:9,d} {s['caps']:7}"
            )
    macro = result["coverage"]["w4"]
    for k in ("full", "shared", "tail"):
        d = macro[k]
        print(
            f"{k:12} Cont - UL {d['pp']:+.2f} pp   95% interval [{d['ci'][0]:.2f}, {d['ci'][1]:.2f}]"
        )
    p, c = result["prefix"], result["costs"]
    print(
        f"EOS delay cannot reproduce at least {p['unreachable_at_least']}/{p['changed']} changes "
        f"({p['lower_bound_pct']:.1f}%)."
    )
    print(
        f"Coverage-selected offset vs Cont: {c['excess_pct']:+.1f}% tokens. "
        f"With repetition penalty: {c['rp_deficit']} fewer matched image-word pairs."
    )
    print(
        f"Tokens across the same capped images before/after penalty: "
        f"{[x['tokens'] for x in c['capped_before_after_rp']]}."
    )


if __name__ == "__main__":
    main()
