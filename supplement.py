"""Recompute the supplementary paired comparisons using only Python and NumPy."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from protocol import DIRECT, TARGETED

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SETTINGS = ("ce", "ul", "eos475", "eos575", "rp", "rp475", "rp575", "cont")
CAPPED = {197, 595, 839}
SEED = 20261213
DRAWS = 5000


def load(data, name, expected=None):
    path = data / name
    if expected:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f)) if name.endswith(".csv") else json.load(f)


def percentile(x):
    return np.quantile(x, [0.025, 0.975], axis=0).T.tolist()


def indices(n, strata=None):
    rng = np.random.default_rng(SEED)
    strata = np.zeros(n, dtype=int) if strata is None else np.asarray(strata)
    assert len(strata) == n
    return np.concatenate(
        [
            rng.choice(ids, size=(DRAWS, len(ids)))
            for g in sorted(set(strata))
            if (ids := np.flatnonzero(strata == g)).size
        ],
        axis=1,
    )


def shift(x, y, ids):
    """For each paired sample, recompute both means before taking their ratio."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    xbar, ybar = x[ids].mean(axis=1), y[ids].mean(axis=1)
    return dict(
        ms=float((x - y).mean()),
        ms_ci=percentile(xbar - ybar),
        relative_pct=float((x.mean() / y.mean() - 1) * 100),
        rel_ci=percentile(100 * (xbar / ybar - 1)),
    )


def timing(sample):
    x = np.asarray(sample)
    q = np.quantile(x, [0.5, 0.95, 0.99, 1.0])
    return dict(
        mean_ms=float(x.mean()),
        p50_ms=float(q[0]),
        p95_ms=float(q[1]),
        p99_ms=float(q[2]),
        max_ms=float(q[3]),
        total_s=float(x.sum() / 1000),
    )


def speed(data=DATA):
    meta = load(data, "latency_metadata.json")
    rows = load(data, "latency.csv", meta["sha256"])
    groups = {(int(r["rank"]), r["setting"], int(r["round"])): r for r in rows}
    assert len(groups) == len(rows) == 1072
    ranks = sorted({i for i, k, j in groups if j == 0})
    assert len(ranks) == 128 and meta["n_warmup"] == 16
    strata = [groups[r, "cont", 0]["stratum"] for r in ranks]
    assert sorted(Counter(strata).values()) == [32] * 4
    boot = indices(len(ranks), strata)
    on = np.array([rank in CAPPED for rank in ranks])

    def values(k, field):
        return np.array([float(groups[i, k, 0][field]) for i in ranks])

    result = {}
    for r in rows:
        total = float(r["total_ms"])
        parts = sum(float(r[k]) for k in ("pre_ms", "model_ms", "post_ms"))
        assert total > 0 and abs(total - parts) < 1e-6
    for k in SETTINGS:
        paired = [groups[r, k, 0] for r in ranks]
        if data.resolve() == DATA:
            assert {int(r["rank"]) for r in paired if r["stop_reason"] == "length"} == (
                CAPPED if k == "eos575" else set()
            )
        x, y = values(k, "total_ms"), values("cont", "total_ms")
        m, b = values(k, "model_ms"), values("cont", "model_ms")
        delta = x - y
        result[k] = dict(
            total=timing(x),
            model=timing(m),
            tokens=int(sum(values(k, "tokens"))),
            vs_cont=shift(x, y, boot),
            model_vs_cont=shift(m, b, boot),
            slower=int((x > y).sum()),
            max_rank=ranks[int(x.argmax())],
            caps=sum(r["stop_reason"] == "length" for r in paired),
            three_s=float(x[on].sum() / 1000),
            share_three_pct=float(x[on].sum() / x.sum() * 100),
            excess_s=float(delta.sum() / 1000),
            excess_three_s=float(delta[on].sum() / 1000),
            excess_rest_s=float(delta[~on].sum() / 1000),
            rest=timing(x[~on]),
        )
    loops = {}
    for i in sorted(CAPPED):
        loops[i] = {}
        for k in SETTINGS:
            part = [groups[i, k, t] for t in (0, 1, 2)]
            x = np.array([float(r["total_ms"]) for r in part])
            loops[i][k] = dict(
                first_ms=float(x[0]),
                median_ms=float(np.median(x)),
                min_ms=float(min(x)),
                max_ms=float(max(x)),
                tokens=int(part[0]["tokens"]),
            )
    return dict(
        n=len(ranks),
        requests=len(rows),
        exact=sum(r["exact_archive"] == "True" for r in rows)
        if all(r["exact_archive"] for r in rows)
        else None,
        warmup=meta["n_warmup"],
        device=meta["hardware"],
        settings=result,
        loops=loops,
        penalty_vs_plain=shift(
            values("rp575", "total_ms"), values("eos575", "total_ms"), boot
        ),
    )


def assess(rows):
    assert len({r["rank"] for r in rows}) == len(rows)

    def v(key):
        return np.array([int(r[key]) for r in rows], dtype=np.int64)

    paths = Counter(r["path"] for r in rows)
    changed = len(rows) - paths["same"]
    bound = paths["fork"] + paths["short"]
    out = dict(
        n=len(rows),
        paths=paths,
        changed=changed,
        unreachable=bound,
        lower_pct=100 * bound / changed if changed else None,
    )

    def coverage(field):
        ref = v("ref" if field == "hits" else "large")
        mask = ref > 0
        den = ref[mask]
        boot = indices(len(den))

        def scores(k):
            h = v(k + "_" + field)[mask]
            assert np.all((h >= 0) & (h <= den))
            return h

        points = {k: 100 * scores(k) / den for k in SETTINGS}
        reference = points["cont"]
        arms = {}
        for k, rate in points.items():
            d = rate - reference
            h = scores(k)
            arms[k] = dict(
                coverage=float(rate.mean()),
                matches=int(h.sum()),
                gap_matches=int((h - scores("cont")).sum()),
                delta_pp=float(d.mean()),
                ci=percentile(d[boot].mean(axis=1)),
                mean_abs_pp=float(abs(d).mean()),
                gains=int((d > 0).sum()),
                losses=int((d < 0).sum()),
            )
        suffix = "_cut" if field == "hits" else "_cut_large"
        shared = {k: v(k + suffix)[mask] for k in ("ul", "cont")}
        assert all(np.all((h >= 0) & (h <= scores(k))) for k, h in shared.items())
        full = points["cont"] - points["ul"]
        cut = 100 * (shared["cont"] - shared["ul"]) / den
        diff = {
            key: dict(pp=float(x.mean()), ci=percentile(x[boot].mean(axis=1)))
            for key, x in [("full", full), ("shared", cut), ("tail", full - cut)]
        }
        return dict(
            eligible=len(den),
            pairs=int(den.sum()),
            arms=arms,
            shared={k: float(np.mean(100 * h / den)) for k, h in shared.items()},
            shared_net=int((shared["cont"] - shared["ul"]).sum()),
            diff=diff,
        )

    out["words"] = coverage("hits")
    out["large"] = coverage("large")
    out["settings"] = {}
    total = v("cont_tokens")
    for k in SETTINGS:
        tok = v(k + "_tokens")
        cap = v(k + "_cap").astype(bool)
        assert (tok > 0).all() and (tok <= 1024).all() and (tok[cap] == 1024).all()
        extra = tok - total
        out["settings"][k] = dict(
            tokens=int(tok.sum()),
            caps=int(cap.sum()),
            p95=float(np.quantile(tok, 0.95)),
            exact_cont=int(v(k + "_equal").sum()),
            extra=int(extra.sum()),
            extra_pct=float(100 * extra.sum() / total.sum()),
            cap_extra=int(extra[cap].sum()),
            remaining_extra=int(extra[~cap].sum()),
            cap_share=float(100 * tok[cap].sum() / tok.sum()),
            cap_hit_delta=int((v(k + "_hits") - v("cont_hits"))[cap].sum()),
            capped_ranks=[int(r["rank"]) for r in rows if int(r[k + "_cap"])],
        )
    w = v("windows")
    adjacent = dict(eligible=int((w > 0).sum()), windows=int(w.sum()))
    for k in ("ul", "eos575", "rp575"):
        loss = v(k + "_none_cont_all")
        gain = v(k + "_all_cont_none")
        assert ((loss + gain) <= w).all()
        adjacent[k] = dict(
            cont_only_images=int((loss > 0).sum()),
            other_only_images=int((gain > 0).sum()),
            cont_only_pairs=int(loss.sum()),
            other_only_pairs=int(gain.sum()),
        )
    out["adjacent"] = adjacent
    return out


def diagnostics(rows, data):
    # Repeat the fixed diagnostic panel even when a new run caps on different images.
    archived = data.resolve() == DATA
    meta = load(data, "diagnostic_metadata.json")["records"] if archived else {}
    targeted = load(data, "targeted.csv", meta.get("targeted.csv"))
    caps = {(int(r["rank"]), k) for r in rows for k in SETTINGS if int(r[k + "_cap"])}
    grades = None
    if archived:
        grades = load(data, "capped_review.csv", meta["capped_review.csv"])
        assert len(caps) == len(grades) and caps == {
            (int(g["rank"]), g["condition"]) for g in grades
        }
    by_rank = {int(row["rank"]): row for row in rows}
    selected = set(TARGETED) - {4, 359}
    if archived:
        assert selected == {i for i, k in caps if k == "eos575"}
    idx = {(int(t["rank"]), t["setting"]): t for t in targeted}
    assert len(idx) == len(targeted)
    assert set(idx) == {(i, k) for i in TARGETED for k in DIRECT}
    for (i, k), t in idx.items():
        assert t["batched_tokens"] == by_rank[i][k + "_tokens"]
        assert (t["batched_stop"] == "length") == ((i, k) in caps)
        assert t["direct_stop"] in ("eos", "length")
        if t["direct_stop"] == "length":
            assert int(t["direct_tokens"]) == 1024
        if int(t["exact"]):
            assert (
                t["direct_tokens"] == t["batched_tokens"]
                and t["direct_stop"] == t["batched_stop"]
            )
    return dict(
        capped_images=len({i for i, _ in caps}),
        capped_outputs=len(caps),
        provisional_grades=dict(Counter(g["grade"] for g in grades))
        if archived
        else None,
        targeted_requests=len(targeted),
        selected_by_eos575_cap=sorted(selected),
        direct_caps_on_selected={
            k: sorted(i for i in selected if idx[i, k]["direct_stop"] == "length")
            for k in DIRECT
        },
    )


def heldout(data=DATA):
    meta = load(data, "holdout_metadata.json")

    def panel(which):
        name = "hiertext_" + which + ".csv"
        return load(data, name, meta["records"][name])

    rows = panel("test")
    assert [int(r["rank"]) for r in rows] == list(range(1, 1001))
    single = panel("singleton")
    assert [int(r["rank"]) for r in single] == list(range(1, 17))
    checks = load(data, "batch_check.csv", meta["batch_check"])
    assert len(checks) == 16 * 8
    sensitivity = {}
    for k in SETTINGS:
        part = [r for r in checks if r["setting"] == k]
        sensitivity[k] = dict(
            exact=sum(int(x["exact"]) for x in part),
            n=len(part),
            same_count=sum(int(x["hit_delta"]) == 0 for x in part),
            hits_delta=sum(int(x["hit_delta"]) for x in part),
        )
    return dict(
        main=assess(rows),
        singleton=assess(single),
        batch_subset=assess(rows[:16]),
        stability=sensitivity,
        targeted=diagnostics(rows, data)
        if data.resolve() == DATA or (data / "targeted.csv").exists()
        else None,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=("timing", "heldout", "both"), default="both")
    p.add_argument("--data", type=Path, default=DATA)
    args = p.parse_args()
    results = {}
    if args.part in ("timing", "both"):
        results["timing"] = speed(args.data)
    if args.part in ("heldout", "both"):
        results["heldout"] = heldout(args.data)
    print(json.dumps(results, ensure_ascii=False, allow_nan=False, indent=2))
