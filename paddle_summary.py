"""CPU-only verification of the fixed PaddleOCR-VL decoding experiment and exploratory grid."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SEED = 20261214
ARMS = {
    "base": 0,
    "eos475": 4.75,
    "eos575": 5.75,
    "rp": 0,
    "rp475": 4.75,
    "rp575": 5.75,
}


def read_csv(data, name, expected=None):
    p = data / name
    if expected:
        assert hashlib.sha256(p.read_bytes()).hexdigest() == expected
    with p.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def bootstrap(y, strata):
    generator = np.random.default_rng(SEED)
    arr = np.zeros(5000)
    for group in sorted(set(strata)):
        samples = y[strata == group]
        arr += generator.choice(samples, (5000, len(samples))).sum(axis=1)
    return np.quantile(arr / len(y), [0.025, 0.975]).tolist()


def summarize(data=DATA):
    meta = json.loads((data / "paddle_metadata.json").read_text(encoding="utf-8"))
    ranks = read_csv(DATA, "paddle_panel.csv", meta["panel"])
    rows = read_csv(data, "paddle_counts.csv", meta["counts"])
    points = read_csv(data, "paddle_grid.csv", meta["grid"])
    assert len(rows) == len(ranks) == len(set(r["rank"] for r in ranks)) == 128
    assert [r["rank"] for r in ranks] == [r["rank"] for r in rows]
    assert len(set(r["image_id"] for r in ranks)) == 128
    strata = np.array([r["stratum"] for r in ranks])
    assert sorted(Counter(strata).values()) == [32] * 4
    rank = np.array([int(r["rank"]) for r in ranks])

    def values(field):
        return np.array([int(r[field]) for r in rows])

    ref = values("ref")
    ok = ref > 0
    assert ok.sum() == 119 and ref.sum() == 1229
    assert sum(values("checked")) == 16 and (values("checked") == 2).sum() == 8
    out = dict(
        images=len(rows),
        eligible=int(ok.sum()),
        pairs=int(ref.sum()),
        direct_checks=meta["direct_checks"],
        conditions={},
        contrasts={},
        grid={},
    )

    def coverage(hits):
        return 100 * (hits[ok] / ref[ok])

    for k in ARMS:
        h, t = values(k + "_hits"), values(k + "_tokens")
        caps = values(k + "_cap").astype(bool)
        suffix = values(k + "_suffix")
        periodic = suffix > 0
        assert ((h >= 0) & (h <= ref)).all()
        assert (t[caps] == 1024).all() and (t <= 1024).all() and (t >= 1).all()
        assert (suffix[periodic] >= 128).all() and (suffix <= t).all()
        assert (values(k + "_period")[periodic] <= 16).all()
        out["conditions"][k] = dict(
            coverage=float(coverage(h).mean()),
            hits=int(h.sum()),
            tokens=int(t.sum()),
            median_tokens=float(np.median(t)),
            caps=int(caps.sum()),
            immediate_eos=int((t == 1).sum()),
            periodic=int(periodic.sum()),
            periodic_caps=int((periodic & caps).sum()),
            periodic_tokens=int(suffix.sum()),
            periodic_fraction=float(suffix.sum() / t.sum()),
            periodic_ranks=rank[periodic].tolist(),
            capped_ranks=rank[caps].tolist(),
        )

    for a, b in [
        ("base", "eos475"),
        ("base", "eos575"),
        ("rp", "rp475"),
        ("rp", "rp575"),
        ("base", "rp"),
        ("eos475", "rp475"),
        ("eos575", "rp575"),
    ]:
        x, y = values(a + "_hits"), values(b + "_hits")
        ta, tb = values(a + "_tokens"), values(b + "_tokens")
        ca, cb = values(a + "_cap").astype(bool), values(b + "_cap").astype(bool)
        dif = coverage(y) - coverage(x)
        same_rp = a in ("base", "rp") and b != "rp"
        if same_rp:
            mask = values(b + "_extended").astype(bool)
            assert (tb >= ta).all() and np.array_equal(mask, (tb > ta) | (~ca & cb))
            gain, loss = values(b + "_new"), values(b + "_lost")
        else:
            mask = np.ones(len(rows), dtype=bool)
            gain, loss = values(b + "_rp_new"), values(b + "_rp_lost")
        assert np.array_equal(y - x, gain - loss)
        extra = tb - ta
        no_new = mask & (gain == 0)
        extra_total = int(extra.sum())
        out["contrasts"][a + "_to_" + b] = dict(
            pp=float(dif.mean()),
            ci_pp=bootstrap(dif, strata[ok]),
            added_pairs=int(gain.sum()),
            lost_pairs=int(loss.sum()),
            matched_delta=int((y - x).sum()),
            gaining_images=int((gain > 0).sum()),
            losing_images=int((loss > 0).sum()),
            net_up=int((y > x).sum()),
            net_down=int((y < x).sum()),
            tokens_delta=extra_total,
            relative_pct=float(100 * extra_total / ta.sum()),
            new_caps=int((cb & ~ca).sum()),
            removed_caps=int((ca & ~cb).sum()),
            remaining_caps=int((ca & cb).sum()),
            new_cap_ranks=rank[cb & ~ca].tolist(),
            extended=int(mask.sum()) if same_rp else None,
            added_on_new_caps=int(gain[cb & ~ca].sum()),
            extending_on_eligible=int((mask & ok).sum()) if same_rp else None,
            no_new_eligible=int((no_new & ok).sum()),
            no_new_eligible_extra=int(extra[no_new & ok].sum()),
            all_eligible_extra=int(extra[ok].sum()),
            new_caps_no_new_eligible=int((no_new & ok & cb & ~ca).sum()),
            new_caps_and_new_hits=int(((gain > 0) & cb & ~ca).sum()),
            extra_new_caps=int(extra[cb & ~ca].sum()),
            extra_other=int(extra[~(cb & ~ca)].sum()),
        )
    out["offset_steps"] = {}
    for k in ("eos", "rp"):
        a, b = k + "475", k + "575"
        ta, tb = values(a + "_tokens"), values(b + "_tokens")
        ca, cb = values(a + "_cap").astype(bool), values(b + "_cap").astype(bool)
        changed = values(b + "_vs475_changed").astype(bool)
        assert np.array_equal(changed, (tb > ta) | (cb & ~ca))
        new, lost = values(b + "_vs475_new"), values(b + "_vs475_lost")
        assert np.array_equal(new - lost, values(b + "_hits") - values(a + "_hits"))
        extra = tb - ta
        out["offset_steps"][k] = dict(
            new_pairs=int(new.sum()),
            lost_pairs=int(lost.sum()),
            changed=int(changed.sum()),
            new_caps=int((cb & ~ca).sum()),
            periodic_new_caps=int((cb & ~ca & (values(b + "_suffix") > 0)).sum()),
            tokens=int(extra.sum()),
            tokens_new_caps=int(extra[cb & ~ca].sum()),
            same_sets=int(((new + lost) == 0).sum()),
        )
    grid = {
        (int(r["rank"]), float(r["penalty"]), float(r["offset"])): r for r in points
    }
    assert len(grid) == len(points) == 128 * 2 * 24
    for penalty, key in [(1.0, "base"), (1.10, "rp")]:
        table = []
        prior = np.zeros(len(rows), dtype=int)
        for step in range(24):
            offset = step / 4
            z = [grid[i, penalty, offset] for i in rank]

            def col(k):
                return np.array([int(p[k]) for p in z])

            t, h, cap, suffix = map(col, ("tokens", "hits", "cap", "suffix"))
            assert (
                (prior <= t).all()
                and ((h >= 0) & (h <= ref)).all()
                and (col("cap512") >= cap).all()
            )
            assert (t[cap == 1] == 1024).all()
            prior = t
            if offset in (0.0, 4.75, 5.75):
                k = (
                    key
                    if offset == 0
                    else ("eos" if key == "base" else "rp") + str(round(offset * 100))
                )
                for field, array in zip(
                    ("hits", "tokens", "cap", "suffix"), (h, t, cap, suffix)
                ):
                    assert np.array_equal(values(k + "_" + field), array)
                out["conditions"][k]["cap512"] = int(col("cap512").sum())
            table.append(
                dict(
                    offset=offset,
                    coverage=float(coverage(h).mean()),
                    hits=int(h.sum()),
                    tokens=int(t.sum()),
                    caps=int(cap.sum()),
                    periodic_caps=int(((suffix > 0) & (cap == 1)).sum()),
                    immediate_eos=int((t == 1).sum()),
                    caps512=int(col("cap512").sum()),
                )
            )
        out["grid"][key] = table
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    print(json.dumps(summarize(parser.parse_args().data), allow_nan=False, indent=2))
