"""Reduce local PaddleOCR-VL trajectories and TextOCR v0.1 annotations to paired counts."""

import argparse
import csv
import json
import re
import unicodedata
from collections import Counter
from hashlib import file_digest
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
EOS = 2
CAP = 1024
WORD = re.compile(r"[^\W_]+")
ARMS = {
    "base": 0,
    "eos475": 4.75,
    "eos575": 5.75,
    "rp": 0,
    "rp475": 4.75,
    "rp575": 5.75,
}
VAL_SHA = "0d04c1c9f5ba99e90be5b0df9ab34f6237b3fbc55443f263133d5c49b6435918"


def sha(p):
    with p.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def norm(s):
    return unicodedata.normalize("NFKC", s).casefold()


def target_words(val, uid):
    strings = [
        norm(val["anns"][i]["utf8_string"]).strip() for i in val["imgToAnns"][uid]
    ]
    return {
        w
        for w in strings
        if WORD.fullmatch(w) and len(w) >= 4 and any(c.isalpha() for c in w)
    }


def periodic_suffix(ids):
    """Longest exact terminal run of complete blocks with period 1 to 16, minimum 8 copies."""
    best = (0, 0)
    for p in range(1, 17):
        length = len(ids)
        unit = ids[length - p :]
        start = length - p
        while start >= p and ids[start - p : start] == unit:
            start -= p
        span = length - start
        if span >= max(128, p * 8) and span > best[0]:
            best = span, p
    return best


def replay(trace, delta):
    tokens = []
    for token, score, eos in trace:
        assert int(token) == token and token != EOS
        if eos - delta > score or (eos - delta == score and EOS < token):
            return tokens + [EOS]
        tokens.append(int(token))
    assert len(tokens) == CAP
    return tokens


def reduce_one(row, truth, tokenizer):
    r = dict(rank=row["rank"], ref=len(truth), checked=len(row["direct"]))
    words, ids = {}, {}
    for k, delta in ARMS.items():
        arm = "rp" if k.startswith("rp") else "base"
        p = row["predictions"][k]
        path = row["traces"][arm]
        tokens = p["output_token_ids"]
        assert tokens == replay(path, delta) and len(tokens) <= CAP
        if k in row["direct"]:
            assert tokens == row["direct"][k]
        end = tokens[-1] == EOS
        assert p["stop_reason"] == ("eos" if end else "length") and (
            end or len(tokens) == CAP
        )
        body = tokens[:-1] if end else tokens
        assert EOS not in body
        assert (
            tokenizer.decode(
                body, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            == p["delivered_output"]
        )
        assert (
            tokenizer.decode(
                tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            == p["raw_generation"]
        )
        ids[k] = body
        words[k] = truth & set(WORD.findall(norm(p["delivered_output"])))
        r[k + "_hits"] = len(words[k])
        r[k + "_tokens"] = len(tokens)
        r[k + "_cap"] = int(not end)
        r[k + "_suffix"], r[k + "_period"] = periodic_suffix(body)
        if k == arm:
            r[k + "_margin"] = (path[len(body)][2] - path[len(body)][1]) if end else ""
            r[k + "_empty"] = int(not body)
    for k in ARMS:
        parent = "rp" if k.startswith("rp") else "base"
        assert ids[k][: len(ids[parent])] == ids[parent]
        if k.endswith("575"):
            other = k.replace("575", "475")
            assert ids[k][: len(ids[other])] == ids[other]
            r[k + "_vs475_new"] = len(words[k] - words[other])
            r[k + "_vs475_lost"] = len(words[other] - words[k])
            r[k + "_vs475_changed"] = int(ids[k] != ids[other])
        r[k + "_extended"] = int(len(ids[k]) > len(ids[parent]))
        r[k + "_new"] = len(words[k] - words[parent])
        r[k + "_lost"] = len(words[parent] - words[k])
        if k.startswith("rp"):
            plain = "eos" + k[2:] if k != "rp" else "base"
            r[k + "_rp_lost"] = len(words[plain] - words[k])
            r[k + "_rp_new"] = len(words[k] - words[plain])
    return r


def grid_for_image(row, truth, tokenizer):
    # Exploratory. No offset is selected from these observations.
    for arm in ("base", "rp"):
        path = row["traces"][arm]
        prev = []
        for j in range(24):
            delta = j / 4
            raw = replay(path, delta)
            end = raw[-1] == EOS
            body = raw[:-1] if end else raw
            assert body[: len(prev)] == prev
            prev = body
            text = tokenizer.decode(
                body, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            hits = len(truth & set(WORD.findall(norm(text))))
            run = periodic_suffix(body)[0] if len(body) >= 128 else 0
            yield dict(
                rank=row["rank"],
                penalty=1.10 if arm == "rp" else 1.0,
                offset=delta,
                tokens=len(raw),
                hits=hits,
                cap=int(not end),
                suffix=run,
                cap512=int(len(body) >= 512),
            )


def collect(out, model, annotations, destination):
    from transformers import AutoTokenizer

    contract_file = out / "contract.json"
    events = out / "predictions.jsonl"
    end = read(out / "done.json")
    c = read(contract_file)
    assert end["contract"] == sha(contract_file) and end["predictions"] == sha(events)
    assert c["panel_sha256"] == sha(DATA / "paddle_panel.csv") and c["code_sha256"] in {
        sha(HERE / "paddle_inference.py"),
        json.loads((DATA / "paddle_metadata.json").read_text(encoding="utf-8"))[
            "runner"
        ],
    }
    assert (
        sha(annotations) == VAL_SHA
        and c["eos"] == EOS
        and c["overrides"]["max_new_tokens"] == CAP
    )
    assert sha(model / "tokenizer.json") == c["model_files"]["tokenizer.json"]
    proc = AutoTokenizer.from_pretrained(
        model, local_files_only=True, trust_remote_code=False
    )
    val = read(annotations)
    with (DATA / "paddle_panel.csv").open(encoding="utf-8", newline="") as f:
        panel = {int(x["rank"]): x for x in csv.DictReader(f)}
    rows, grid = [], []
    checks = Counter()
    with events.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            rank = row["rank"]
            assert c["schedule"][i] == rank and row["technical_status"] == "OK"
            assert (
                row["contract_sha256"] == end["contract"]
                and row["code_sha256"] == c["code_sha256"]
            )
            assert (
                row["image_id"] == panel[rank]["image_id"]
                and row["source_sha256"] == panel[rank]["sha256"]
            )
            assert (str(rank) in c["direct_checks"]) == bool(row["direct"])
            checks.update(row["direct"].keys())
            truth = target_words(val, row["image_id"])
            rows.append(reduce_one(row, truth, proc))
            grid.extend(grid_for_image(row, truth, proc))
    assert len(rows) == len({r["rank"] for r in rows}) == len(panel) == end["n"] == 128
    assert checks == {"base": 4, "eos475": 4, "rp": 4, "rp475": 4}
    rows.sort(key=lambda r: r["rank"])
    destination.mkdir(exist_ok=False, parents=True)
    path = destination / "paddle_counts.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    curves = destination / "paddle_grid.csv"
    assert len(grid) == 128 * 48
    with curves.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(grid[0]))
        writer.writeheader()
        writer.writerows(
            sorted(grid, key=lambda x: (x["rank"], x["penalty"], x["offset"]))
        )
    meta = dict(
        grid=sha(curves),
        panel=c["panel_sha256"],
        counts=sha(path),
        raw=end,
        direct_checks=checks,
        model=c["model"],
        revision=c["revision"],
        runner=c["code_sha256"],
        collector=sha(Path(__file__)),
        annotations=VAL_SHA,
        torch=c["torch"],
        transformers=c["transformers"],
        suffix_rule="Exploratory screen for an exact trailing run of at least 128 content tokens, "
        "made of at least 8 copies of a block of 1 to 16 native tokens. Excludes EOS.",
    )
    (destination / "paddle_metadata.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("predictions", "model", "annotations", "destination"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    collect(args.predictions, args.model, args.annotations, args.destination)
