"""Join the paired TextOCR review to local photographs and verified native transcripts."""

import argparse
import hashlib
import os
from html import escape
from pathlib import Path
from urllib.parse import quote

from prepare import (
    ARMS,
    DATA,
    STUDY,
    check_input,
    content,
    read_csv,
    read_jsonl,
    require,
)
from protocol import prediction_hash, sha

ORDER = ("ce", "ul", "cont")
STYLE = """
body{margin:2rem auto;padding:0 1rem;max-width:1100px;font:16px/1.5 system-ui;color:#1b3040}
article{border-top:1px solid #bbb;margin-top:2rem} a{color:#135b76}
img{display:block;max-width:100%;max-height:60vh;margin:auto}
section{display:grid;gap:1rem;grid-template-columns:repeat(3,minmax(0,1fr))}
pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:26rem;overflow:auto}
summary{cursor:pointer} span{color:#873a17}
@media(max-width:700px){section{display:block}}
"""


def triplet_hash(rows):
    # Bind grades to the image tensor and the ordered native IDs, delivered text and stops.
    key = rows[0]["input_sha256"] + "".join(prediction_hash(r) for r in rows)
    return hashlib.sha256(key.encode("ascii")).hexdigest()


def article(rank, path, rows, grades):
    parts = [
        f'<article id="r{rank}"><h2><a href="#r{rank}">Rank {rank}</a></h2>',
        f'<a href="{path}"><img src="{path}" alt="TextOCR rank {rank}" loading="lazy"></a>',
        "<section>",
    ]
    for label, r in zip(("CE", "UL", "Cont"), rows, strict=True):
        parts.append(
            f"<div><h3>{label} · {len(r['output_token_ids'])} tokens · {escape(r['stop_reason'])}</h3>"
            f"<pre>{escape(r['delivered_output'])}</pre></div>"
        )
    parts.append("</section>")
    if grades is None:
        parts.append("<span>Prediction changed. A fresh review is required.</span>")
    else:
        parts.append("<details><summary>Archived judgments relative to CE</summary>")
        for arm in ("ul", "cont"):
            items = [
                f"{k[len(arm) + 1 :]} = {v}"
                for k, v in grades.items()
                if k.startswith(arm + "_")
            ]
            parts.append(f"<p><b>{arm.upper()}</b> · {escape(' · '.join(items))}</p>")
        parts.append("</details>")
    return "".join(parts) + "</article>"


def render(args):
    panel = read_csv(DATA / "panel.csv")
    grades = {r["rank"]: r for r in read_csv(DATA / "reviews.csv")}
    keys = {r["rank"]: r for r in read_csv(DATA / "review_keys.csv")}
    require(keys.keys() == grades.keys(), "Review panel mismatch")
    streams = [read_jsonl(getattr(args, k)) for k in ORDER]
    cards = []
    exact = 0
    digest = hashlib.sha256()
    for case, *rows in zip(panel, *streams, strict=True):
        rank = case["rank"]
        fingerprint = rows[0]["input_sha256"]
        digest.update(fingerprint.encode("ascii"))
        for k, r in zip(ORDER, rows, strict=True):
            check_input(r, case, fingerprint)
            require(r["arm"] == ARMS[k], "Arm mismatch")
            content(r["output_token_ids"], r["stop_reason"])
        if rank not in grades:
            continue
        key = keys[rank]
        require(
            case["family"] == "textocr-v01:" + key["image_id"], "Wrong review image"
        )
        path = args.images / (key["image_id"] + ".jpg")
        require(sha(path) == key["source_sha256"], "Source photograph changed")
        matches = triplet_hash(rows) == key["triplet_sha256"]
        exact += int(matches)
        url = quote(Path(os.path.relpath(path, args.out.parent)).as_posix())
        cards.append(article(rank, url, rows, grades[rank] if matches else None))
    require(
        digest.hexdigest() == STUDY["ordered_input_hashes_sha256"],
        "Input tensors changed",
    )
    require(len(cards) == len(grades), "Incomplete review")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf-8") as out:
        out.write(
            f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>TextOCR paired review</title><style>{STYLE}</style><main>'
        )
        out.write(
            f"<h1>TextOCR paired review</h1><p>{exact} of {len(cards)} triplets match the archive. Open an image for the original resolution. Archived grades are provisional. Identical outputs can share an error.</p>"
        )
        out.write(
            "<p>For each comparison with CE, <b>repair</b> and <b>new</b> measure removal and introduction of unsupported content. "
            "<b>Recover</b> and <b>loss</b> concern distinct visible text. <b>Repeat_loss</b> concerns legitimate repetitions. "
            "<b>Early</b> flags omissions due to premature stopping. Keep unresolved cases separate.</p>"
        )
        out.write("\n".join(cards) + "</main></html>\n")
    print(
        f"Verified {exact} of {len(cards)} reviewed triplets. Withheld {len(cards) - exact} sets of judgments."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in (*ORDER, "images", "out"):
        parser.add_argument("--" + field, required=True, type=Path)
    render(parser.parse_args())
