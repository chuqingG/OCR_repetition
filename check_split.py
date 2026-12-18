"""Check the fixed HierText test sample against stored fingerprints and optional source data."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from prepare import DATA, read_csv, require
from protocol import hiertext_panel, read


def fingerprints(path):
    from PIL import Image, ImageOps

    with Image.open(path) as f:
        image = ImageOps.exif_transpose(f).convert("RGB")
    pixels = hashlib.sha256(
        f"RGB:{image.width}:{image.height}:".encode("utf-8") + image.tobytes()
    ).hexdigest()
    gray = image.convert("L")
    d = np.asarray(gray.resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    dh = "".join("1" if x else "0" for x in (d[:, 1:] > d[:, :-1]).ravel())
    p = np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS), dtype=float)
    basis = np.cos(
        np.pi * (2 * np.arange(32)[None, :] + 1) * np.arange(8)[:, None] / 64
    )
    basis[0] /= np.sqrt(2)
    coefficients = (basis @ p @ basis.T).ravel()
    ph = "".join("1" if x else "0" for x in coefficients > np.median(coefficients[1:]))
    return pixels, f"{int(ph, 2):016x}", f"{int(dh, 2):016x}"


def verify(rows, images):
    for r in rows:
        uid = r["image_id"]
        group = r["source"]
        if group.startswith("HierText-"):
            path = images / "hiertext" / group.split("-")[1] / (uid + ".jpg")
        elif group.startswith("cocotext"):
            path = images / "cocotext2014" / f"COCO_train2014_{int(uid):012d}.jpg"
        else:
            path = images / "textocr-v01" / (uid + ".jpg")
        require(
            fingerprints(path) == (r["pixel_sha256"], r["phash64"], r["dhash64"]),
            f"Fingerprint mismatch for {path}",
        )


def audit(images=None, textocr=None):
    rows = read_csv(DATA / "overlap_hashes.csv")
    test = [r for r in rows if r["source"] == "HierText-test"]
    other = [r for r in rows if r["source"] != "HierText-test"]
    ids = {r["image_id"] for r in test}
    require(
        len(test) == 1000 and ids == {r["image_id"] for r in hiertext_panel()},
        "Incomplete test hashes",
    )
    expected = read(DATA / "holdout_metadata.json")["audit"]
    counts = Counter(r["source"] for r in other)
    require(counts == expected["compared"], "Incomplete comparison hashes")
    require(ids.isdisjoint(r["image_id"] for r in other), "Shared source ID")
    pixels = {r["pixel_sha256"] for r in other}
    require(pixels.isdisjoint(r["pixel_sha256"] for r in test), "Exact pixel match")

    def column(key):
        return np.asarray([int(r[key], 16) for r in other], dtype=np.uint64)

    ph, dh = column("phash64"), column("dhash64")
    for r in test:
        near = (np.bitwise_count(ph ^ np.uint64(int(r["phash64"], 16))) <= 6) & (
            np.bitwise_count(dh ^ np.uint64(int(r["dhash64"], 16))) <= 6
        )
        require(not near.any(), f"Possible duplicate of {r['image_id']}")
    if images:
        verify(rows, images)
    if textocr:
        for part in ("train", "val"):
            all_ids = set(read(textocr / f"TextOCR_0.1_{part}.json")["imgs"])
            require(
                len(all_ids) == expected[f"TextOCR_{part}_source_count"]
                and ids.isdisjoint(all_ids),
                "TextOCR split mismatch",
            )
    return dict(
        held_out=len(test),
        compared=dict(counts),
        shared_ids=0,
        exact_pixels=0,
        dual_hash_matches=0,
        full_textocr_ids_checked=bool(textocr),
        source_pixels_rebuilt=bool(images),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--images", type=Path, help="Recompute all fingerprints from unpacked images"
    )
    parser.add_argument(
        "--textocr",
        type=Path,
        help="Also compare all IDs in the official train and val JSONs",
    )
    parser.add_argument(
        "--hiertext",
        type=Path,
        help="Reconstruct the frozen panel from official test annotations",
    )
    args = parser.parse_args()
    if args.hiertext:
        from score_glm import verify_panel

        refs = verify_panel(args.hiertext)
        for (words, large, adj), row in zip(
            refs, read_csv(DATA / "hiertext_test.csv"), strict=True
        ):
            require(
                (len(words), len(large), len(adj))
                == tuple(int(row[k]) for k in ("ref", "large", "windows")),
                "Reference mismatch",
            )
        print(
            "All HierText test IDs, reference counts, large-word counts and line-pair counts match."
        )
    print(json.dumps(audit(args.images, args.textocr), indent=2))
