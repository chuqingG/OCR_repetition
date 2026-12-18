"""Rebuild the frozen TRAIN views from public source images and fit one matched GLM-OCR arm."""

import argparse
from collections import Counter
from functools import lru_cache
from pathlib import Path

from prepare import DATA, STUDY, read_csv, require
from protocol import read, save, sha

PLAN = DATA / "train_plan.json"


def check_plan(plan):
    """Check split isolation and the update schedule without loading a model."""
    require(
        plan["split"] == "TRAIN" and len(plan["steps"]) == STUDY["steps"],
        "Invalid training split or length",
    )
    images, examples = plan["images"], plan["examples"]
    excluded = {r["family"].split(":")[1] for r in read_csv(DATA / "panel.csv")}
    excluded.update(r["image_id"] for r in read_csv(DATA / "hiertext_panel.csv"))
    require(
        all(r["family"].split(":")[1] not in excluded for r in images),
        "Evaluation image in training plan",
    )
    require(
        len({r["sha256"] for r in images}) == len(images), "Duplicate training view"
    )
    for x in examples:
        require(
            0 <= x["image"] < len(images)
            and x["positions"]
            and x["positions"] == sorted(set(x["positions"])),
            "Bad mask",
        )
        require(
            min(x["positions"]) >= 0 and max(x["positions"]) < len(x["tokens"]),
            "Position outside sequence",
        )
        require(
            not x["hold_last"] or x["positions"][-1] == len(x["tokens"]) - 1,
            "Missing next-token target",
        )
    lanes = Counter()
    supervised = 0
    families = set()
    for step in plan["steps"]:
        require(
            len(step["ce"]) == 20
            and len(step["guard"]) == 3
            and len(step["visible"]) == 2,
            "Wrong block size",
        )
        keys = step["ce"] + step["guard"] + step["visible"] + [step["negative"]]
        require(all(0 <= j < len(examples) for j in keys), "Invalid example ID")
        for i in step["ce"]:
            x = examples[i]
            view = images[x["image"]]
            families.add(view["family"])
            lanes[view["lane"]] += 1
            supervised += len(x["positions"])
            if view["lane"] in (
                "PUBLIC_LINE",
                "PUBLIC_MULTILINE",
                "VISUALLY_ALIGNED_LOCAL_CONTENT",
            ):
                require(
                    len(x["tokens"]) - 1 not in x["positions"],
                    "Unexpected partial-image EOS supervision",
                )
        for i in [step["negative"]] + step["visible"]:
            x = examples[i]
            require(
                x["hold_last"] and len(x["positions"]) == 1, "Invalid next-token anchor"
            )
    require(
        dict(lanes) == STUDY["ce_lane"] and len(families) == STUDY["ce_families"],
        "CE schedule mismatch",
    )
    return dict(
        steps=len(plan["steps"]),
        views=len(images),
        ce_families=len(families),
        ce_exposures=dict(lanes),
        supervised_ce_tokens=supervised,
        negative_exposures=len(plan["steps"]),
        visible_exposures=2 * len(plan["steps"]),
    )


def preview(full, proc):
    """Invert GLM's merged patch layout to crop in model-input coordinates."""
    import torch
    from PIL import Image

    t, h, w = full["image_grid_thw"][0].tolist()
    require(t == 1, "Single frame expected")
    cfg = proc.image_processor
    p, m, d = cfg.patch_size, cfg.merge_size, cfg.temporal_patch_size
    pixels = full["pixel_values"].reshape(h // m, w // m, m, m, 3, d, p, p)
    image = (
        pixels[:, :, :, :, :, 0, :, :]
        .permute(4, 0, 2, 5, 1, 3, 6)
        .reshape(3, h * p, w * p)
    )
    mean = torch.tensor(cfg.image_mean).reshape(3, 1, 1)
    std = torch.tensor(cfg.image_std).reshape(3, 1, 1)
    rgb = (
        ((image.float() * std + mean) / cfg.rescale_factor)
        .round()
        .clamp(0, 255)
        .to(torch.uint8)
    )
    return Image.fromarray(rgb.permute(1, 2, 0).numpy())


def build_prompt(proc, root, view):
    from PIL import Image, ImageOps
    from generate import fingerprint
    from interventions import image_prompt

    dataset, uid = view["family"].split(":")
    paths = {
        "hiertext": f"hiertext/train/{uid}.jpg",
        "textocr-v01": f"textocr-v01/{uid}.jpg",
        "cocotext-v2": f"cocotext2014/COCO_train2014_{uid}.jpg",
    }
    with Image.open(root / paths[dataset]) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")
    if "box" in view:
        image = image.crop(view["box"])
    elif "input_box" in view:
        image = preview(image_prompt(proc, image), proc).crop(view["input_box"])
    prompt = image_prompt(proc, image)
    require(
        fingerprint(prompt) == view["sha256"],
        f"Input tensor differs for {view['family']} ({view['sha256']})",
    )
    return prompt


def blocks(proc, root, plan, steps):
    from interventions import example

    @lru_cache(maxsize=24)
    def prompt(i):
        return build_prompt(proc, root, plan["images"][i])

    def make(i):
        x = plan["examples"][i]
        item = example(prompt(x["image"]), x["tokens"], x["positions"])
        if x["hold_last"]:
            for k in ("input_ids", "attention_mask", "mm_token_type_ids"):
                item[k] = item[k][:, :-1]
        return item

    for row in plan["steps"][:steps]:
        yield dict(
            split=plan["split"],
            negative=make(row["negative"]),
            **{k: [make(i) for i in row[k]] for k in ("ce", "guard", "visible")},
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "check", "ce", "ul", "cont"))
    for name in ("model", "images", "start", "out"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--steps", type=int, default=STUDY["steps"])
    args = p.parse_args()
    plan = read(PLAN)
    print(check_plan(plan), flush=True)
    if args.action == "plan":
        return
    if not args.model or not args.images:
        p.error("Supply --images and --model")
    import torch
    from transformers import AutoProcessor

    torch.set_num_threads(2)
    require(
        sha(args.model / "tokenizer.json") == STUDY["tokenizer_sha256"],
        "Tokenizer changed",
    )
    if args.action == "check":
        proc = AutoProcessor.from_pretrained(
            args.model, local_files_only=True, trust_remote_code=False
        )
        for i, view in enumerate(plan["images"], 1):
            build_prompt(proc, args.images, view)
            if i % 500 == 0:
                print("Checked", i, flush=True)
        print("Verified all", i, "training views")
        return
    from interventions import load_model, train
    from safetensors.torch import save_file

    if not args.start or not args.out or not 1 <= args.steps <= STUDY["steps"]:
        p.error("Supply --start and --out and choose 1 to 260 updates")
    require(sha(args.start) == STUDY["start_adapter_sha256"], "Wrong starting adapter")
    require(
        sha(args.model / "model.safetensors") == STUDY["weights_sha256"],
        "Wrong backbone",
    )
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / (args.action + ".safetensors")
    meta = out.with_suffix(".json")
    require(not out.exists() and not meta.exists(), "Choose a fresh output path")
    torch.manual_seed(STUDY["torch_seed"])
    net, proc = load_model(args.model, args.start)
    scales = train(
        net,
        blocks(proc, args.images, plan, args.steps),
        args.action,
        pad=proc.tokenizer.pad_token_id,
    )
    save_file(
        {
            k: v.detach().cpu().contiguous()
            for k, v in net.named_parameters()
            if v.requires_grad
        },
        str(out),
    )
    save(
        meta,
        dict(
            arm=args.action,
            steps=args.steps,
            accepted=sum(s > 0 for s in scales),
            scales=scales,
            source={
                k: sha(DATA.parent / k)
                for k in ("interventions.py", "train.py", "generate.py", "prepare.py")
            },
            training_plan=sha(PLAN),
            adapter_sha256=sha(out),
            study=STUDY,
        ),
    )


if __name__ == "__main__":
    main()
