"""Optional generation from local GLM-OCR weights, study adapters and licensed TextOCR images."""

import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

import torch
from PIL import Image

from decoding import CAP, EOS, GRID, sweep
from interventions import image_prompt, load_model
from prepare import ARMS, DATA, STUDY, panel_splits, read_csv, require

# The transfer settings are locked before generation, not selected on the transfer images.
TRANSFER = (0.0, 4.75, 5.75)
FIGURE_ONE = (197, 9)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint(inputs):
    digest = hashlib.sha256()
    for key, tensor in sorted(inputs.items()):
        digest.update(f"{key}|{tensor.dtype}|{list(tensor.shape)}|".encode("utf-8"))
        digest.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("images", "model", "out"):
        parser.add_argument("--" + field, required=True, type=Path)
    parser.add_argument(
        "--adapter", type=Path, help="Required for every arm except base"
    )
    parser.add_argument("--arm", choices=("base", *ARMS), required=True)
    parser.add_argument(
        "--new-adapter",
        action="store_true",
        help="Use a retrained arm and record its actual hash",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--rank", type=int, help="Run just one panel image for a smoke test"
    )
    args = parser.parse_args()
    arm = ARMS.get(args.arm, "BASE")
    adapter_sha = None
    if args.arm == "base":
        if args.adapter or (args.rank is not None and args.rank not in FIGURE_ONE):
            parser.error("base runs Fig. 1 only (ranks 197 and 9), without an adapter")
    else:
        if not args.adapter:
            parser.error("study checkpoints require --adapter")
        adapter_sha = (
            STUDY["start_adapter_sha256"]
            if args.arm == "start"
            else STUDY["arms"][arm]["adapter_sha256"]
        )
        actual = sha(args.adapter)
        require(
            actual == adapter_sha or (args.new_adapter and args.arm != "start"),
            "Wrong study adapter",
        )
        adapter_sha = actual
    require(
        sha(args.model / "tokenizer.json") == STUDY["tokenizer_sha256"],
        "Wrong tokenizer",
    )
    require(
        sha(args.model / "model.safetensors") == STUDY["weights_sha256"],
        "Wrong backbone",
    )
    panel = read_csv(DATA / "panel.csv")
    fit, transfer = panel_splits(panel)
    if args.rank is not None:
        require(1 <= args.rank <= len(panel), "Unknown rank")
        panel = [panel[args.rank - 1]]
    elif args.arm == "base":
        panel = [panel[i - 1] for i in FIGURE_ONE]
    torch.manual_seed(20261212)
    model, processor = load_model(args.model, args.adapter, args.device)
    folder = args.out / "tensors"
    folder.mkdir(exist_ok=True, parents=True)
    source = {
        name: sha(Path(__file__).with_name(name))
        for name in ("generate.py", "interventions.py", "decoding.py", "prepare.py")
    }
    names = [args.arm]
    diagnostic = set(STUDY["diagnostic_ranks"])
    if args.arm == "ul" and (args.rank is None or args.rank in fit | diagnostic):
        names.append("calibration")
    if args.arm == "ul" and (args.rank is None or args.rank in transfer):
        names.append("transfer")
    if args.arm == "ul" and (args.rank is None or args.rank in transfer | diagnostic):
        names.append("penalty")
    with ExitStack() as stack:
        files = {
            name: stack.enter_context(
                (args.out / (name + ".jsonl")).open("x", encoding="utf-8")
            )
            for name in names
        }
        for case in panel:
            rank = int(case["rank"])
            path = args.images / (case["family"].split(":")[-1] + ".jpg")
            with Image.open(path) as image:
                tensors = image_prompt(processor, image)
            digest = fingerprint(tensors)
            require(
                int(tensors["image_grid_thw"][0, 1]) * 14 == int(case["input_height"]),
                "Scaled input changed",
            )
            local = folder / (digest + ".pt")
            if not local.exists():
                torch.save(tensors, local)
            record = dict(
                eval_rank_one_based=rank,
                family_id=case["family"],
                split="DEV",
                technical_status="OK",
                arm=arm,
                model_revision=STUDY["model_revision"],
                template_sha256=STUDY["template_sha256"],
                input_sha256=digest,
                template=processor.chat_template,
                prompt_text="Text Recognition:",
                prompt_order="image_first_then_text",
                source_sha256=source,
                adapter_sha256=adapter_sha,
                max_new_tokens=CAP,
                effective_config=dict(
                    num_beams=1, do_sample=False, eos_token_id=list(EOS)
                ),
            )
            inputs = {k: v.to(args.device) for k, v in tensors.items()}

            def emit(name, values):
                for prediction in values.get("paths", [values]):
                    ids = prediction["output_token_ids"]
                    if prediction["stop_reason"] == "eos":
                        ids = ids[:-1]
                    prediction["delivered_output"] = processor.tokenizer.decode(
                        ids,
                        skip_special_tokens=False,
                        clean_up_tokenization_spaces=False,
                    )
                files[name].write(
                    json.dumps(record | values, ensure_ascii=False) + "\n"
                )

            plain = sweep(model, inputs, (0.0,))["paths"][0]
            emit(args.arm, plain)
            if args.arm != "ul":
                continue

            def checked_sweep(offsets, penalty, direct):
                result = sweep(model, inputs, offsets, penalty)
                if direct is not None:
                    check = sweep(model, inputs, (direct,), penalty)
                    path = check["paths"][0]
                    require(
                        path == next(x for x in result["paths"] if x["bias"] == direct),
                        "Direct generation disagrees with replay",
                    )
                    result["direct_check"] = dict(path, trace=check["longest_trace"])
                return result

            if rank in fit | diagnostic:
                emit(
                    "calibration",
                    checked_sweep(GRID, 1.0, 2.0 if rank in sorted(fit)[:8] else None),
                )
            if rank in transfer:
                emit("transfer", sweep(model, inputs, TRANSFER))
            if rank in transfer | diagnostic:
                emit(
                    "penalty",
                    checked_sweep(
                        TRANSFER, 1.1, 4.75 if rank in sorted(transfer)[:8] else None
                    ),
                )


if __name__ == "__main__":
    main()
