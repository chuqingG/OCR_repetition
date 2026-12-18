"""Measure probability mass at the frozen bad-token and visible continuation prefixes."""

import argparse
import json
from pathlib import Path

from decoding import EOS
from prepare import ARMS, DATA, STUDY, probes, require, write_csv
from protocol import read, save, sha
from train import PLAN, build_prompt, check_plan


def selection(plan):
    chosen = {}
    for step in plan["steps"]:
        for key, i in [("bad_native", step["negative"])] + [
            ("visible_continue", i) for i in step["visible"]
        ]:
            case = plan["examples"][i]
            image = plan["images"][case["image"]]
            # The first independent content token follows a newline in each whole-image continuation.
            if key == "visible_continue" and (
                "box" in image or "input_box" in image or case["tokens"][-1] == 10
            ):
                continue
            chosen.setdefault((key, image["family"]), (image, case["tokens"]))
    for name, expected in [("bad_native", 90), ("visible_continue", 21)]:
        require(
            sum(k == name for k, _ in chosen) == expected,
            "Unexpected number of independent prefixes",
        )
    return chosen


def run(args):
    import torch

    from generate import fingerprint
    from interventions import anchor, load_model

    torch.set_num_threads(2)
    plan = read(PLAN)
    check_plan(plan)
    chosen = selection(plan)
    require(
        sha(args.model / "model.safetensors") == STUDY["weights_sha256"]
        and sha(args.model / "tokenizer.json") == STUDY["tokenizer_sha256"],
        "GLM-OCR snapshot mismatch",
    )
    args.out.mkdir(exist_ok=False, parents=True)
    folder = args.out / "tensors"
    folder.mkdir()
    adapters = {
        k: sha(args.adapters / (k + ".safetensors")) for k in ("ce", "ul", "cont")
    }
    if not args.new_adapters:
        require(
            all(
                h == STUDY["arms"][ARMS[k]]["adapter_sha256"]
                for k, h in adapters.items()
            ),
            "Wrong adapter",
        )
    files = []
    for arm in adapters:
        net, proc = load_model(args.model, args.adapters / (arm + ".safetensors"))
        if not files:
            save(
                args.out / "contract.json",
                dict(
                    study=STUDY,
                    adapters=adapters,
                    template=proc.chat_template,
                    prompt="Text Recognition:",
                    order="image first",
                    use_cache=False,
                    forward="One teacher-forced prefix, no generation",
                    train_plan=sha(PLAN),
                    code={p.name: sha(p) for p in DATA.parent.glob("*.py")},
                ),
            )
        files.append(args.out / (arm + ".jsonl"))
        with files[-1].open("x", encoding="utf-8") as f, torch.inference_mode():
            for (kind, family), (view, tokens) in chosen.items():
                prompt = build_prompt(proc, args.images, view)
                item = anchor(prompt, tokens[:-1], tokens[-1])
                item.pop("labels")
                key = fingerprint(item)
                dest = folder / (key + ".pt")
                if not dest.exists():
                    torch.save(item, dest)
                last = item["input_ids"].shape[1] - 1
                logits = (
                    net(
                        **{k: v.to("cuda:0") for k, v in item.items()},
                        use_cache=False,
                        logits_to_keep=torch.tensor([last], device="cuda:0"),
                    )
                    .logits[0, 0]
                    .float()
                )
                logp = torch.log_softmax(logits, dim=0)
                record = dict(
                    arm=ARMS[arm],
                    kind=kind,
                    view_id=family + ":original",
                    input_sha256=key,
                    target_token_id=tokens[-1],
                    target_logprob=float(logp[tokens[-1]]),
                    eos_total_logprob=float(torch.logsumexp(logp[list(EOS)], dim=0)),
                )
                f.write(json.dumps(record, allow_nan=False) + "\n")
        del net
    write_csv(args.out / "probes.csv", probes(files))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("model", "images", "adapters", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--new-adapters", action="store_true")
    run(parser.parse_args())
