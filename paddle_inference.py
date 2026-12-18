"""A single-model, frozen-parameter stopping check on the original 128 transfer images."""

import argparse
import csv
import hashlib
import json
import random
import re
import time
from collections import Counter
from pathlib import Path

import torch
import transformers
from PIL import Image
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    RepetitionPenaltyLogitsProcessor,
)

HERE = Path(__file__).resolve().parent
REVISION = "c58f4eb0888f3eef2be7a5e9b093476b27f4af51"
ID = "PaddlePaddle/PaddleOCR-VL-1.5"
WEIGHTS = "d557c9d8997ae57ed3b1b33bdf347be878cc335687f32ca105341c16973f8958"
PANEL = HERE / "data/paddle_panel.csv"
EOS, CAP = 2, 1024
DELAYS = [0, 4.75, 5.75]
ARMS = {1.0: ["base", "eos475", "eos575"], 1.10: ["rp", "rp475", "rp575"]}
SEED = 20261214
OPTIONS = dict(
    max_new_tokens=CAP,
    do_sample=False,
    num_beams=1,
    repetition_penalty=1.0,
    no_repeat_ngram_size=0,
    use_cache=False,
)
TEMPLATE = re.compile(
    r"<\|begin_of_sentence\|>User: <\|IMAGE_START\|>(?:<\|IMAGE_PLACEHOLDER\|>)+<\|IMAGE_END\|>OCR:\nAssistant:\n"
)


def sha(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(inputs):
    h = hashlib.sha256()
    for k, t in sorted(inputs.items()):
        h.update(f"{k}|{t.dtype}|{list(t.shape)}|".encode("utf-8"))
        h.update(t.contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def freeze(path, data):
    blob = json.dumps(
        data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
    )
    if path.exists():
        assert path.read_text(encoding="utf-8") == blob, f"Frozen file changed {path}"
    else:
        with path.open("x", encoding="utf-8") as f:
            f.write(blob)


def panel():
    with PANEL.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert (
        len(rows)
        == len({r["image_id"] for r in rows})
        == len({r["rank"] for r in rows})
        == 128
    )
    assert sorted(Counter(r["stratum"] for r in rows).values()) == [32] * 4
    checks = {}
    for s in sorted(set(r["stratum"] for r in rows)):
        for j, row in enumerate([r for r in rows if r["stratum"] == s][:2]):
            checks[int(row["rank"])] = j
    random.Random(SEED).shuffle(rows)
    return rows, checks


class Trace:
    """Last logits processor. Store the winning content choice and EOS after any RP."""

    def __init__(self):
        self.values = []

    def __call__(self, input_ids, scores):
        assert scores.dtype == torch.float32 and scores.shape[0] == 1
        eos = scores[0, EOS].clone()
        scores[0, EOS] = -torch.inf
        score, token = scores[0].max(dim=0)
        self.values.append(torch.stack([token, score, eos]))
        scores[0, EOS] = eos - DELAYS[-1]
        return scores


def replay(trace, delay):
    ids = []
    for token, score, stop in trace:
        # argmax prefers the smaller index on exact ties. Values are FP32 logits.
        if stop - delay > score or (stop - delay == score and EOS < token):
            return ids + [EOS]
        ids.append(int(token))
    assert len(ids) == CAP
    return ids


class Offset:
    def __init__(self, delay):
        self.delay = delay

    def __call__(self, input_ids, scores):
        scores[:, EOS] -= self.delay
        return scores


def predict(proc, net, inputs, rank, checks):
    n = inputs["input_ids"].shape[1]
    dev = {k: v.to("cuda:0") for k, v in inputs.items()}
    pred, paths, audit = {}, {}, {}

    def generate(rp, extra):
        procs = (
            []
            if rp == 1
            else [RepetitionPenaltyLogitsProcessor(rp, prompt_ignore_length=n)]
        )
        result = net.generate(**dev, **OPTIONS, logits_processor=procs + extra)
        ids = result[0, n:].tolist()
        assert (
            len(ids) <= CAP
            and (ids[-1] == EOS or len(ids) == CAP)
            and EOS not in ids[:-1]
        )
        return ids

    for index, (rp, names) in enumerate(ARMS.items()):
        trace = Trace()
        longest = generate(rp, [trace])
        path = torch.stack(trace.values).tolist()
        assert len(path) == len(longest) and replay(path, DELAYS[-1]) == longest
        paths[names[0]] = path
        for delay, label in zip(DELAYS, names):
            ids = replay(path, delay)
            end = ids[-1] == EOS
            content = ids[:-1] if end else ids
            assert longest[: len(content)] == content
            pred[label] = dict(
                output_token_ids=ids,
                stop_reason="eos" if end else "length",
                delivered_output=proc.decode(
                    content,
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                ),
                raw_generation=proc.decode(
                    ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
                ),
            )
        if rank in checks:
            j = (checks[rank] + index) % 2
            direct = generate(rp, [Offset(DELAYS[j])] if j else [])
            audit[names[j]] = direct
            assert direct == pred[names[j]]["output_token_ids"], (
                "Replay differs from direct generation"
            )
    return pred, paths, audit


@torch.inference_mode()
def main(args):
    rows, checks = panel()
    if args.limit:
        rows = rows[: args.limit]
        checks = {
            int(r["rank"]): checks[int(r["rank"])]
            for r in rows
            if int(r["rank"]) in checks
        }
    out = args.output
    args.tensors = out / "tensors"
    out.mkdir(exist_ok=True, parents=True)
    args.tensors.mkdir(exist_ok=True, parents=True)
    assert torch.cuda.is_available() and transformers.__version__ == "5.25.0"
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    files = {
        p.name: sha(p)
        for p in args.model.iterdir()
        if p.is_file()
        and p.suffix in {".json", ".jinja", ".model", ".safetensors"}
        and p.name != "download_receipt.json"
    }
    assert files["model.safetensors"] == WEIGHTS
    receipt = args.model / "download_receipt.json"
    if receipt.exists():
        meta = json.loads(receipt.read_text(encoding="utf-8"))
        assert meta["revision"] == REVISION and meta["model_id"] == ID
        for r in meta["files"]:
            name = Path(r["path"]).name
            if name in files:
                assert files[name] == r["sha256"]
    opts = dict(local_files_only=True, trust_remote_code=False)
    proc = AutoProcessor.from_pretrained(args.model, **opts)
    net = (
        AutoModelForImageTextToText.from_pretrained(
            args.model, dtype=torch.bfloat16, attn_implementation="sdpa", **opts
        )
        .to("cuda:0")
        .eval()
    )
    assert net.generation_config.eos_token_id == proc.tokenizer.eos_token_id == EOS
    size = dict(
        shortest_edge=proc.image_processor.size["shortest_edge"],
        longest_edge=1280 * 28 * 28,
    )
    assert size["shortest_edge"] == 112896
    contract = dict(
        model=ID,
        revision=REVISION,
        model_files=files,
        code_sha256=sha(Path(__file__)),
        panel_sha256=sha(PANEL),
        image_count=len(rows),
        prompt="OCR:",
        order="image then prompt",
        template=proc.chat_template,
        processor=proc.image_processor.to_dict(),
        size=size,
        input="One full RGB image per call. No layout or cropping. BF16 model and floating tensors.",
        generation=net.generation_config.to_dict(),
        overrides=OPTIONS,
        eos=EOS,
        offsets=DELAYS,
        arms=ARMS,
        penalty="generated tokens only, before EOS adjustment",
        seed=SEED,
        schedule=[int(r["rank"]) for r in rows],
        direct_checks=checks,
        design="All 128 original development transfer images. No calibration or training. "
        "First two ranks per stratum for direct replay checks. Compare within-model coverage, "
        "appended content, paired hits, lengths, caps and visual evidence. No latency from replay.",
        device=torch.cuda.get_device_name(0),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        transformers=transformers.__version__,
        attention="sdpa",
        batch_size=1,
    )
    freeze(out / "contract.json", contract)
    digest = sha(out / "contract.json")
    records = out / "predictions.jsonl"
    done = []
    if records.exists():
        with records.open(encoding="utf-8") as f:
            for line in f:
                prev = json.loads(line)
                assert (
                    prev["contract_sha256"] == digest
                    and prev["rank"] == contract["schedule"][len(done)]
                )
                assert prev["tensor_sha256"] == sha(
                    args.tensors / prev["input_artifact"]
                )
                done.append(prev["rank"])
    print("LOCKED", digest, "checked ranks", sorted(checks), flush=True)
    t = time.monotonic()
    for i, r in enumerate(rows):
        if i < len(done):
            continue
        rank = int(r["rank"])
        source = args.images / (r["image_id"] + ".jpg")
        assert sha(source) == r["sha256"]
        with Image.open(source) as img:
            im = img.convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": im},
                    {"type": "text", "text": "OCR:"},
                ],
            }
        ]
        x = proc.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"images_kwargs": {"size": size}},
        )
        x = {
            k: v.to(dtype=torch.bfloat16) if v.is_floating_point() else v
            for k, v in x.items()
        }
        prompt = x["input_ids"][0].tolist()
        assert TEMPLATE.fullmatch(
            proc.tokenizer.decode(prompt, skip_special_tokens=False)
        )
        key = fingerprint(x)
        artifact = args.tensors / (key + ".pt")
        if artifact.exists():
            assert (
                fingerprint(torch.load(artifact, weights_only=True, map_location="cpu"))
                == key
            )
        else:
            temp = artifact.with_suffix(".pt.part")
            torch.save(x, temp)
            temp.replace(artifact)
        pred, trace, direct = predict(proc, net, x, rank, checks)
        row = dict(
            rank=rank,
            image_id=r["image_id"],
            source_sha256=r["sha256"],
            input_ids=prompt,
            input_sha256=key,
            input_artifact=artifact.name,
            tensor_sha256=sha(artifact),
            code_sha256=contract["code_sha256"],
            contract_sha256=digest,
            predictions=pred,
            traces=trace,
            direct=direct,
            technical_status="OK",
        )
        with records.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        print(
            i + 1,
            rank,
            [len(p["output_token_ids"]) for p in pred.values()],
            round(time.monotonic() - t, 1),
            flush=True,
        )
    freeze(
        out / "done.json", dict(n=len(rows), contract=digest, predictions=sha(records))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("images", "model", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--limit", type=int, help="Smoke test the first N images of the fixed schedule"
    )
    args = p.parse_args()
    if args.limit is not None and not 1 <= args.limit <= 128:
        p.error("--limit must be between 1 and 128")
    main(args)
