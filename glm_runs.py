"""Run the held-out HierText comparison or direct batch-one TextOCR timing."""

import argparse
import hashlib
import io
import json
import time
from pathlib import Path

import torch
import transformers
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from transformers import RepetitionPenaltyLogitsProcessor

from decoding import CAP, EOS, replay
from generate import fingerprint
from interventions import image_prompt, load_model
from prepare import ARMS, DATA, STUDY, read_csv, require
from protocol import (
    DIRECT,
    SEED,
    SETTINGS,
    TARGETED,
    WARM,
    hiertext_panel,
    prediction_hash,
    save,
    sha,
    timing_order,
    transfer,
)

BATCH = 16
TRAJECTORIES = {
    "ce": ["ce"],
    "cont": ["cont"],
    "delay": ["ul", "eos475", "eos575"],
    "penalty": ["rp", "rp475", "rp575"],
}
CFG = dict(
    max_new_tokens=CAP,
    do_sample=False,
    num_beams=1,
    repetition_penalty=1.0,
    no_repeat_ngram_size=0,
)


class Delay:
    def __init__(self, delta):
        self.delta = delta

    def __call__(self, input_ids, scores):
        for token in EOS:
            scores[:, token].sub_(self.delta)
        return scores


def processors(prompt_length, offset, rp):
    options = []
    if rp != 1.0:
        options.append(
            RepetitionPenaltyLogitsProcessor(rp, prompt_ignore_length=prompt_length)
        )
    if offset:
        options.append(Delay(offset))
    return options


class Trace:
    def __init__(self, bias):
        self.bias = bias
        self.values = []

    def __call__(self, input_ids, scores):
        assert scores.dtype == torch.float32
        saved = scores[:, list(EOS)]
        stop, j = saved.max(1)
        scores[:, list(EOS)] = -torch.inf
        score, word = scores.max(1)
        self.values.append(torch.stack((word, score, j, stop), dim=1))
        scores[:, list(EOS)] = saved - self.bias
        return scores


def collate(items):
    result = {}
    for k, pad in (
        ("input_ids", EOS[0]),
        ("attention_mask", 0),
        ("mm_token_type_ids", 0),
    ):
        tensors = [x[k][0] for x in items]
        result[k] = pad_sequence(
            tensors, batch_first=True, padding_value=pad, padding_side="left"
        )
    for k in ("image_grid_thw", "pixel_values"):
        result[k] = torch.cat([x[k] for x in items], dim=0)
    assert result["attention_mask"][:, -1].all()
    return {k: v.to("cuda:0") for k, v in result.items()}


def records(net, proc, tensors, settings):
    prompt_size = tensors["input_ids"].shape[1]
    _, delay, rp = SETTINGS[settings[-1]]
    extra = processors(prompt_size, 0.0 if len(settings) > 1 else delay, rp)
    if len(settings) > 1:
        trace = Trace(delay)
        extra.append(trace)
    result = net.generate(**tensors, **CFG, logits_processor=extra)
    seq = result[:, prompt_size:].tolist()
    if len(settings) > 1:
        traces = torch.stack(trace.values, dim=1).tolist()
    output = []
    for i, tokens in enumerate(seq):
        end = next((j + 1 for j, t in enumerate(tokens) if t in EOS), len(tokens))
        ids = tokens[:end]
        stop = "eos" if ids[-1] in EOS else "length"
        require(stop == "eos" or len(ids) == CAP, "Incomplete generation")
        row = {"predictions": {}}
        if len(settings) > 1:
            row["trace"] = [
                [int(w), a, EOS[int(j)], b] for w, a, j, b in traces[i][:end]
            ]
        for name in settings:
            if len(settings) > 1:
                path, reason = replay(row["trace"], SETTINGS[name][1])
            else:
                path, reason = ids, stop
            if name == settings[-1]:
                require(
                    (path, reason) == (ids, stop),
                    "Longest path and native sequence disagree",
                )
            body = path[:-1] if reason == "eos" else path
            text = proc.tokenizer.decode(
                body, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            row["predictions"][name] = dict(
                output_token_ids=path, stop_reason=reason, delivered_output=text
            )
        output.append(row)
    return output


def append(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    stream.flush()


def save_tensor(folder, inputs, expected):
    require(fingerprint(inputs) == expected, "Unexpected image tensor")
    path = folder / "tensors" / (expected + ".pt")
    if not path.exists():
        torch.save(inputs, path)
    return path


def heldout(args, models, proc, spec):
    rows = hiertext_panel()[: args.limit]
    folder = args.out
    with (folder / "inputs.jsonl").open("x", encoding="utf-8") as stream:
        for row in rows:
            path = args.images / (row["image_id"] + ".jpg")
            require(sha(path) == row["sha256"], "Wrong HierText image")
            with Image.open(path) as picture:
                inputs = image_prompt(proc, picture)
            tensor = save_tensor(folder, inputs, row["input_sha256"])
            record = dict(
                rank=int(row["rank"]),
                family_id="hiertext:" + row["image_id"],
                split="TEST",
                source_sha256=row["sha256"],
                input_sha256=row["input_sha256"],
                grid=inputs["image_grid_thw"][0].tolist(),
                input_tokens=inputs["input_ids"].shape[1],
                input_artifact=str(tensor.relative_to(folder)),
                tensor_sha256=sha(tensor),
            )
            require(
                record["input_tokens"] == int(row["tokens"])
                and record["grid"][1] * 14 == int(row["height"]),
                "Wrong grid",
            )
            append(stream, record)
    order = [
        int(r["rank"])
        for r in sorted(rows, key=lambda r: (-int(r["tokens"]), int(r["rank"])))
    ]
    batches = [order[i : i + BATCH] for i in range(0, len(order), BATCH)]
    singles = list(range(1, min(len(rows), 16) + 1))
    spec.update(
        dataset="HierText official test",
        inputs=sha(folder / "inputs.jsonl"),
        batches=batches,
        sensitivity_singleton_ranks=singles,
        trajectories=TRAJECTORIES,
    )
    save(folder / "contract.json", spec)
    digest = sha(folder / "contract.json")
    for dest, groups in [
        (folder, batches),
        (folder / "singleton", [[i] for i in singles]),
    ]:
        dest.mkdir(exist_ok=True)
        with (dest / "predictions.jsonl").open("x", encoding="utf-8") as stream:
            for b, ranks in enumerate(groups, 1):
                batch, items = [], []
                for rank in ranks:
                    row = rows[rank - 1]
                    tensor = folder / "tensors" / (row["input_sha256"] + ".pt")
                    x = torch.load(tensor, map_location="cpu", weights_only=True)
                    require(fingerprint(x) == row["input_sha256"], "Changed tensor")
                    items.append(x)
                    batch.append(
                        dict(
                            rank=rank,
                            family_id="hiertext:" + row["image_id"],
                            split="TEST",
                            input_sha256=row["input_sha256"],
                            batch=b,
                            technical_status="OK",
                            contract_sha256=digest,
                            predictions={},
                            traces={},
                        )
                    )
                block = collate(items)
                for kind, names in TRAJECTORIES.items():
                    net = models[SETTINGS[names[0]][0]]
                    for row, result in zip(
                        batch, records(net, proc, block, names), strict=True
                    ):
                        row["predictions"].update(result["predictions"])
                        if "trace" in result:
                            row["traces"][kind] = result["trace"]
                for row in batch:
                    append(stream, row)
                print(dest.name, b, len(groups), flush=True)
        save(
            dest / "done.json",
            dict(contract=digest, sha256=sha(dest / "predictions.jsonl")),
        )


def targeted(args, models, proc, spec):
    """Recheck the same seven fixed images one by one, independently of the main panel."""
    panel = hiertext_panel()
    selected = TARGETED[: args.limit]
    spec.update(
        selection=selected, conditions=DIRECT, dataset="HierText post hoc diagnostic"
    )
    save(args.out / "contract.json", spec)
    digest = sha(args.out / "contract.json")
    with (args.out / "direct.jsonl").open("x", encoding="utf-8") as f:
        for rank in selected:
            row = panel[rank - 1]
            path = args.images / (row["image_id"] + ".jpg")
            require(sha(path) == row["sha256"], "Wrong diagnostic image")
            with Image.open(path) as photo:
                x = image_prompt(proc, photo)
            save_tensor(args.out, x, row["input_sha256"])
            block = collate([x])
            for key in DIRECT:
                result = records(models[SETTINGS[key][0]], proc, block, [key])[0][
                    "predictions"
                ][key]
                append(
                    f,
                    dict(
                        rank=rank,
                        setting=key,
                        input_sha256=row["input_sha256"],
                        contract_sha256=digest,
                        technical_status="OK",
                        **result,
                    ),
                )
            print("Direct check", rank, flush=True)
    save(
        args.out / "done.json",
        dict(
            n=len(selected) * len(DIRECT),
            sha256=sha(args.out / "direct.jsonl"),
            contract=digest,
        ),
    )


def latency(args, models, proc, spec):
    folder = args.out
    panel = read_csv(DATA / "panel.csv")
    hashes = {int(r["rank"]): r for r in read_csv(DATA / "timing_hashes.csv")}
    ranks = transfer()[: args.limit]
    plan = timing_order(transfer())
    if args.limit is not None:
        plan = [x for x in plan if x[1] in ranks and x[0] == 0]
    spec.update(
        dataset="TextOCR-v0.1 DEV transfer128",
        batch=1,
        schedule=plan,
        warmup=WARM,
        protocol="Synchronized single-image requests. Time from cached JPEG bytes to delivered text. "
        "Exclude model loading, disk, validation and logging. Round 0 for panel statistics.",
    )
    save(folder / "contract.json", spec)
    digest = sha(folder / "contract.json")
    cache = {}
    for i in list(WARM) + ranks:
        filename = panel[i - 1]["family"].split(":")[1] + ".jpg"
        cache[i] = (args.images / filename).read_bytes()
        require(
            hashlib.sha256(cache[i]).hexdigest() == hashes[i]["sha256"],
            "Wrong TextOCR image",
        )

    def run(rank, name):
        arm, offset, rp = SETTINGS[name]
        net = models[arm]
        torch.cuda.synchronize()
        t0 = time.perf_counter_ns()
        with Image.open(io.BytesIO(cache[rank])) as img:
            inputs = image_prompt(proc, img)
        n = inputs["input_ids"].shape[1]
        dev = {k: v.to("cuda:0") for k, v in inputs.items()}
        torch.cuda.synchronize()
        t1 = time.perf_counter_ns()
        out = net.generate(**dev, **CFG, logits_processor=processors(n, offset, rp))
        torch.cuda.synchronize()
        t2 = time.perf_counter_ns()
        ids = out[0, n:].tolist()
        eos = ids[-1] in EOS
        text = proc.tokenizer.decode(
            ids[:-1] if eos else ids,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        t3 = time.perf_counter_ns()
        case = hashes[rank]
        require(fingerprint(inputs) == case["input_sha256"], f"Image changed: {rank}")
        require(eos or len(ids) == CAP, "Incomplete request")
        result = dict(
            output_token_ids=ids,
            delivered_output=text,
            stop_reason="eos" if eos else "length",
        )
        tensor = save_tensor(folder, inputs, case["input_sha256"])
        match = prediction_hash(result) == case[name] if rank in ranks else None
        return dict(
            rank=rank,
            setting=name,
            arm=arm,
            **result,
            tokens=len(ids),
            exact_archive=match,
            input_sha256=case["input_sha256"],
            input_artifact=str(tensor.relative_to(folder)),
            model_ms=(t2 - t1) / 1e6,
            pre_ms=(t1 - t0) / 1e6,
            post_ms=(t3 - t2) / 1e6,
            total_ms=(t3 - t0) / 1e6,
            contract_sha256=digest,
            source_sha256=spec["code"][Path(__file__).name],
            technical_status="OK",
            family_id=panel[rank - 1]["family"],
        )

    with (folder / "warmup.jsonl").open("x", encoding="utf-8") as stream:
        for rank in WARM:
            for name in SETTINGS:
                append(stream, run(rank, name))
    with (folder / "requests.jsonl").open("x", encoding="utf-8") as stream:
        for step, (rep, rank, name) in enumerate(plan, 1):
            append(stream, dict(run(rank, name), round=rep, step=step))
            if step % 8 == 0:
                print(step, len(plan), flush=True)
    save(
        folder / "done.json",
        dict(contract_sha256=digest, file_sha256=sha(folder / "requests.jsonl")),
    )


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment", choices=("hiertext", "latency", "targeted"))
    for name in ("model", "images", "adapters", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument(
        "--limit",
        type=int,
        help="Smoke test on a prefix of the panel. Excluded from the full analysis.",
    )
    p.add_argument(
        "--new-adapters",
        action="store_true",
        help="Measure a retrained set with different hashes.",
    )
    args = p.parse_args()
    if (
        args.limit is not None
        and not 1
        <= args.limit
        < (
            {"hiertext": 1000, "latency": 128, "targeted": len(TARGETED)}[
                args.experiment
            ]
        )
    ):
        p.error("For all images, omit --limit")
    require(torch.cuda.is_available(), "Use a CUDA device")
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    require(
        sha(args.model / "model.safetensors") == STUDY["weights_sha256"],
        "Wrong GLM-OCR model",
    )
    require(
        sha(args.model / "tokenizer.json") == STUDY["tokenizer_sha256"],
        "Wrong GLM-OCR tokenizer",
    )
    nets, adapters = {}, {}
    for arm in ("ul", "ce", "cont"):
        path = args.adapters / (arm + ".safetensors")
        adapters[arm] = sha(path)
        if not args.new_adapters:
            require(
                adapters[arm] == STUDY["arms"][ARMS[arm]]["adapter_sha256"],
                "Wrong adapter",
            )
        nets[arm], proc = load_model(args.model, path)
        require(
            nets[arm].generation_config.eos_token_id == list(EOS)
            and nets[arm].generation_config.pad_token_id == EOS[0],
            "EOS mismatch",
        )
    spec = dict(
        archive=STUDY,
        adapters=adapters,
        seed=SEED,
        settings=SETTINGS,
        smoke=args.limit is not None,
        code={p.name: sha(p) for p in DATA.parent.glob("*.py")},
        prompt="Text Recognition:",
        order="image first",
        template=proc.chat_template,
        overrides=CFG,
        precision="BF16 backbone, FP32 LoRA",
        generation=nets["ul"].generation_config.to_dict(),
        hardware=dict(
            gpu=torch.cuda.get_device_name(0),
            pytorch=torch.__version__,
            cuda=torch.version.cuda,
            transformers=transformers.__version__,
            cpu_threads=2,
        ),
    )
    args.out.mkdir(exist_ok=False, parents=True)
    (args.out / "tensors").mkdir()
    {"hiertext": heldout, "latency": latency, "targeted": targeted}[args.experiment](
        args, nets, proc, spec
    )


if __name__ == "__main__":
    main()
