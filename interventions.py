"""GLM-OCR inputs, adapters and the matched CE / UL / Cont update. Optional PyTorch module."""

import hashlib
import json
import math

import torch
from torch import nn
from torch.nn import functional as F

from decoding import EOS
from prepare import STUDY, require


class LoRA(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.empty(8, base.in_features, device=base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, 8, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        delta = F.linear(F.linear(x.float(), self.A), self.B)
        return self.base(x) + (16 / 8) * delta.to(x.dtype)


def load_model(path, adapter=None, device="cuda:0"):
    """Load local GLM-OCR, optionally with a study adapter."""
    from safetensors.torch import load_file
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    template = json.dumps(processor.chat_template, ensure_ascii=False, sort_keys=True)
    require(
        hashlib.sha256(template.encode("utf-8")).hexdigest() == STUDY["template_sha256"],
        "Template mismatch",
    )
    model = (
        AutoModelForImageTextToText.from_pretrained(
            path,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
            trust_remote_code=False,
            use_kernels=False,
        )
        .to(device)
        .requires_grad_(False)
    )
    if adapter is None:
        return model.eval(), processor
    for layer in model.model.language_model.layers[-12:]:
        for name in ("q_proj", "v_proj"):
            setattr(layer.self_attn, name, LoRA(getattr(layer.self_attn, name)))
    state = load_file(str(adapter))
    trainable = {k: v for k, v in model.named_parameters() if v.requires_grad}
    require(trainable.keys() == state.keys(), "Expected q/v LoRA weights in the final 12 layers")
    with torch.no_grad():
        for key, param in trainable.items():
            param.copy_(state[key])
    return model.eval(), processor


def image_prompt(processor, image):
    from PIL import ImageOps

    rgb = ImageOps.exif_transpose(image).convert("RGB")
    message = [
        {
            "role": "user",
            "content": [{"type": "image", "image": rgb}, {"type": "text", "text": "Text Recognition:"}],
        }
    ]
    values = processor.apply_chat_template(
        message, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    )
    return {k: v.bfloat16() if v.is_floating_point() else v for k, v in values.items()}


def example(prompt, tokens, positions):
    """Teacher forcing. Only verified zero-based positions in the output receive labels."""
    require(positions and all(0 <= j < len(tokens) for j in positions), "Invalid supervision")
    source = prompt["input_ids"]
    result = dict(prompt)
    result["input_ids"] = torch.cat((source, source.new_tensor([tokens])), dim=1)
    for key, value in (("attention_mask", 1), ("mm_token_type_ids", 0)):
        x = prompt[key]
        result[key] = torch.cat((x, x.new_full((1, len(tokens)), value)), dim=1)
    labels = torch.full_like(result["input_ids"][0], -100)
    for j in positions:
        labels[source.shape[1] + j] = tokens[j]
    result["labels"] = labels
    return result


def anchor(prompt, prefix, target):
    """Score only the token after the supplied causal prefix."""
    item = example(prompt, [*prefix, target], [len(prefix)])
    for k in ("input_ids", "attention_mask", "mm_token_type_ids"):
        item[k] = item[k][:, :-1]
    return item


def scores(model, items, pad):
    """Compute logits only at the supervised positions, including next-token anchors."""
    device = next(model.parameters()).device

    def batch(key, fill):
        vectors = [r[key].reshape(-1) for r in items]
        return nn.utils.rnn.pad_sequence(vectors, batch_first=True, padding_value=fill).to(device)

    inputs = {
        k: batch(k, p) for k, p in (("input_ids", pad), ("attention_mask", 0), ("mm_token_type_ids", 0))
    }
    for k in ("pixel_values", "image_grid_thw"):
        inputs[k] = torch.cat([r[k] for r in items], dim=0).to(device)
    labels = batch("labels", -100)
    i, j = torch.where(labels != -100)
    require(len(i.unique()) == len(items) and j.min().item() > 0, "Missing or unshiftable labels")
    hidden = model.model(**inputs, use_cache=False).last_hidden_state
    return model.lm_head(hidden[i, j - 1]).float(), labels[i, j], i


def unlikelihood(logits, target):
    """Stable -log(1-p_bad)."""
    idx = target[:, None]
    others = logits.scatter(1, idx, -torch.inf).logsumexp(1)
    return F.softplus(logits.gather(1, idx).squeeze(1) - others).mean()


def continuation(logits, target):
    """log(1 + 3 * (p_eos1 + p_eos2) / p_next)."""
    stop = logits[:, list(EOS)].logsumexp(1)
    visible = logits.gather(1, target[:, None]).squeeze(1)
    return F.softplus(math.log(3) + stop - visible).mean()


def guarded_step(optimizer, params, preservation_loss):
    """Project the proposed AdamW move and backtrack. Rejection keeps Adam moments."""
    loss = preservation_loss()
    gradient = torch.autograd.grad(loss, params)
    initial = [p.detach().clone() for p in params]
    optimizer.step()
    with torch.no_grad():
        delta = [p - x for p, x in zip(params, initial)]
        dot = sum((g * d).sum() for g, d in zip(gradient, delta))
        norm = sum(g.square().sum() for g in gradient)
        if dot > 0 and norm > 1e-20:
            delta = [d - g * (dot / norm) for d, g in zip(delta, gradient)]
        for scale in (1.0, 0.5, 0.25):
            for p, x, d in zip(params, initial, delta):
                p.copy_(x + scale * d)
            trial = float(preservation_loss())
            if math.isfinite(trial) and trial <= float(loss) + 0.002:
                return scale
        for p, x in zip(params, initial):
            p.copy_(x)
        return 0.0


def train(model, schedule, arm, pad=59246):
    """Fit one arm from a freshly loaded Start adapter on a stream of TRAIN steps."""
    require(arm in ("ce", "ul", "cont"), "Unknown training arm")
    torch.manual_seed(STUDY["torch_seed"])
    params = [p for p in model.train().parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=STUDY["lr"], weight_decay=0.0)
    scales = []
    for step, block in enumerate(schedule, 1):
        require(block["split"] == "TRAIN", "Evaluation data in training schedule")
        ce = sorted(block["ce"], key=lambda r: r["input_ids"].shape[-1])
        require(len(ce) == 20 and len(block["guard"]) == 3, "Unexpected exposure count")
        optimizer.param_groups[0]["lr"] = STUDY["lr"] * min(1.0, step / STUDY["warmup_updates"])
        optimizer.zero_grad(set_to_none=True)
        micro = STUDY["micro_batch"]
        for first in range(0, len(ce), micro):
            z, y, i = scores(model, ce[first : first + micro], pad)
            losses = F.cross_entropy(z, y, reduction="none")
            per_image = losses.new_zeros(micro).scatter_add_(0, i, losses) / i.bincount()
            (per_image.sum() / len(ce)).backward()
        if arm in ("ul", "cont"):
            z, y, _ = scores(model, [block["negative"]], pad)
            (STUDY["ul_weight"] * unlikelihood(z, y)).backward()

        def visible_cost(item, guard=False):
            z, y, _ = scores(model, [item], pad)
            require(not any(t in EOS for t in y.tolist()), "EOS used as a visible token")
            cost = continuation(z, y)
            return cost + F.cross_entropy(z, y) if guard else cost

        if arm == "cont":
            require(len(block["visible"]) == 2, "Expected two separate continuation anchors")
            auxiliary = torch.stack([visible_cost(x) for x in block["visible"]]).mean()
            (STUDY["stop_margin_weight"] * auxiliary).backward()
        nn.utils.clip_grad_norm_(params, STUDY["max_grad_norm"], error_if_nonfinite=True)

        def guard_loss():
            return torch.stack([visible_cost(x, True) for x in block["guard"]]).mean()

        scales.append(guarded_step(optimizer, params, guard_loss))
    return scales
