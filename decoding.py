"""Greedy stopping interventions. Replaying recorded competition scores needs no model."""

import math

EOS = (59246, 59253)
CAP = 1024
GRID = tuple(i / 4 for i in range(25))


def replay(trace, offset, cap=CAP):
    """Stop at the first winning EOS. A tie goes to the smaller vocabulary ID."""
    if not math.isfinite(offset) or offset < 0 or not 0 < len(trace) <= cap:
        raise ValueError("Invalid offset or trace length")
    ids = []
    for word, score, stop, stop_score in trace:
        if stop not in EOS or word in EOS or not all(map(math.isfinite, (score, stop_score))):
            raise ValueError("Invalid token competition")
        if stop_score - offset > score or (stop_score - offset == score and stop < word):
            return ids + [stop], "eos"
        ids.append(word)
    if len(ids) != cap:
        raise ValueError("Trace ended before the requested stopping point")
    return ids, "length"


class EOSOffset:
    """A Transformers logits processor for one greedy sequence at a time."""

    def __init__(self, offset):
        self.offset = offset
        self.steps = []

    def __call__(self, input_ids, scores):
        if scores.shape[0] != 1:
            raise ValueError("Expected one image")
        old = scores[0, list(EOS)]
        stop_score, j = old.max(0)
        scores[0, list(EOS)] = -math.inf
        score, word = scores[0].max(0)
        self.steps.append((word.item(), score.item(), EOS[j.item()], stop_score.item()))
        scores[0, list(EOS)] = old - self.offset
        return scores


def sweep(model, inputs, offsets=GRID, penalty=1.0):
    """Return a trace and all its prefixes. Run separately for each penalty."""
    import torch
    from transformers import RepetitionPenaltyLogitsProcessor

    prompt_size = inputs["input_ids"].shape[1]
    trace = EOSOffset(max(offsets))
    processors = []
    if penalty != 1:
        processors.append(
            RepetitionPenaltyLogitsProcessor(float(penalty), prompt_ignore_length=prompt_size)
        )
    processors.append(trace)
    if tuple(model.generation_config.eos_token_id) != EOS:
        raise ValueError("Expected GLM-OCR EOS IDs")
    with torch.inference_mode():
        seq = model.eval().generate(
            **inputs,
            logits_processor=processors,
            max_new_tokens=CAP,
            do_sample=False,
            num_beams=1,
            repetition_penalty=1.0,
            no_repeat_ngram_size=0,
        )
    paths = []
    for offset in sorted(offsets):
        ids, stop = replay(trace.steps, offset)
        paths.append(dict(bias=offset, output_token_ids=ids, stop_reason=stop))
    if seq[0, prompt_size:].tolist() != paths[-1]["output_token_ids"]:
        raise ValueError("Largest offset disagrees with actual generation")
    return dict(longest_trace=trace.steps, paths=paths, repetition_penalty_generated_only=penalty)
