from __future__ import annotations

from dataclasses import dataclass
import random

import torch
from torch import Tensor


@dataclass
class ObjectiveBatch:
    input_ids: Tensor
    attention_mask: Tensor
    labels: Tensor
    clean_input_ids: Tensor
    clean_attention_mask: Tensor
    objective: str


def make_objective_batch(
    input_ids: Tensor,
    attention_mask: Tensor,
    *,
    objective: str,
    pad_token_id: int,
    eos_token_id: int | None,
    sentinel_token_ids: list[int],
    mask_probability: float,
    mean_mask_span: float,
    rng: random.Random,
) -> ObjectiveBatch:
    objective = objective.lower()
    if objective == "autoencode":
        return ObjectiveBatch(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=input_ids.clone(),
            clean_input_ids=input_ids,
            clean_attention_mask=attention_mask,
            objective=objective,
        )

    if objective != "denoise":
        raise ValueError("objective must be 'autoencode' or 'denoise'")

    corrupted_rows: list[list[int]] = []
    label_rows: list[list[int]] = []
    for row in input_ids.cpu().tolist():
        corrupted, labels = corrupt_token_ids(
            row,
            seq_len=input_ids.size(1),
            pad_token_id=pad_token_id,
            eos_token_id=eos_token_id,
            sentinel_token_ids=sentinel_token_ids,
            mask_probability=mask_probability,
            mean_mask_span=mean_mask_span,
            rng=rng,
        )
        corrupted_rows.append(corrupted)
        label_rows.append(labels)

    corrupted_input_ids = torch.tensor(corrupted_rows, dtype=input_ids.dtype, device=input_ids.device)
    labels = torch.tensor(label_rows, dtype=input_ids.dtype, device=input_ids.device)
    corrupted_attention_mask = corrupted_input_ids.ne(pad_token_id)

    return ObjectiveBatch(
        input_ids=corrupted_input_ids,
        attention_mask=corrupted_attention_mask,
        labels=labels,
        clean_input_ids=input_ids,
        clean_attention_mask=attention_mask,
        objective=objective,
    )


def corrupt_token_ids(
    token_ids: list[int],
    *,
    seq_len: int,
    pad_token_id: int,
    eos_token_id: int | None,
    sentinel_token_ids: list[int],
    mask_probability: float,
    mean_mask_span: float,
    rng: random.Random,
) -> tuple[list[int], list[int]]:
    if not 0.0 < mask_probability < 1.0:
        raise ValueError("mask_probability must be in the range (0.0, 1.0)")
    if mean_mask_span <= 0:
        raise ValueError("mean_mask_span must be positive")
    if not sentinel_token_ids:
        raise ValueError("denoising requires at least one sentinel token id")

    valid_tokens = [token_id for token_id in token_ids if token_id != pad_token_id]
    if not valid_tokens:
        return [pad_token_id] * seq_len, [pad_token_id] * seq_len

    special_ids = {pad_token_id, *sentinel_token_ids}
    if eos_token_id is not None:
        special_ids.add(eos_token_id)

    corruptible = [token_id not in special_ids for token_id in valid_tokens]
    spans = sample_noise_spans(corruptible, mask_probability, mean_mask_span, rng)
    if not spans:
        return pad_to_length(valid_tokens, seq_len, pad_token_id), pad_to_length(valid_tokens, seq_len, pad_token_id)
    if len(spans) > len(sentinel_token_ids):
        spans = spans[: len(sentinel_token_ids)]

    span_by_start = {start: (end, sentinel_token_ids[index]) for index, (start, end) in enumerate(spans)}
    covered_positions = {
        position
        for start, end in spans
        for position in range(start, end)
    }

    corrupted: list[int] = []
    position = 0
    while position < len(valid_tokens):
        if position in span_by_start:
            end, sentinel_id = span_by_start[position]
            corrupted.append(sentinel_id)
            position = end
        elif position in covered_positions:
            position += 1
        else:
            corrupted.append(valid_tokens[position])
            position += 1

    labels: list[int] = []
    for index, (start, end) in enumerate(spans):
        labels.append(sentinel_token_ids[index])
        labels.extend(valid_tokens[start:end])
    if eos_token_id is not None:
        labels.append(eos_token_id)

    return (
        pad_to_length(corrupted, seq_len, pad_token_id),
        pad_to_length(labels, seq_len, pad_token_id),
    )


def sample_noise_spans(
    corruptible: list[bool],
    mask_probability: float,
    mean_mask_span: float,
    rng: random.Random,
) -> list[tuple[int, int]]:
    candidates = [index for index, is_corruptible in enumerate(corruptible) if is_corruptible]
    if not candidates:
        return []

    target_noise_tokens = max(1, int(round(len(candidates) * mask_probability)))
    noise = [False] * len(corruptible)
    masked_count = 0
    attempts = 0
    max_attempts = max(100, target_noise_tokens * 50)

    while masked_count < target_noise_tokens and attempts < max_attempts:
        attempts += 1
        possible_starts = [
            index
            for index in candidates
            if not noise[index] and (index == 0 or not noise[index - 1])
        ]
        if not possible_starts:
            break

        start = rng.choice(possible_starts)
        span_length = max(1, int(round(rng.expovariate(1.0 / mean_mask_span))))
        position = start
        added = 0
        while (
            position < len(corruptible)
            and corruptible[position]
            and not noise[position]
            and added < span_length
            and masked_count < target_noise_tokens
        ):
            noise[position] = True
            masked_count += 1
            added += 1
            position += 1

    spans: list[tuple[int, int]] = []
    index = 0
    while index < len(noise):
        if not noise[index]:
            index += 1
            continue
        start = index
        while index < len(noise) and noise[index]:
            index += 1
        spans.append((start, index))
    return spans


def pad_to_length(token_ids: list[int], seq_len: int, pad_token_id: int) -> list[int]:
    if len(token_ids) >= seq_len:
        return token_ids[:seq_len]
    return token_ids + [pad_token_id] * (seq_len - len(token_ids))
