from __future__ import annotations

import argparse
from pathlib import Path
import random

import torch

from dataset_chunker import EncoderDatasetChunker
from encoder import count_parameters
from objectives import make_objective_batch
from seq2seq_model import EncoderDecoderModel, seq2seq_config_from_dict
from tokenizer_utils import DEFAULT_TOKENIZER_NAME, HuggingFaceTokenizerAdapter, load_hf_tokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on local encoder datasets.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints") / "latest.pt")
    parser.add_argument("--dataset-dir", type=Path, default=Path("encoder_datasets"))
    parser.add_argument("--tokenizer", dest="tokenizer_name", default=DEFAULT_TOKENIZER_NAME)
    parser.add_argument("--tokenizer-cache-dir", type=Path, default=Path("hf_cache"))
    parser.add_argument("--dataset-cache-dir", type=Path, default=None)
    parser.add_argument("--disable-dataset-cache", action="store_true")
    parser.add_argument("--objective", choices=("denoise", "autoencode"), default="denoise")
    parser.add_argument("--mask-probability", type=float, default=0.15)
    parser.add_argument("--mean-mask-span", type=float, default=3.0)
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--metric-top-k", type=int, default=5)
    parser.add_argument("--skip-generation", action="store_true")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def strip_padding(token_ids: torch.Tensor, pad_token_id: int) -> list[int]:
    return [int(token_id) for token_id in token_ids.tolist() if int(token_id) != pad_token_id]


def decode(
    tokenizer: HuggingFaceTokenizerAdapter,
    token_ids: torch.Tensor,
    pad_token_id: int,
    skip_special_tokens: bool = True,
) -> str:
    return tokenizer.decode(
        strip_padding(token_ids, pad_token_id),
        skip_special_tokens=skip_special_tokens,
    ).strip()


def compact_for_console(text: str, max_chars: int = 900) -> str:
    text = "\n".join(line.rstrip() for line in text.splitlines() if line.strip())
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "\n..."


def load_model(checkpoint_path: Path, device: torch.device) -> tuple[EncoderDecoderModel, int]:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_config = seq2seq_config_from_dict(checkpoint["model_config"])
    model = EncoderDecoderModel(model_config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, int(checkpoint["step"])


def eval_token_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    pad_token_id: int,
    top_k: int,
) -> dict[str, float]:
    mask = labels.ne(pad_token_id)
    valid_count = int(mask.sum().item())
    if valid_count == 0:
        return {"token_accuracy": 0.0, f"top_{top_k}_accuracy": 0.0}

    predictions = logits.argmax(dim=-1)
    token_accuracy = (predictions.eq(labels) & mask).sum().float() / mask.sum().float()

    k = max(1, min(top_k, logits.size(-1)))
    top_predictions = logits.topk(k=k, dim=-1).indices
    top_k_accuracy = (
        top_predictions.eq(labels.unsqueeze(-1)).any(dim=-1) & mask
    ).sum().float() / mask.sum().float()

    return {
        "token_accuracy": float(token_accuracy.item()),
        f"top_{k}_accuracy": float(top_k_accuracy.item()),
    }


def main() -> None:
    args = parse_args()
    if args.samples <= 0:
        raise ValueError("samples must be positive")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    if args.objective == "denoise" and not 0.0 < args.mask_probability < 1.0:
        raise ValueError("mask_probability must be in the range (0.0, 1.0) for denoise")
    if args.mean_mask_span <= 0:
        raise ValueError("mean_mask_span must be positive")

    device = torch.device(args.device)
    objective_rng = random.Random(args.seed + 10_000)
    tokenizer = load_hf_tokenizer(
        tokenizer_name=args.tokenizer_name,
        cache_dir=args.tokenizer_cache_dir,
        local_files_only=True,
    )
    model, step = load_model(args.checkpoint, device)
    if tokenizer.vocab_size != model.config.encoder.vocab_size:
        raise ValueError(
            "tokenizer vocab size does not match checkpoint: "
            f"{tokenizer.vocab_size} != {model.config.encoder.vocab_size}"
        )

    chunker = EncoderDatasetChunker(
        dataset_dir=args.dataset_dir,
        tokenizer=tokenizer,
        seq_len=model.config.encoder.max_seq_len,
        pad_token_id=model.config.encoder.pad_token_id,
        use_cache=not args.disable_dataset_cache,
        cache_dir=args.dataset_cache_dir,
        verbose=True,
    )
    if chunker.source_count == 0:
        raise ValueError(f"no .txt or .jsonl datasets found in {args.dataset_dir}")

    batch = chunker.sample_batch(
        batch_size=args.samples,
        generator=random.Random(args.seed),
        include_source_names=True,
    )
    input_ids = batch.input_ids.to(device)
    attention_mask = batch.attention_mask.to(device)
    sentinel_ids = tokenizer.sentinel_token_ids(min(100, model.config.encoder.max_seq_len))
    objective_batch = make_objective_batch(
        input_ids,
        attention_mask,
        objective=args.objective,
        pad_token_id=model.config.encoder.pad_token_id,
        eos_token_id=model.config.eos_token_id,
        sentinel_token_ids=sentinel_ids,
        mask_probability=args.mask_probability,
        mean_mask_span=args.mean_mask_span,
        rng=objective_rng,
    )

    with torch.no_grad():
        teacher_output = model(
            input_ids=objective_batch.input_ids,
            attention_mask=objective_batch.attention_mask,
            labels=objective_batch.labels,
        )
        generated_ids = None
        if not args.skip_generation:
            generated_ids = model.generate(
                input_ids=objective_batch.input_ids,
                attention_mask=objective_batch.attention_mask,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                repetition_penalty=args.repetition_penalty,
            )

    print(f"Checkpoint: {args.checkpoint} (step {step})")
    print(f"Parameters: {count_parameters(model):,}")
    print(f"Datasets: {chunker.source_count} sources, {chunker.total_chunks} chunks")
    print(
        "Objective: "
        f"{args.objective}, mask_probability={args.mask_probability}, "
        f"mean_mask_span={args.mean_mask_span}"
    )
    print(f"Teacher-forced loss: {teacher_output.loss.item():.4f}")
    metrics = eval_token_metrics(
        logits=teacher_output.logits,
        labels=objective_batch.labels,
        pad_token_id=model.config.encoder.pad_token_id,
        top_k=args.metric_top_k,
    )
    print(f"Token accuracy: {metrics['token_accuracy']:.4f}")
    for metric_name, metric_value in metrics.items():
        if metric_name != "token_accuracy":
            print(f"{metric_name.replace('_', ' ').title()}: {metric_value:.4f}")
    if not args.skip_generation:
        mode = "greedy" if args.temperature <= 0 else "sampled"
        print(
            "Generation: "
            f"{mode}, max_new_tokens={args.max_new_tokens}, temperature={args.temperature}, "
            f"top_k={args.top_k}, repetition_penalty={args.repetition_penalty}"
        )
    print("")

    source_names = batch.source_names or ["unknown"] * args.samples
    teacher_predictions = teacher_output.logits.argmax(dim=-1).cpu()
    for index in range(args.samples):
        clean_text = decode(
            tokenizer,
            objective_batch.clean_input_ids[index].cpu(),
            model.config.encoder.pad_token_id,
        )
        corrupted_text = decode(
            tokenizer,
            objective_batch.input_ids[index].cpu(),
            model.config.encoder.pad_token_id,
            skip_special_tokens=False,
        )
        target_text = decode(
            tokenizer,
            objective_batch.labels[index].cpu(),
            model.config.encoder.pad_token_id,
            skip_special_tokens=False,
        )
        teacher_text = decode(
            tokenizer,
            teacher_predictions[index],
            model.config.encoder.pad_token_id,
            skip_special_tokens=False,
        )

        print(f"=== Sample {index + 1} | {source_names[index]} ===")
        print("[clean input]")
        print(compact_for_console(clean_text))
        print("")
        print("[encoder input]")
        print(compact_for_console(corrupted_text))
        print("")
        print("[target]")
        print(compact_for_console(target_text))
        print("")
        print("[teacher-forced prediction]")
        print(compact_for_console(teacher_text))
        print("")
        if generated_ids is not None:
            output_text = decode(
                tokenizer,
                generated_ids[index].cpu(),
                model.config.encoder.pad_token_id,
                skip_special_tokens=False,
            )
            output_label = "greedy output" if args.temperature <= 0 else "sampled output"
            print(f"[{output_label}]")
            print(compact_for_console(output_text))
            print("")


if __name__ == "__main__":
    main()
