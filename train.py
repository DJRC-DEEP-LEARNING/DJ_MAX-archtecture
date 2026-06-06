from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import torch
from torch import Tensor

from dataset_chunker import EncoderDatasetChunker
from encoder import EncoderConfig, count_parameters
from objectives import make_objective_batch
from seq2seq_model import EncoderDecoderModel, Seq2SeqConfig, seq2seq_config_from_dict
from tokenizer_utils import DEFAULT_TOKENIZER_NAME, load_hf_tokenizer


@dataclass
class TrainingConfig:
    model_size: str = "current"
    dataset_dir: Path = Path("encoder_datasets")
    output_dir: Path = Path("checkpoints")
    tokenizer_name: str = DEFAULT_TOKENIZER_NAME
    tokenizer_cache_dir: Path = Path("hf_cache")
    dataset_cache_dir: Path | None = None
    disable_dataset_cache: bool = False
    objective: str = "denoise"
    mask_probability: float = 0.15
    mean_mask_span: float = 3.0
    seq_len: int = 512
    batch_size: int = 1
    max_steps: int = 1_000
    gradient_accumulation_steps: int = 1
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    warmup_steps: int = 100
    weight_decay: float = 0.01
    grad_clip_norm: float = 1.0
    aux_loss_weight: float = 0.05
    aux_warmup_steps: int = 200
    log_every: int = 10
    checkpoint_every: int = 100
    seed: int = 1337
    device: str = "cpu"
    resume: Path | None = None
    optimizer: str = "adamw"
    activation_checkpointing: bool = False
    checkpoint_model_only: bool = False
    preflight_only: bool = False
    profile_step_time: int = 0
    num_threads: int = 4
    interop_threads: int = 1


def parse_args() -> TrainingConfig:
    parser = argparse.ArgumentParser(description="Train the custom encoder-decoder model.")
    parser.add_argument(
        "--model-size",
        choices=("current", "cpu_large", "cpu_200m", "cpu_350m_smoke"),
        default="current",
    )
    parser.add_argument("--dataset-dir", type=Path, default=Path("encoder_datasets"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--tokenizer", dest="tokenizer_name", default=DEFAULT_TOKENIZER_NAME)
    parser.add_argument("--tokenizer-cache-dir", type=Path, default=Path("hf_cache"))
    parser.add_argument("--dataset-cache-dir", type=Path, default=None)
    parser.add_argument("--disable-dataset-cache", action="store_true")
    parser.add_argument("--objective", choices=("denoise", "autoencode"), default="denoise")
    parser.add_argument("--mask-probability", type=float, default=0.15)
    parser.add_argument("--mean-mask-span", type=float, default=3.0)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=1_000)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--min-learning-rate", type=float, default=3e-5)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--aux-loss-weight", type=float, default=0.05)
    parser.add_argument("--aux-warmup-steps", type=int, default=200)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--optimizer", choices=("adamw", "adafactor"), default="adamw")
    parser.add_argument("--activation-checkpointing", action="store_true")
    parser.add_argument("--checkpoint-model-only", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--profile-step-time", type=int, nargs="?", const=3, default=0)
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--interop-threads", type=int, default=1)
    args = parser.parse_args()
    config = TrainingConfig(**vars(args))
    apply_model_profile_defaults(config)
    return config


def apply_model_profile_defaults(config: TrainingConfig) -> None:
    if config.model_size == "current":
        return

    if config.seq_len == 512:
        config.seq_len = 64
    if config.gradient_accumulation_steps == 1:
        config.gradient_accumulation_steps = 8
    if config.learning_rate == 3e-4:
        config.learning_rate = 5e-5
    if config.min_learning_rate == 3e-5:
        config.min_learning_rate = 1e-5
    if config.grad_clip_norm == 1.0:
        config.grad_clip_norm = 0.5
    if config.aux_loss_weight == 0.05:
        config.aux_loss_weight = 0.01
    if config.mask_probability == 0.15:
        config.mask_probability = 0.10
    if config.mean_mask_span == 3.0:
        config.mean_mask_span = 2.0
    if config.optimizer == "adamw":
        config.optimizer = "adafactor"
    config.activation_checkpointing = True
    config.checkpoint_model_only = True


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def learning_rate_for_step(config: TrainingConfig, step: int) -> float:
    if config.warmup_steps > 0 and step <= config.warmup_steps:
        return config.learning_rate * step / config.warmup_steps
    if config.max_steps <= config.warmup_steps:
        return config.min_learning_rate
    progress = (step - config.warmup_steps) / (config.max_steps - config.warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return config.min_learning_rate + cosine * (config.learning_rate - config.min_learning_rate)


def aux_weight_for_step(config: TrainingConfig, step: int) -> float:
    if config.aux_loss_weight <= 0:
        return 0.0
    if config.aux_warmup_steps <= 0:
        return config.aux_loss_weight
    return config.aux_loss_weight * min(1.0, step / config.aux_warmup_steps)


def to_jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, dict):
        return {key: to_jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_jsonable(item) for item in value]
    return value


def build_model_config(config: TrainingConfig, tokenizer_adapter: Any) -> Seq2SeqConfig:
    profile_values: dict[str, Any]
    if config.model_size == "current":
        profile_values = {
            "d_model": 512,
            "encoder_layers": 6,
            "attention_heads": 8,
            "mlp_dim": 1_536,
            "matryoshka_dims": (64, 128, 256, 512),
            "adapter_hidden_dim": 1_024,
            "jepa_hidden_dim": 1_024,
            "hyper_dim": 128,
            "decoder_layers": 4,
            "decoder_attention_heads": 8,
            "decoder_mlp_dim": 1_536,
        }
    elif config.model_size == "cpu_large":
        profile_values = {
            "d_model": 768,
            "encoder_layers": 10,
            "attention_heads": 12,
            "mlp_dim": 3_072,
            "matryoshka_dims": (96, 192, 384, 768),
            "adapter_hidden_dim": 1_536,
            "jepa_hidden_dim": 1_536,
            "hyper_dim": 192,
            "decoder_layers": 6,
            "decoder_attention_heads": 12,
            "decoder_mlp_dim": 3_072,
        }
    elif config.model_size == "cpu_200m":
        profile_values = {
            "d_model": 896,
            "encoder_layers": 11,
            "attention_heads": 14,
            "mlp_dim": 3_584,
            "matryoshka_dims": (112, 224, 448, 896),
            "adapter_hidden_dim": 1_792,
            "jepa_hidden_dim": 1_792,
            "hyper_dim": 224,
            "decoder_layers": 7,
            "decoder_attention_heads": 14,
            "decoder_mlp_dim": 3_584,
        }
    elif config.model_size == "cpu_350m_smoke":
        profile_values = {
            "d_model": 1_024,
            "encoder_layers": 14,
            "attention_heads": 16,
            "mlp_dim": 4_096,
            "matryoshka_dims": (128, 256, 512, 1_024),
            "adapter_hidden_dim": 2_048,
            "jepa_hidden_dim": 2_048,
            "hyper_dim": 256,
            "decoder_layers": 8,
            "decoder_attention_heads": 16,
            "decoder_mlp_dim": 4_096,
        }
    else:
        raise ValueError(f"unknown model_size: {config.model_size}")

    encoder_config = EncoderConfig(
        vocab_size=tokenizer_adapter.vocab_size,
        max_seq_len=config.seq_len,
        pad_token_id=tokenizer_adapter.pad_token_id,
        d_model=profile_values["d_model"],
        encoder_layers=profile_values["encoder_layers"],
        attention_heads=profile_values["attention_heads"],
        mlp_dim=profile_values["mlp_dim"],
        matryoshka_dims=profile_values["matryoshka_dims"],
        adapter_hidden_dim=profile_values["adapter_hidden_dim"],
        jepa_hidden_dim=profile_values["jepa_hidden_dim"],
        hyper_dim=profile_values["hyper_dim"],
        activation_checkpointing=config.activation_checkpointing,
    )
    return Seq2SeqConfig(
        encoder=encoder_config,
        decoder_layers=profile_values["decoder_layers"],
        decoder_attention_heads=profile_values["decoder_attention_heads"],
        decoder_mlp_dim=profile_values["decoder_mlp_dim"],
        decoder_start_token_id=tokenizer_adapter.decoder_start_token_id,
        eos_token_id=tokenizer_adapter.eos_token_id,
        tie_token_embeddings=True,
        activation_checkpointing=config.activation_checkpointing,
    )


def move_batch(input_ids: Tensor, attention_mask: Tensor, device: torch.device) -> tuple[Tensor, Tensor]:
    return input_ids.to(device), attention_mask.to(device)


def set_cpu_threading(config: TrainingConfig) -> None:
    if config.num_threads > 0:
        torch.set_num_threads(config.num_threads)
    if config.interop_threads > 0:
        try:
            torch.set_num_interop_threads(config.interop_threads)
        except RuntimeError:
            pass


def build_optimizer(config: TrainingConfig, model: EncoderDecoderModel) -> torch.optim.Optimizer:
    if config.optimizer == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            betas=(0.9, 0.95),
            weight_decay=config.weight_decay,
        )
    if config.optimizer == "adafactor":
        try:
            from transformers.optimization import Adafactor
        except ImportError as error:
            raise ImportError(
                "Adafactor requires transformers. Install project requirements first."
            ) from error
        return Adafactor(
            model.parameters(),
            lr=config.learning_rate,
            relative_step=False,
            scale_parameter=False,
            warmup_init=False,
            weight_decay=config.weight_decay,
        )
    raise ValueError(f"unknown optimizer: {config.optimizer}")


def format_bytes(num_bytes: float) -> str:
    units = ("B", "KB", "MB", "GB", "TB")
    value = float(num_bytes)
    for unit in units:
        if abs(value) < 1024.0 or unit == units[-1]:
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{value:.2f} TB"


def available_memory_bytes() -> int | None:
    try:
        import psutil
    except ImportError:
        return None
    return int(psutil.virtual_memory().available)


def estimate_training_memory_bytes(
    parameter_count: int,
    model_config: Seq2SeqConfig,
    training_config: TrainingConfig,
) -> dict[str, int]:
    parameter_bytes = parameter_count * 4
    gradient_bytes = parameter_count * 4
    if training_config.optimizer == "adamw":
        optimizer_bytes = parameter_count * 8
    else:
        optimizer_bytes = parameter_count * 4

    layer_count = model_config.encoder.encoder_layers + model_config.decoder_layers
    activation_factor = 3 if training_config.activation_checkpointing else 8
    activation_bytes = (
        training_config.batch_size
        * model_config.encoder.max_seq_len
        * model_config.encoder.d_model
        * max(layer_count, 1)
        * activation_factor
        * 4
    )
    overhead_bytes = 1_500_000_000
    train_bytes = parameter_bytes + gradient_bytes + optimizer_bytes + activation_bytes + overhead_bytes
    checkpoint_bytes = parameter_bytes
    if not training_config.checkpoint_model_only:
        checkpoint_bytes += optimizer_bytes
    return {
        "parameters": parameter_bytes,
        "gradients": gradient_bytes,
        "optimizer": optimizer_bytes,
        "activations": activation_bytes,
        "overhead": overhead_bytes,
        "training_total": train_bytes,
        "checkpoint": checkpoint_bytes,
    }


def print_preflight(
    config: TrainingConfig,
    model_config: Seq2SeqConfig,
    model: EncoderDecoderModel,
    device: torch.device,
) -> None:
    parameter_count = count_parameters(model)
    memory = estimate_training_memory_bytes(parameter_count, model_config, config)
    available_memory = available_memory_bytes()
    print(f"Model profile: {config.model_size}")
    print(f"Parameters: {parameter_count:,}")
    print(
        "Shape: "
        f"d_model={model_config.encoder.d_model}, encoder_layers={model_config.encoder.encoder_layers}, "
        f"decoder_layers={model_config.decoder_layers}, heads={model_config.encoder.attention_heads}, "
        f"seq_len={model_config.encoder.max_seq_len}"
    )
    print(f"Device: {device}")
    print(f"Threads: intra-op={torch.get_num_threads()}, inter-op={torch.get_num_interop_threads()}")
    print(f"Optimizer: {config.optimizer}")
    print(f"Activation checkpointing: {config.activation_checkpointing}")
    print(f"Model-only checkpoints: {config.checkpoint_model_only}")
    print(f"Estimated train memory: {format_bytes(memory['training_total'])}")
    print(f"Estimated checkpoint write: {format_bytes(memory['checkpoint'])}")
    if available_memory is not None:
        print(f"Currently available RAM: {format_bytes(available_memory)}")
        if available_memory < memory["training_total"]:
            print(
                "Warning: available RAM is below the conservative training estimate; "
                "use shorter seq_len/smoke steps or close other apps."
            )
    else:
        print("Currently available RAM: unavailable (install psutil for this)")


def save_checkpoint(
    output_dir: Path,
    step: int,
    model: EncoderDecoderModel,
    optimizer: torch.optim.Optimizer,
    training_config: TrainingConfig,
    model_config: Seq2SeqConfig,
    model_only: bool = False,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "step": step,
        "model_state": model.state_dict(),
        "training_config": to_jsonable(asdict(training_config)),
        "model_config": to_jsonable(asdict(model_config)),
        "checkpoint_model_only": model_only,
    }
    if not model_only:
        checkpoint["optimizer_state"] = optimizer.state_dict()
    torch.save(checkpoint, output_dir / f"step_{step:06d}.pt")
    torch.save(checkpoint, output_dir / "latest.pt")


def load_checkpoint(
    path: Path,
    model: EncoderDecoderModel,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> int:
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    optimizer_state = checkpoint.get("optimizer_state")
    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)
    else:
        print("Checkpoint has model weights only; optimizer state will restart fresh.")
    return int(checkpoint["step"])


def load_checkpoint_model_config(path: Path, device: torch.device) -> Seq2SeqConfig:
    checkpoint = torch.load(path, map_location=device)
    model_config = checkpoint.get("model_config")
    if not isinstance(model_config, dict):
        raise ValueError(f"checkpoint {path} does not contain a model_config dictionary")
    return seq2seq_config_from_dict(model_config)


def train(config: TrainingConfig) -> None:
    set_cpu_threading(config)
    if config.max_steps <= 0:
        raise ValueError("max_steps must be positive")
    if config.gradient_accumulation_steps <= 0:
        raise ValueError("gradient_accumulation_steps must be positive")
    if config.device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    if config.objective == "denoise" and not 0.0 < config.mask_probability < 1.0:
        raise ValueError("mask_probability must be in the range (0.0, 1.0) for denoise")
    if config.mean_mask_span <= 0:
        raise ValueError("mean_mask_span must be positive")

    set_seed(config.seed)
    objective_rng = random.Random(config.seed + 10_000)
    device = torch.device(config.device)
    output_dir = config.output_dir
    if config.resume is not None and config.output_dir == Path("checkpoints"):
        output_dir = config.resume.parent

    tokenizer_adapter = load_hf_tokenizer(
        tokenizer_name=config.tokenizer_name,
        cache_dir=config.tokenizer_cache_dir,
    )
    if config.resume is not None:
        model_config = load_checkpoint_model_config(config.resume, device)
        model_config = replace(
            model_config,
            encoder=replace(
                model_config.encoder,
                activation_checkpointing=config.activation_checkpointing,
            ),
            activation_checkpointing=config.activation_checkpointing,
        )
    else:
        model_config = build_model_config(config, tokenizer_adapter)

    model = EncoderDecoderModel(model_config).to(device)
    print_preflight(config, model_config, model, device)
    if config.preflight_only:
        return

    optimizer = build_optimizer(config, model)

    start_step = 0
    if config.resume is not None:
        start_step = load_checkpoint(config.resume, model, optimizer, device)

    chunker = EncoderDatasetChunker(
        dataset_dir=config.dataset_dir,
        tokenizer=tokenizer_adapter,
        seq_len=model_config.encoder.max_seq_len,
        pad_token_id=model_config.encoder.pad_token_id,
        use_cache=not config.disable_dataset_cache,
        cache_dir=config.dataset_cache_dir,
        verbose=True,
    )
    if chunker.source_count == 0:
        raise ValueError(f"no .txt or .jsonl datasets found in {config.dataset_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "training_config": to_jsonable(asdict(config)),
        "resolved_output_dir": str(output_dir),
        "model_config": to_jsonable(asdict(model_config)),
        "datasets": chunker.describe(),
        "parameter_count": count_parameters(model),
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print(f"Tokenizer: {config.tokenizer_name} ({tokenizer_adapter.vocab_size} tokens)")
    print(f"Datasets: {chunker.source_count} sources, {chunker.total_chunks} chunks")
    print(f"Parameters: {count_parameters(model):,}")
    print(f"Device: {device}")
    print(
        "Objective: "
        f"{config.objective}, mask_probability={config.mask_probability}, "
        f"mean_mask_span={config.mean_mask_span}"
    )

    sentinel_ids = tokenizer_adapter.sentinel_token_ids(min(100, model_config.encoder.max_seq_len))

    model.train()
    optimizer.zero_grad(set_to_none=True)
    last_log_time = time.time()
    profile_start_time = time.time()

    for step in range(start_step + 1, config.max_steps + 1):
        lr = learning_rate_for_step(config, step)
        for group in optimizer.param_groups:
            group["lr"] = lr

        total_loss_value = 0.0
        main_loss_value = 0.0
        aux_loss_value = 0.0
        current_aux_weight = aux_weight_for_step(config, step)

        for _ in range(config.gradient_accumulation_steps):
            batch = chunker.sample_batch(config.batch_size, include_source_names=False)
            clean_input_ids, clean_attention_mask = move_batch(
                batch.input_ids,
                batch.attention_mask,
                device,
            )
            objective_batch = make_objective_batch(
                clean_input_ids,
                clean_attention_mask,
                objective=config.objective,
                pad_token_id=model_config.encoder.pad_token_id,
                eos_token_id=model_config.eos_token_id,
                sentinel_token_ids=sentinel_ids,
                mask_probability=config.mask_probability,
                mean_mask_span=config.mean_mask_span,
                rng=objective_rng,
            )

            output = model(
                input_ids=objective_batch.input_ids,
                attention_mask=objective_batch.attention_mask,
                labels=objective_batch.labels,
                return_auxiliary_losses=current_aux_weight > 0,
            )
            if output.loss is None:
                raise RuntimeError("model did not return a training loss")

            aux_loss = objective_batch.input_ids.new_tensor(0.0, dtype=output.loss.dtype).to(device)
            if output.auxiliary_losses:
                aux_loss = torch.stack(list(output.auxiliary_losses.values())).sum()

            loss = output.loss + current_aux_weight * aux_loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss detected at step {step}: {loss.item()}")

            scaled_loss = loss / config.gradient_accumulation_steps
            scaled_loss.backward()

            total_loss_value += float(loss.detach().item())
            main_loss_value += float(output.loss.detach().item())
            aux_loss_value += float(aux_loss.detach().item())

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
        if not torch.isfinite(grad_norm):
            raise FloatingPointError(f"non-finite gradient norm detected at step {step}")

        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        total_loss_value /= config.gradient_accumulation_steps
        main_loss_value /= config.gradient_accumulation_steps
        aux_loss_value /= config.gradient_accumulation_steps

        if step == 1 or step % config.log_every == 0:
            now = time.time()
            elapsed = max(now - last_log_time, 1e-6)
            last_log_time = now
            print(
                "step "
                f"{step:>6} | loss {total_loss_value:.4f} | main {main_loss_value:.4f} | "
                f"aux {aux_loss_value:.4f} | aux_w {current_aux_weight:.4f} | "
                f"lr {lr:.6g} | grad {float(grad_norm):.4f} | {elapsed:.1f}s",
                flush=True,
            )

        completed_profile_steps = step - start_step
        if config.profile_step_time > 0 and completed_profile_steps >= config.profile_step_time:
            elapsed = max(time.time() - profile_start_time, 1e-6)
            print(
                f"Profiled {completed_profile_steps} steps in {elapsed:.1f}s "
                f"({elapsed / completed_profile_steps:.2f}s/step).",
                flush=True,
            )
            break

        if step % config.checkpoint_every == 0 or step == config.max_steps:
            save_checkpoint(
                output_dir,
                step,
                model,
                optimizer,
                config,
                model_config,
                model_only=config.checkpoint_model_only,
            )


if __name__ == "__main__":
    train(parse_args())
