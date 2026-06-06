from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class EncoderConfig:
    vocab_size: int = 16_000
    max_seq_len: int = 512
    d_model: int = 512
    encoder_layers: int = 6
    attention_heads: int = 8
    mlp_dim: int = 1_536
    dropout: float = 0.1
    pad_token_id: int = 0
    matryoshka_dims: tuple[int, ...] = (64, 128, 256, 512)
    adapter_hidden_dim: int = 1_024
    jepa_hidden_dim: int = 1_024
    hyper_dim: int = 128
    curvature: float = 1.0
    layer_norm_eps: float = 1e-5
    gate_init: float = -4.0
    activation_checkpointing: bool = False

    def validate(self) -> None:
        if self.vocab_size <= 1:
            raise ValueError("vocab_size must be greater than 1")
        if self.max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive")
        if self.d_model <= 0:
            raise ValueError("d_model must be positive")
        if self.d_model % self.attention_heads != 0:
            raise ValueError("d_model must be divisible by attention_heads")
        if not self.matryoshka_dims:
            raise ValueError("matryoshka_dims must not be empty")
        if self.matryoshka_dims[-1] != self.d_model:
            raise ValueError("final matryoshka dimension must equal d_model")
        if any(dim <= 0 or dim > self.d_model for dim in self.matryoshka_dims):
            raise ValueError("matryoshka dimensions must be in the range (0, d_model]")
        if self.hyper_dim <= 0:
            raise ValueError("hyper_dim must be positive")
        if self.curvature <= 0:
            raise ValueError("curvature must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in the range [0.0, 1.0)")


@dataclass
class EncoderOutput:
    memory: Tensor
    pooled: Tensor | None = None
    diagnostics: dict[str, Any] | None = None
    auxiliary_losses: dict[str, Tensor] | None = None


def count_parameters(module: nn.Module, trainable_only: bool = True) -> int:
    parameters = module.parameters()
    if trainable_only:
        parameters = (parameter for parameter in parameters if parameter.requires_grad)
    return sum(parameter.numel() for parameter in parameters)


def masked_mean(values: Tensor, mask: Tensor, dim: int = 1, eps: float = 1e-8) -> Tensor:
    float_mask = mask.to(dtype=values.dtype).unsqueeze(-1)
    numerator = (values * float_mask).sum(dim=dim)
    denominator = float_mask.sum(dim=dim).clamp_min(eps)
    return numerator / denominator


def tensor_diagnostics(name: str, values: Tensor, mask: Tensor | None = None) -> dict[str, float | bool]:
    with torch.no_grad():
        detached = values.detach()
        if mask is not None and detached.ndim >= 3:
            selected = detached[mask.bool()]
        else:
            selected = detached.reshape(-1)
        if selected.numel() == 0:
            selected = detached.reshape(-1)
        float_values = selected.float()
        return {
            f"{name}_mean": float(float_values.mean().item()),
            f"{name}_std": float(float_values.std(unbiased=False).item()),
            f"{name}_norm": float(float_values.norm(dim=-1).mean().item())
            if selected.ndim > 1
            else float(float_values.norm().item()),
            f"{name}_has_nan": bool(torch.isnan(detached).any().item()),
            f"{name}_has_inf": bool(torch.isinf(detached).any().item()),
        }


def masked_mse_loss(prediction: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    per_token = F.mse_loss(prediction, target, reduction="none").mean(dim=-1)
    float_mask = mask.to(dtype=per_token.dtype)
    return (per_token * float_mask).sum() / float_mask.sum().clamp_min(1.0)


class GatedMLPAdapter(nn.Module):
    def __init__(
        self,
        d_model: int,
        hidden_dim: int,
        dropout: float,
        gate_init: float,
        norm_eps: float,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model, eps=norm_eps)
        self.input_projection = nn.Linear(d_model, hidden_dim)
        self.output_projection = nn.Linear(hidden_dim, d_model)
        self.dropout = nn.Dropout(dropout)
        self.gate_logit = nn.Parameter(torch.tensor(float(gate_init)))

    @property
    def gate_value(self) -> Tensor:
        return torch.sigmoid(self.gate_logit)

    def reset_risky_parameters(self) -> None:
        nn.init.normal_(self.output_projection.weight, mean=0.0, std=1e-4)
        nn.init.zeros_(self.output_projection.bias)

    def adapter_delta(self, values: Tensor) -> Tensor:
        hidden = self.input_projection(self.norm(values))
        hidden = F.gelu(hidden)
        hidden = self.dropout(hidden)
        return self.dropout(self.output_projection(hidden))


class MatryoshkaAdapter(GatedMLPAdapter):
    def __init__(self, config: EncoderConfig, name: str) -> None:
        super().__init__(
            d_model=config.d_model,
            hidden_dim=config.adapter_hidden_dim,
            dropout=config.dropout,
            gate_init=config.gate_init,
            norm_eps=config.layer_norm_eps,
        )
        self.name = name
        self.prefix_dims = config.matryoshka_dims
        self.prefix_predictors = nn.ModuleDict(
            {str(dim): nn.Linear(dim, config.d_model) for dim in self.prefix_dims[:-1]}
        )

    def forward(
        self,
        values: Tensor,
        attention_mask: Tensor,
        return_diagnostics: bool = False,
        return_auxiliary_losses: bool = False,
    ) -> tuple[Tensor, dict[str, Any], dict[str, Tensor]]:
        delta = self.adapter_delta(values)
        output = values + self.gate_value * delta
        diagnostics: dict[str, Any] = {}
        auxiliary_losses: dict[str, Tensor] = {}

        if return_diagnostics:
            diagnostics[f"{self.name}_gate"] = float(self.gate_value.detach().item())
            for dim in self.prefix_dims:
                prefix = output[..., :dim]
                diagnostics[f"{self.name}_prefix_{dim}_norm"] = float(
                    prefix.detach().float().norm(dim=-1).mean().item()
                )

        if return_auxiliary_losses:
            losses = []
            target = F.normalize(output.detach(), dim=-1)
            for dim in self.prefix_dims[:-1]:
                prefix_prediction = self.prefix_predictors[str(dim)](output[..., :dim])
                prefix_prediction = F.normalize(prefix_prediction, dim=-1)
                losses.append(masked_mse_loss(prefix_prediction, target, attention_mask))
            if losses:
                auxiliary_losses[f"{self.name}_loss"] = torch.stack(losses).mean()

        return output, diagnostics, auxiliary_losses


class JEPAAdapter(GatedMLPAdapter):
    def __init__(self, config: EncoderConfig) -> None:
        super().__init__(
            d_model=config.d_model,
            hidden_dim=config.jepa_hidden_dim,
            dropout=config.dropout,
            gate_init=config.gate_init,
            norm_eps=config.layer_norm_eps,
        )

    def forward(
        self,
        values: Tensor,
        attention_mask: Tensor,
        return_diagnostics: bool = False,
        return_auxiliary_losses: bool = False,
    ) -> tuple[Tensor, dict[str, Any], dict[str, Tensor]]:
        prediction_delta = self.adapter_delta(values)
        output = values + self.gate_value * prediction_delta
        diagnostics: dict[str, Any] = {}
        auxiliary_losses: dict[str, Tensor] = {}

        if return_diagnostics:
            diagnostics["jepa_gate"] = float(self.gate_value.detach().item())
            diagnostics.update(tensor_diagnostics("jepa_output", output, attention_mask))

        if return_auxiliary_losses and values.size(1) > 1:
            predicted_next = F.normalize(prediction_delta[:, :-1], dim=-1)
            target_next = F.normalize(values[:, 1:].detach(), dim=-1)
            valid_next = attention_mask[:, :-1].bool() & attention_mask[:, 1:].bool()
            auxiliary_losses["jepa_next_latent_loss"] = masked_mse_loss(
                predicted_next,
                target_next,
                valid_next,
            )

        return output, diagnostics, auxiliary_losses


class GatedLorentzHyperbolicAdapter(nn.Module):
    def __init__(self, config: EncoderConfig) -> None:
        super().__init__()
        self.curvature = float(config.curvature)
        self.norm = nn.LayerNorm(config.d_model, eps=config.layer_norm_eps)
        self.to_spatial = nn.Linear(config.d_model, config.hyper_dim)
        self.spatial_mixer = nn.Linear(config.hyper_dim, config.hyper_dim)
        self.to_model = nn.Linear(config.hyper_dim, config.d_model)
        self.dropout = nn.Dropout(config.dropout)
        self.gate_logit = nn.Parameter(torch.tensor(float(config.gate_init)))

    @property
    def gate_value(self) -> Tensor:
        return torch.sigmoid(self.gate_logit)

    def reset_risky_parameters(self) -> None:
        nn.init.normal_(self.to_model.weight, mean=0.0, std=1e-4)
        nn.init.zeros_(self.to_model.bias)

    def forward(
        self,
        values: Tensor,
        attention_mask: Tensor,
        return_diagnostics: bool = False,
    ) -> tuple[Tensor, dict[str, Any]]:
        original_dtype = values.dtype
        normalized = self.norm(values).float()
        spatial = self.to_spatial(normalized).float()
        spatial = torch.tanh(spatial)
        mixed_spatial = torch.tanh(self.spatial_mixer(spatial))

        inverse_curvature = 1.0 / self.curvature
        squared_norm = mixed_spatial.pow(2).sum(dim=-1, keepdim=True)
        time = torch.sqrt((inverse_curvature + squared_norm).clamp_min(1e-8))
        lorentz_norm = -time.pow(2) + squared_norm
        lorentz_norm_error = (lorentz_norm + inverse_curvature).abs()

        delta = self.to_model(mixed_spatial.to(dtype=original_dtype))
        delta = self.dropout(delta)
        output = values + self.gate_value.to(dtype=original_dtype) * delta

        diagnostics: dict[str, Any] = {}
        if return_diagnostics:
            valid_error = lorentz_norm_error.detach()[attention_mask.bool()]
            if valid_error.numel() == 0:
                valid_error = lorentz_norm_error.detach().reshape(-1)
            diagnostics["hyperbolic_gate"] = float(self.gate_value.detach().item())
            diagnostics["hyperbolic_lorentz_norm_error"] = float(valid_error.float().mean().item())
            diagnostics["hyperbolic_spatial_norm"] = float(
                mixed_spatial.detach().float().norm(dim=-1).mean().item()
            )
            diagnostics.update(tensor_diagnostics("hyperbolic_output", output, attention_mask))

        return output, diagnostics


class TransformerEncoderBlock(nn.Module):
    def __init__(self, config: EncoderConfig) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.d_model, eps=config.layer_norm_eps)
        self.attention = nn.MultiheadAttention(
            embed_dim=config.d_model,
            num_heads=config.attention_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self.attention_dropout = nn.Dropout(config.dropout)
        self.mlp_norm = nn.LayerNorm(config.d_model, eps=config.layer_norm_eps)
        self.mlp = nn.Sequential(
            nn.Linear(config.d_model, config.mlp_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.mlp_dim, config.d_model),
        )
        self.mlp_dropout = nn.Dropout(config.dropout)

    def forward(self, values: Tensor, attention_mask: Tensor) -> Tensor:
        key_padding_mask = ~attention_mask.bool()
        attention_input = self.attention_norm(values)
        attention_output, _ = self.attention(
            attention_input,
            attention_input,
            attention_input,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        values = values + self.attention_dropout(attention_output)
        values = values + self.mlp_dropout(self.mlp(self.mlp_norm(values)))
        return values


class TokenEncoder(nn.Module):
    def __init__(
        self,
        config: EncoderConfig | None = None,
        token_embedding: nn.Embedding | None = None,
    ) -> None:
        super().__init__()
        self.config = config or EncoderConfig()
        self.config.validate()

        self.token_embedding = token_embedding or nn.Embedding(
            self.config.vocab_size,
            self.config.d_model,
            padding_idx=self.config.pad_token_id,
        )
        if self.token_embedding.num_embeddings != self.config.vocab_size:
            raise ValueError("token_embedding vocab size must match EncoderConfig.vocab_size")
        if self.token_embedding.embedding_dim != self.config.d_model:
            raise ValueError("token_embedding dimension must match EncoderConfig.d_model")
        self.position_embedding = nn.Embedding(self.config.max_seq_len, self.config.d_model)
        self.embedding_dropout = nn.Dropout(self.config.dropout)
        self.matryoshka_1 = MatryoshkaAdapter(self.config, "matryoshka_1")
        self.jepa = JEPAAdapter(self.config)
        self.hyperbolic = GatedLorentzHyperbolicAdapter(self.config)
        self.matryoshka_2 = MatryoshkaAdapter(self.config, "matryoshka_2")
        self.blocks = nn.ModuleList(
            TransformerEncoderBlock(self.config) for _ in range(self.config.encoder_layers)
        )
        self.final_norm = nn.LayerNorm(self.config.d_model, eps=self.config.layer_norm_eps)

        self.apply(self._init_weights)
        self.matryoshka_1.reset_risky_parameters()
        self.jepa.reset_risky_parameters()
        self.hyperbolic.reset_risky_parameters()
        self.matryoshka_2.reset_risky_parameters()

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()

    def build_attention_mask(self, input_ids: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        if attention_mask is None:
            return input_ids.ne(self.config.pad_token_id)
        return attention_mask.bool()

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        return_diagnostics: bool = False,
        return_auxiliary_losses: bool = False,
    ) -> EncoderOutput:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape batch, seq_len")
        batch_size, seq_len = input_ids.shape
        if seq_len > self.config.max_seq_len:
            raise ValueError(f"seq_len {seq_len} exceeds max_seq_len {self.config.max_seq_len}")

        attention_mask = self.build_attention_mask(input_ids, attention_mask)
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(batch_size, -1)
        values = self.token_embedding(input_ids) + self.position_embedding(positions)
        values = self.embedding_dropout(values)

        diagnostics: dict[str, Any] = {}
        auxiliary_losses: dict[str, Tensor] = {}
        if return_diagnostics:
            diagnostics["parameter_count"] = count_parameters(self)
            diagnostics.update(tensor_diagnostics("embedding_output", values, attention_mask))

        values, module_diagnostics, module_losses = self.matryoshka_1(
            values,
            attention_mask,
            return_diagnostics=return_diagnostics,
            return_auxiliary_losses=return_auxiliary_losses,
        )
        diagnostics.update(module_diagnostics)
        auxiliary_losses.update(module_losses)

        values, module_diagnostics, module_losses = self.jepa(
            values,
            attention_mask,
            return_diagnostics=return_diagnostics,
            return_auxiliary_losses=return_auxiliary_losses,
        )
        diagnostics.update(module_diagnostics)
        auxiliary_losses.update(module_losses)

        values, module_diagnostics = self.hyperbolic(
            values,
            attention_mask,
            return_diagnostics=return_diagnostics,
        )
        diagnostics.update(module_diagnostics)

        values, module_diagnostics, module_losses = self.matryoshka_2(
            values,
            attention_mask,
            return_diagnostics=return_diagnostics,
            return_auxiliary_losses=return_auxiliary_losses,
        )
        diagnostics.update(module_diagnostics)
        auxiliary_losses.update(module_losses)

        for block in self.blocks:
            if self.config.activation_checkpointing and self.training:
                values = checkpoint(
                    block,
                    values,
                    attention_mask,
                    use_reentrant=False,
                )
            else:
                values = block(values, attention_mask)

        memory = self.final_norm(values)
        pooled = masked_mean(memory, attention_mask)

        if return_diagnostics:
            diagnostics.update(tensor_diagnostics("encoder_memory", memory, attention_mask))

        return EncoderOutput(
            memory=memory,
            pooled=pooled,
            diagnostics=diagnostics if return_diagnostics else None,
            auxiliary_losses=auxiliary_losses if return_auxiliary_losses else None,
        )
