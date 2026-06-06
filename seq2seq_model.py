from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from encoder import EncoderConfig, EncoderOutput, TokenEncoder


def _known_dataclass_values(dataclass_type: type, values: dict[str, Any]) -> dict[str, Any]:
    known_fields = {field.name for field in fields(dataclass_type)}
    return {key: value for key, value in values.items() if key in known_fields}


def encoder_config_from_dict(values: dict[str, Any]) -> EncoderConfig:
    encoder_values = _known_dataclass_values(EncoderConfig, values)
    if "matryoshka_dims" in encoder_values:
        encoder_values["matryoshka_dims"] = tuple(encoder_values["matryoshka_dims"])
    return EncoderConfig(**encoder_values)


def seq2seq_config_from_dict(values: dict[str, Any]) -> "Seq2SeqConfig":
    config_values = _known_dataclass_values(Seq2SeqConfig, values)
    encoder_values = config_values.get("encoder")
    if isinstance(encoder_values, dict):
        config_values["encoder"] = encoder_config_from_dict(encoder_values)
    return Seq2SeqConfig(**config_values)


@dataclass(frozen=True)
class Seq2SeqConfig:
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    decoder_layers: int = 4
    decoder_attention_heads: int = 8
    decoder_mlp_dim: int = 1_536
    dropout: float = 0.1
    decoder_start_token_id: int = 0
    eos_token_id: int | None = None
    tie_token_embeddings: bool = True
    layer_norm_eps: float = 1e-5
    activation_checkpointing: bool = False

    def validate(self) -> None:
        self.encoder.validate()
        if self.decoder_layers <= 0:
            raise ValueError("decoder_layers must be positive")
        if self.encoder.d_model % self.decoder_attention_heads != 0:
            raise ValueError("encoder.d_model must be divisible by decoder_attention_heads")
        if self.decoder_mlp_dim <= 0:
            raise ValueError("decoder_mlp_dim must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in the range [0.0, 1.0)")


@dataclass
class Seq2SeqOutput:
    logits: Tensor
    loss: Tensor | None = None
    encoder_output: EncoderOutput | None = None
    diagnostics: dict[str, Any] | None = None
    auxiliary_losses: dict[str, Tensor] | None = None


class TransformerDecoderBlock(nn.Module):
    def __init__(self, config: Seq2SeqConfig) -> None:
        super().__init__()
        d_model = config.encoder.d_model
        self.self_attention_norm = nn.LayerNorm(d_model, eps=config.layer_norm_eps)
        self.self_attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=config.decoder_attention_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self.self_attention_dropout = nn.Dropout(config.dropout)
        self.cross_attention_norm = nn.LayerNorm(d_model, eps=config.layer_norm_eps)
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=config.decoder_attention_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self.cross_attention_dropout = nn.Dropout(config.dropout)
        self.mlp_norm = nn.LayerNorm(d_model, eps=config.layer_norm_eps)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, config.decoder_mlp_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.decoder_mlp_dim, d_model),
        )
        self.mlp_dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        values: Tensor,
        decoder_attention_mask: Tensor,
        encoder_memory: Tensor,
        encoder_attention_mask: Tensor,
    ) -> Tensor:
        seq_len = values.size(1)
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=values.device),
            diagonal=1,
        )
        decoder_key_padding_mask = ~decoder_attention_mask.bool()
        encoder_key_padding_mask = ~encoder_attention_mask.bool()

        self_attention_input = self.self_attention_norm(values)
        self_attention_output, _ = self.self_attention(
            self_attention_input,
            self_attention_input,
            self_attention_input,
            attn_mask=causal_mask,
            key_padding_mask=decoder_key_padding_mask,
            need_weights=False,
        )
        values = values + self.self_attention_dropout(self_attention_output)

        cross_attention_input = self.cross_attention_norm(values)
        cross_attention_output, _ = self.cross_attention(
            cross_attention_input,
            encoder_memory,
            encoder_memory,
            key_padding_mask=encoder_key_padding_mask,
            need_weights=False,
        )
        values = values + self.cross_attention_dropout(cross_attention_output)
        values = values + self.mlp_dropout(self.mlp(self.mlp_norm(values)))
        return values


class TokenDecoder(nn.Module):
    def __init__(self, config: Seq2SeqConfig, token_embedding: nn.Embedding) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = token_embedding
        self.position_embedding = nn.Embedding(config.encoder.max_seq_len, config.encoder.d_model)
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(TransformerDecoderBlock(config) for _ in range(config.decoder_layers))
        self.final_norm = nn.LayerNorm(config.encoder.d_model, eps=config.layer_norm_eps)

        self.position_embedding.apply(self._init_weights)
        self.blocks.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        decoder_input_ids: Tensor,
        decoder_attention_mask: Tensor,
        encoder_memory: Tensor,
        encoder_attention_mask: Tensor,
    ) -> Tensor:
        if decoder_input_ids.ndim != 2:
            raise ValueError("decoder_input_ids must have shape batch, seq_len")
        batch_size, seq_len = decoder_input_ids.shape
        if seq_len > self.config.encoder.max_seq_len:
            raise ValueError(
                f"decoder seq_len {seq_len} exceeds max_seq_len {self.config.encoder.max_seq_len}"
            )

        positions = torch.arange(seq_len, device=decoder_input_ids.device).unsqueeze(0).expand(
            batch_size,
            -1,
        )
        values = self.token_embedding(decoder_input_ids) + self.position_embedding(positions)
        values = self.embedding_dropout(values)

        for block in self.blocks:
            if self.config.activation_checkpointing and self.training:
                values = checkpoint(
                    block,
                    values,
                    decoder_attention_mask,
                    encoder_memory,
                    encoder_attention_mask,
                    use_reentrant=False,
                )
            else:
                values = block(values, decoder_attention_mask, encoder_memory, encoder_attention_mask)

        return self.final_norm(values)


class EncoderDecoderModel(nn.Module):
    def __init__(self, config: Seq2SeqConfig | None = None) -> None:
        super().__init__()
        self.config = config or Seq2SeqConfig()
        self.config.validate()

        self.shared_embedding = nn.Embedding(
            self.config.encoder.vocab_size,
            self.config.encoder.d_model,
            padding_idx=self.config.encoder.pad_token_id,
        )
        self.encoder = TokenEncoder(self.config.encoder, token_embedding=self.shared_embedding)
        self.decoder = TokenDecoder(self.config, token_embedding=self.shared_embedding)
        self.lm_head = nn.Linear(self.config.encoder.d_model, self.config.encoder.vocab_size, bias=False)

        if self.config.tie_token_embeddings:
            self.lm_head.weight = self.shared_embedding.weight
        else:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

    def shift_labels_right(self, labels: Tensor) -> Tensor:
        decoder_input_ids = labels.new_full(labels.shape, self.config.encoder.pad_token_id)
        decoder_input_ids[:, 0] = self.config.decoder_start_token_id
        decoder_input_ids[:, 1:] = labels[:, :-1]
        decoder_input_ids = decoder_input_ids.masked_fill(
            decoder_input_ids.lt(0),
            self.config.encoder.pad_token_id,
        )
        return decoder_input_ids

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        decoder_input_ids: Tensor | None = None,
        decoder_attention_mask: Tensor | None = None,
        labels: Tensor | None = None,
        return_diagnostics: bool = False,
        return_auxiliary_losses: bool = False,
    ) -> Seq2SeqOutput:
        if labels is None and decoder_input_ids is None:
            raise ValueError("labels or decoder_input_ids must be provided")

        if attention_mask is None:
            attention_mask = input_ids.ne(self.config.encoder.pad_token_id)

        encoder_output = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_diagnostics=return_diagnostics,
            return_auxiliary_losses=return_auxiliary_losses,
        )

        if decoder_input_ids is None:
            if labels is None:
                raise ValueError("labels are required when decoder_input_ids are not provided")
            decoder_input_ids = self.shift_labels_right(labels)

        if decoder_attention_mask is None:
            decoder_attention_mask = decoder_input_ids.ne(self.config.encoder.pad_token_id)
            decoder_attention_mask[:, 0] = True

        decoder_hidden = self.decoder(
            decoder_input_ids=decoder_input_ids,
            decoder_attention_mask=decoder_attention_mask,
            encoder_memory=encoder_output.memory,
            encoder_attention_mask=attention_mask,
        )
        logits = self.lm_head(decoder_hidden)

        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
                ignore_index=self.config.encoder.pad_token_id,
            )

        return Seq2SeqOutput(
            logits=logits,
            loss=loss,
            encoder_output=encoder_output,
            diagnostics=encoder_output.diagnostics,
            auxiliary_losses=encoder_output.auxiliary_losses,
        )

    def _apply_repetition_penalty(
        self,
        logits: Tensor,
        generated_ids: Tensor,
        repetition_penalty: float,
    ) -> Tensor:
        if repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be positive")
        if repetition_penalty == 1.0 or generated_ids.numel() == 0:
            return logits

        adjusted = logits.clone()
        for batch_index in range(generated_ids.size(0)):
            seen_tokens = torch.unique(generated_ids[batch_index])
            token_scores = adjusted[batch_index, seen_tokens]
            adjusted[batch_index, seen_tokens] = torch.where(
                token_scores < 0,
                token_scores * repetition_penalty,
                token_scores / repetition_penalty,
            )
        return adjusted

    def _sample_next_token(
        self,
        logits: Tensor,
        generated_ids: Tensor,
        temperature: float,
        top_k: int,
        repetition_penalty: float,
    ) -> Tensor:
        logits = self._apply_repetition_penalty(logits, generated_ids, repetition_penalty)

        if top_k > 0 and top_k < logits.size(-1):
            top_values, _ = torch.topk(logits, k=top_k, dim=-1)
            cutoff = top_values[:, -1].unsqueeze(-1)
            logits = logits.masked_fill(logits < cutoff, float("-inf"))

        if temperature <= 0:
            return logits.argmax(dim=-1)

        probabilities = F.softmax(logits / temperature, dim=-1)
        return torch.multinomial(probabilities, num_samples=1).squeeze(-1)

    @torch.no_grad()
    def generate(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        max_new_tokens: int | None = None,
        temperature: float = 0.0,
        top_k: int = 0,
        repetition_penalty: float = 1.0,
        stop_on_eos: bool = True,
    ) -> Tensor:
        self.eval()
        if attention_mask is None:
            attention_mask = input_ids.ne(self.config.encoder.pad_token_id)

        encoder_output = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        batch_size = input_ids.size(0)
        max_steps = max_new_tokens if max_new_tokens is not None else self.config.encoder.max_seq_len - 1
        max_steps = max(1, min(max_steps, self.config.encoder.max_seq_len - 1))

        decoder_input_ids = input_ids.new_full(
            (batch_size, 1),
            self.config.decoder_start_token_id,
        )
        finished = torch.zeros(batch_size, dtype=torch.bool, device=input_ids.device)

        for _ in range(max_steps):
            decoder_attention_mask = torch.ones_like(decoder_input_ids, dtype=torch.bool)
            decoder_hidden = self.decoder(
                decoder_input_ids=decoder_input_ids,
                decoder_attention_mask=decoder_attention_mask,
                encoder_memory=encoder_output.memory,
                encoder_attention_mask=attention_mask,
            )
            next_token = self._sample_next_token(
                logits=self.lm_head(decoder_hidden[:, -1]),
                generated_ids=decoder_input_ids,
                temperature=temperature,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
            )

            if stop_on_eos and self.config.eos_token_id is not None:
                next_token = torch.where(
                    finished,
                    torch.full_like(next_token, self.config.encoder.pad_token_id),
                    next_token,
                )
                finished = finished | next_token.eq(self.config.eos_token_id)

            decoder_input_ids = torch.cat([decoder_input_ids, next_token.unsqueeze(1)], dim=1)
            if stop_on_eos and bool(finished.all().item()):
                break

        return decoder_input_ids[:, 1:]
