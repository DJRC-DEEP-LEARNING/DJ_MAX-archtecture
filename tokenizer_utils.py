from __future__ import annotations

from pathlib import Path
from typing import Any


DEFAULT_TOKENIZER_NAME = "google/byt5-small"


class HuggingFaceTokenizerAdapter:
    def __init__(self, tokenizer: Any, add_special_tokens: bool = True) -> None:
        self.tokenizer = tokenizer
        self.add_special_tokens = add_special_tokens

    @property
    def cache_signature(self) -> str:
        tokenizer_name = getattr(self.tokenizer, "name_or_path", type(self.tokenizer).__name__)
        return f"hf:{tokenizer_name}:special={self.add_special_tokens}:vocab={self.vocab_size}"

    @property
    def vocab_size(self) -> int:
        return len(self.tokenizer)

    @property
    def pad_token_id(self) -> int:
        if self.tokenizer.pad_token_id is None:
            raise ValueError("tokenizer must have a pad token before training")
        return int(self.tokenizer.pad_token_id)

    @property
    def eos_token_id(self) -> int | None:
        if self.tokenizer.eos_token_id is None:
            return None
        return int(self.tokenizer.eos_token_id)

    @property
    def decoder_start_token_id(self) -> int:
        return self.pad_token_id

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=self.add_special_tokens)

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)

    def batch_decode(
        self,
        batch_token_ids: list[list[int]],
        skip_special_tokens: bool = True,
    ) -> list[str]:
        return self.tokenizer.batch_decode(
            batch_token_ids,
            skip_special_tokens=skip_special_tokens,
        )

    def sentinel_token_ids(self, count: int) -> list[int]:
        if count <= 0:
            return []

        token_ids: list[int] = []
        for index in range(count):
            token = f"<extra_id_{index}>"
            token_id = self.tokenizer.convert_tokens_to_ids(token)
            decoded_token = self.tokenizer.convert_ids_to_tokens(token_id)
            if (
                not isinstance(token_id, int)
                or token_id < 0
                or token_id >= self.vocab_size
                or decoded_token != token
            ):
                raise ValueError(f"tokenizer does not expose sentinel token {token}")
            token_ids.append(token_id)
        return token_ids


def load_hf_tokenizer(
    tokenizer_name: str = DEFAULT_TOKENIZER_NAME,
    cache_dir: str | Path = "hf_cache",
    local_files_only: bool = False,
) -> HuggingFaceTokenizerAdapter:
    try:
        from transformers import AutoTokenizer
    except ImportError as error:
        raise RuntimeError(
            "transformers is required for Hugging Face tokenizers. "
            "Install it with `.venv\\Scripts\\python.exe -m pip install transformers`."
        ) from error

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name,
        cache_dir=str(cache_dir),
        local_files_only=local_files_only,
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": "<pad>"})

    return HuggingFaceTokenizerAdapter(tokenizer)
