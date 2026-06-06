from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import random
from pathlib import Path
from typing import Protocol

import torch
from torch import Tensor


class Tokenizer(Protocol):
    def encode(self, text: str) -> list[int]:
        ...


CHUNK_CACHE_VERSION = 1


class ByteTokenizer:
    cache_signature = "byte-tokenizer-v1"

    def encode(self, text: str) -> list[int]:
        return [byte + 1 for byte in text.encode("utf-8")]


@dataclass(frozen=True)
class ChunkSource:
    name: str
    path: Path
    chunks: Tensor

    @property
    def weight(self) -> int:
        return int(self.chunks.size(0))


@dataclass
class EncoderBatch:
    input_ids: Tensor
    attention_mask: Tensor
    source_names: list[str] | None = None


class EncoderDatasetChunker:
    def __init__(
        self,
        dataset_dir: str | Path = "encoder_datasets",
        tokenizer: Tokenizer | None = None,
        seq_len: int = 512,
        pad_token_id: int = 0,
        use_cache: bool = True,
        cache_dir: str | Path | None = None,
        verbose: bool = False,
    ) -> None:
        if seq_len <= 0:
            raise ValueError("seq_len must be positive")
        self.dataset_dir = Path(dataset_dir)
        self.tokenizer = tokenizer or ByteTokenizer()
        self.seq_len = seq_len
        self.pad_token_id = pad_token_id
        self.use_cache = use_cache
        self.cache_dir = Path(cache_dir) if cache_dir is not None else self.dataset_dir / ".chunk_cache"
        self.verbose = verbose
        self.tokenizer_signature = self._tokenizer_signature()
        self.sources = self._load_sources()
        self._weights = [source.weight for source in self.sources]

    @property
    def source_count(self) -> int:
        return len(self.sources)

    @property
    def total_chunks(self) -> int:
        return sum(source.weight for source in self.sources)

    def describe(self) -> list[dict[str, int | str]]:
        return [
            {
                "name": source.name,
                "path": str(source.path),
                "chunks": source.weight,
            }
            for source in self.sources
        ]

    def sample_batch(
        self,
        batch_size: int,
        *,
        generator: random.Random | None = None,
        include_source_names: bool = True,
    ) -> EncoderBatch:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if not self.sources:
            raise ValueError(f"no .txt or .jsonl datasets found in {self.dataset_dir}")

        rng = generator or random
        rows: list[list[int]] = []
        source_names: list[str] = []

        for _ in range(batch_size):
            source = rng.choices(self.sources, weights=self._weights, k=1)[0]
            chunk_index = rng.randrange(source.weight)
            chunk = source.chunks[chunk_index].tolist()
            rows.append(chunk)
            source_names.append(source.name)

        input_ids = torch.tensor(rows, dtype=torch.long)
        attention_mask = input_ids.ne(self.pad_token_id)
        return EncoderBatch(
            input_ids=input_ids,
            attention_mask=attention_mask,
            source_names=source_names if include_source_names else None,
        )

    def _load_sources(self) -> list[ChunkSource]:
        if not self.dataset_dir.exists():
            return []

        sources: list[ChunkSource] = []
        for path in sorted(self.dataset_dir.iterdir()):
            if not path.is_file():
                continue
            if path.suffix.lower() not in {".txt", ".jsonl"}:
                continue

            chunks = self._load_or_build_source_chunks(path)
            if chunks.numel() > 0:
                sources.append(
                    ChunkSource(
                        name=path.name,
                        path=path,
                        chunks=chunks,
                    )
                )

        return sources

    def _load_or_build_source_chunks(self, path: Path) -> Tensor:
        cache_path = self._cache_path(path)
        metadata = self._cache_metadata(path)

        if self.use_cache:
            cached_chunks = self._load_cached_chunks(cache_path, metadata)
            if cached_chunks is not None:
                if self.verbose:
                    print(f"cache hit {path.name}: {cached_chunks.size(0)} chunks", flush=True)
                return cached_chunks

        if self.verbose:
            print(f"tokenizing {path.name}...", flush=True)

        if path.suffix.lower() == ".txt":
            chunks = self._chunks_from_text(path.read_text(encoding="utf-8"))
        elif path.suffix.lower() == ".jsonl":
            chunks = self._chunks_from_jsonl(path)
        else:
            chunks = []

        chunk_tensor = self._chunks_to_tensor(chunks)
        if self.use_cache and chunk_tensor.numel() > 0:
            self._save_cached_chunks(cache_path, metadata, chunk_tensor)
        if self.verbose:
            print(f"loaded {path.name}: {chunk_tensor.size(0)} chunks", flush=True)
        return chunk_tensor

    def _chunks_to_tensor(self, chunks: list[list[int]]) -> Tensor:
        if not chunks:
            return torch.empty((0, self.seq_len), dtype=torch.long)
        return torch.tensor(chunks, dtype=torch.long)

    def _tokenizer_signature(self) -> str:
        signature = getattr(self.tokenizer, "cache_signature", None)
        if isinstance(signature, str) and signature:
            return signature
        tokenizer_type = type(self.tokenizer)
        return f"{tokenizer_type.__module__}.{tokenizer_type.__qualname__}"

    def _cache_metadata(self, path: Path) -> dict[str, int | str]:
        stat = path.stat()
        return {
            "version": CHUNK_CACHE_VERSION,
            "path": str(path.resolve()),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "seq_len": self.seq_len,
            "pad_token_id": self.pad_token_id,
            "tokenizer": self.tokenizer_signature,
        }

    def _cache_path(self, path: Path) -> Path:
        cache_key = "|".join(
            [
                str(path.resolve()),
                str(self.seq_len),
                str(self.pad_token_id),
                self.tokenizer_signature,
            ]
        )
        digest = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()[:16]
        return self.cache_dir / f"{path.stem}_{digest}.pt"

    def _load_cached_chunks(self, cache_path: Path, metadata: dict[str, int | str]) -> Tensor | None:
        if not cache_path.exists():
            return None
        try:
            payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        except Exception:
            return None
        if not isinstance(payload, dict) or payload.get("metadata") != metadata:
            return None
        chunks = payload.get("chunks")
        if not isinstance(chunks, Tensor):
            return None
        if chunks.ndim != 2 or chunks.size(1) != self.seq_len:
            return None
        return chunks.long()

    def _save_cached_chunks(
        self,
        cache_path: Path,
        metadata: dict[str, int | str],
        chunks: Tensor,
    ) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"metadata": metadata, "chunks": chunks.cpu()}, cache_path)

    def _chunks_from_jsonl(self, path: Path) -> list[list[int]]:
        chunks: list[list[int]] = []
        with path.open("r", encoding="utf-8") as dataset_file:
            for line in dataset_file:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = record.get("text") if isinstance(record, dict) else None
                if not isinstance(text, str) or not text:
                    continue
                chunks.extend(self._chunks_from_text(text))
        return chunks

    def _chunks_from_text(self, text: str) -> list[list[int]]:
        token_ids = self.tokenizer.encode(text)
        if not token_ids:
            return []

        chunks: list[list[int]] = []
        for start in range(0, len(token_ids), self.seq_len):
            chunk = token_ids[start : start + self.seq_len]
            if len(chunk) < self.seq_len:
                chunk = chunk + [self.pad_token_id] * (self.seq_len - len(chunk))
            chunks.append(chunk)
        return chunks
