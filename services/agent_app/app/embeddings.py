"""Провайдер мультиязычных эмбеддингов на базе fastembed ONNX (paraphrase-multilingual-MiniLM-L12-v2)."""
from __future__ import annotations

import hashlib
import math
import re
from typing import Sequence

TOKEN_RE = re.compile(r"[a-zA-Zа-яА-ЯёЁ0-9]+(?:-[a-zA-Zа-яА-ЯёЁ0-9]+)*")


class EmbeddingProvider:
    def __init__(
        self,
        *,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        dimension: int = 384,
        query_prefix: str = "",
        passage_prefix: str = "",
        backend: str = "fastembed",
    ) -> None:
        self.model_name = model_name
        self.dimension = dimension
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self.backend = backend
        self._model = None

    def _get_model(self):
        if self._model is None and self.backend == "fastembed":
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    def _hash_embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        tokens = TOKEN_RE.findall(text.lower())
        if not tokens:
            return vec
        for tok in tokens:
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        prefixed = [f"{self.passage_prefix}{t}" for t in texts]
        if self.backend == "hash":
            return [self._hash_embed(t) for t in prefixed]
        model = self._get_model()
        return [v.tolist() for v in model.embed(prefixed)]

    def embed_query(self, text: str) -> list[float]:
        prefixed = f"{self.query_prefix}{text}"
        if self.backend == "hash":
            return self._hash_embed(prefixed)
        model = self._get_model()
        return next(iter(model.embed([prefixed]))).tolist()
