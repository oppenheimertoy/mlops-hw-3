"""Сервис долговременной памяти пользователей с проверкой актуальности по источнику истины в PostgreSQL."""
from __future__ import annotations

from typing import Any

from .config import AppSettings, Identity
from .db import Database
from .embeddings import EmbeddingProvider
from .vector_store import MEMORY_COLLECTION, VectorStore, VectorStoreUnavailableError


class MemoryService:
    def __init__(
        self,
        *,
        db: Database,
        vector_store: VectorStore,
        embedder: EmbeddingProvider,
        settings: AppSettings,
    ) -> None:
        self.db = db
        self.vector_store = vector_store
        self.embedder = embedder
        self.settings = settings

    def _embed_memory_text(self, memory_key: str, value: str) -> list[float]:
        return self.embedder.embed_passages([f"{memory_key}: {value}"])[0]

    def remember(
        self,
        *,
        namespace: str,
        identity: Identity,
        memory_key: str,
        value: str,
    ) -> dict[str, Any]:
        record = self.db.upsert_memory(
            namespace=namespace,
            user_id=identity.user_id,
            tenant_id=identity.tenant_id,
            memory_key=memory_key,
            value=value,
        )
        vec = self._embed_memory_text(record["memory_key"], record["value"])
        self.vector_store.upsert_memory(namespace=namespace, memory=record, vector=vec)
        return record

    def update(
        self,
        *,
        namespace: str,
        identity: Identity,
        memory_key: str,
        value: str,
    ) -> dict[str, Any]:
        return self.remember(
            namespace=namespace,
            identity=identity,
            memory_key=memory_key,
            value=value,
        )

    def delete(
        self,
        *,
        namespace: str,
        identity: Identity,
        memory_key: str,
    ) -> dict[str, Any] | None:
        record = self.db.delete_memory(
            namespace=namespace,
            user_id=identity.user_id,
            memory_key=memory_key,
        )
        if record is None:
            return None
        vector_deleted = self.vector_store.delete_memory(
            namespace=namespace, memory_id=record["memory_id"]
        )
        record["vector_deleted"] = vector_deleted
        return record

    def list_memories(self, *, namespace: str, identity: Identity) -> list[dict[str, Any]]:
        return self.db.list_active_memories(namespace=namespace, user_id=identity.user_id)

    def retrieve_relevant(
        self,
        *,
        namespace: str,
        identity: Identity,
        query: str,
    ) -> dict[str, Any]:
        """Семантический поиск памяти в Qdrant со строгой проверкой актуальности по PostgreSQL."""
        mem_cfg = self.settings.config["memory"]
        top_k = int(mem_cfg.get("top_k", 5))
        score_threshold = float(mem_cfg.get("score_threshold", 0.25))

        vector_error: str | None = None
        candidates: list[dict[str, Any]] = []
        try:
            q_vec = self.embedder.embed_query(query)
            candidates = self.vector_store.search_memories(
                namespace=namespace,
                user_id=identity.user_id,
                query_vector=q_vec,
                limit=top_k,
            )
        except VectorStoreUnavailableError as exc:
            vector_error = str(exc)

        if vector_error is not None:
            # Безопасный откат на активные записи в PostgreSQL (удалённые и чужие записи не возвращаются)
            active = self.db.list_active_memories(namespace=namespace, user_id=identity.user_id)[:top_k]
            return {
                "memories": [
                    {
                        "memory_id": m["memory_id"],
                        "memory_key": m["memory_key"],
                        "value": m["value"],
                        "version": m["version"],
                        "score": None,
                        "source": "postgres_fallback",
                    }
                    for m in active
                ],
                "vector_candidates": 0,
                "filtered_stale_or_deleted": 0,
                "vector_error": vector_error,
            }

        candidate_ids = [c["memory_id"] for c in candidates if "memory_id" in c]
        active_by_id = self.db.verify_memories_batch(
            namespace=namespace,
            user_id=identity.user_id,
            memory_ids=candidate_ids,
        )

        verified: list[dict[str, Any]] = []
        filtered_stale = 0
        for cand in candidates:
            mid = cand.get("memory_id")
            cand_version = cand.get("version")
            sot = active_by_id.get(mid)
            if sot is None or sot["deleted"] or sot["user_id"] != identity.user_id:
                filtered_stale += 1
                continue
            if cand_version is not None and int(cand_version) != int(sot["version"]):
                # Векторный индекс отстал от обновления: берём строго актуальное значение из PostgreSQL
                filtered_stale += 1
                verified.append(
                    {
                        "memory_id": sot["memory_id"],
                        "memory_key": sot["memory_key"],
                        "value": sot["value"],
                        "version": int(sot["version"]),
                        "score": round(float(cand.get("score", 0.0)), 6),
                        "source": "postgres_refreshed",
                    }
                )
                continue
            if float(cand.get("score", 0.0)) >= score_threshold:
                verified.append(
                    {
                        "memory_id": sot["memory_id"],
                        "memory_key": sot["memory_key"],
                        "value": sot["value"],
                        "version": int(sot["version"]),
                        "score": round(float(cand.get("score", 0.0)), 6),
                        "source": "qdrant_verified",
                    }
                )

        # Убираем дубликаты по memory_id с сохранением порядка
        seen: set[str] = set()
        deduped = []
        for item in verified:
            if item["memory_id"] not in seen:
                seen.add(item["memory_id"])
                deduped.append(item)

        return {
            "memories": deduped,
            "vector_candidates": len(candidates),
            "filtered_stale_or_deleted": filtered_stale,
            "vector_error": None,
        }

    def reindex_from_source_of_truth(self, *, namespace: str) -> dict[str, Any]:
        """Пересобирает векторы памяти в Qdrant строго из неудалённых записей PostgreSQL."""
        self.vector_store.ensure_collections()
        self.vector_store.delete_namespace_points(
            namespace=namespace, collection=MEMORY_COLLECTION
        )
        active = self.db.list_active_memories(namespace=namespace, user_id=None)
        if active:
            vecs = self.embedder.embed_passages(
                [f"{m['memory_key']}: {m['value']}" for m in active]
            )
            for rec, vec in zip(active, vecs):
                self.vector_store.upsert_memory(namespace=namespace, memory=rec, vector=vec)
        return {
            "namespace": namespace,
            "reindexed_active_memories": len(active),
            "qdrant_points": self.vector_store.count_collection(
                MEMORY_COLLECTION, namespace=namespace
            ),
        }
