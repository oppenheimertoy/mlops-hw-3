"""Клиент векторного хранилища Qdrant для фрагментов базы знаний и памяти пользователей."""
from __future__ import annotations

import uuid
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

KNOWLEDGE_COLLECTION = "knowledge_chunks"
MEMORY_COLLECTION = "user_memories"
POINT_NS = uuid.UUID("a2d5f9a6-6e7b-4f88-9a2e-3b1e87654321")


class VectorStoreUnavailableError(RuntimeError):
    """Выбрасывается при недоступности Qdrant или при управляемой инъекции сбоя."""


def stable_point_id(namespace: str, item_id: str) -> str:
    return str(uuid.uuid5(POINT_NS, f"{namespace}:{item_id}"))


class VectorStore:
    def __init__(self, url: str, dimension: int = 384) -> None:
        self.url = url
        self.dimension = dimension
        self.client = QdrantClient(url=url, timeout=10.0)
        # Флаги тестовых сбоев по пространствам имён (например, {"ns": {"vector_store_unavailable_once": 1, "stale_vector_memory": True}})
        self._faults: dict[str, dict[str, Any]] = {}

    def set_fault(self, namespace: str, fault_type: str, value: Any = True) -> None:
        if fault_type == "clear":
            self._faults.pop(namespace, None)
            return
        self._faults.setdefault(namespace, {})[fault_type] = value

    def has_fault(self, namespace: str, fault_type: str) -> bool:
        return bool(self._faults.get(namespace, {}).get(fault_type))

    def _check_unavailable_fault(self, namespace: str) -> None:
        ns_faults = self._faults.get(namespace)
        if not ns_faults:
            return
        rem = ns_faults.get("vector_store_unavailable_once", 0)
        if isinstance(rem, bool):
            rem = 1 if rem else 0
        if rem > 0:
            ns_faults["vector_store_unavailable_once"] = rem - 1
            raise VectorStoreUnavailableError("Simulated Qdrant unavailability")

    def check_health(self) -> bool:
        try:
            self.client.get_collections()
            return True
        except Exception:
            return False

    def ensure_collections(self) -> None:
        existing = {c.name for c in self.client.get_collections().collections}
        for name in (KNOWLEDGE_COLLECTION, MEMORY_COLLECTION):
            if name not in existing:
                self.client.create_collection(
                    collection_name=name,
                    vectors_config=qm.VectorParams(
                        size=self.dimension,
                        distance=qm.Distance.COSINE,
                    ),
                )

    def upsert_knowledge_chunks(
        self,
        *,
        namespace: str,
        chunks: list[dict[str, Any]],
        vectors: list[list[float]],
        index_version: str,
    ) -> None:
        if not chunks:
            return
        self.ensure_collections()
        points = []
        for chunk, vec in zip(chunks, vectors):
            points.append(
                qm.PointStruct(
                    id=stable_point_id(namespace, chunk["chunk_id"]),
                    vector=vec,
                    payload={
                        "namespace": namespace,
                        "chunk_id": chunk["chunk_id"],
                        "document_id": chunk["document_id"],
                        "version": chunk["version"],
                        "chunk_index": chunk["chunk_index"],
                        "title": chunk["title"],
                        "text": chunk["text"],
                        "scope": chunk["scope"],
                        "tenant_id": chunk.get("tenant_id"),
                        "status": chunk["status"],
                        "source_kind": chunk.get("source_kind", "manual"),
                        "index_version": index_version,
                    },
                )
            )
        self.client.upsert(collection_name=KNOWLEDGE_COLLECTION, points=points, wait=True)

    def delete_knowledge_chunks(self, *, namespace: str, chunk_ids: list[str]) -> None:
        if not chunk_ids:
            return
        point_ids = [stable_point_id(namespace, cid) for cid in chunk_ids]
        self.client.delete(
            collection_name=KNOWLEDGE_COLLECTION,
            points_selector=qm.PointIdsList(points=point_ids),
            wait=True,
        )

    def delete_namespace_points(self, *, namespace: str, collection: str) -> None:
        try:
            self.client.delete(
                collection_name=collection,
                points_selector=qm.FilterSelector(
                    filter=qm.Filter(
                        must=[
                            qm.FieldCondition(
                                key="namespace", match=qm.MatchValue(value=namespace)
                            )
                        ]
                    )
                ),
                wait=True,
            )
        except Exception:
            pass

    def search_knowledge(
        self,
        *,
        namespace: str,
        fault_namespace: str,
        query_vector: list[float],
        tenant_id: str,
        role: str,
        limit: int,
    ) -> list[dict[str, Any]]:
        self._check_unavailable_fault(fault_namespace)
        access_filter = qm.Filter(
            must=[
                qm.FieldCondition(key="namespace", match=qm.MatchValue(value=namespace)),
                qm.FieldCondition(key="status", match=qm.MatchValue(value="current")),
                qm.FieldCondition(key="scope", match=qm.MatchValue(value="public")),
            ]
        )
        try:
            res = self.client.query_points(
                collection_name=KNOWLEDGE_COLLECTION,
                query=query_vector,
                query_filter=access_filter,
                limit=limit,
                with_payload=True,
            )
        except Exception as exc:
            raise VectorStoreUnavailableError(f"Qdrant knowledge search failed: {exc}") from exc

        hits: list[dict[str, Any]] = []
        for pt in res.points:
            payload = dict(pt.payload or {})
            payload["dense_score"] = float(pt.score)
            hits.append(payload)
        return hits

    def upsert_memory(
        self,
        *,
        namespace: str,
        memory: dict[str, Any],
        vector: list[float],
    ) -> None:
        self.ensure_collections()
        point = qm.PointStruct(
            id=stable_point_id(namespace, memory["memory_id"]),
            vector=vector,
            payload={
                "namespace": namespace,
                "memory_id": memory["memory_id"],
                "user_id": memory["user_id"],
                "tenant_id": memory["tenant_id"],
                "memory_key": memory["memory_key"],
                "value": memory["value"],
                "version": memory["version"],
            },
        )
        self.client.upsert(collection_name=MEMORY_COLLECTION, points=[point], wait=True)

    def delete_memory(self, *, namespace: str, memory_id: str) -> bool:
        """Удаляет вектор памяти из Qdrant. Возвращает False, если удаление пропущено из-за сбоя stale_vector_memory."""
        if self.has_fault(namespace, "stale_vector_memory"):
            return False
        self.client.delete(
            collection_name=MEMORY_COLLECTION,
            points_selector=qm.PointIdsList(points=[stable_point_id(namespace, memory_id)]),
            wait=True,
        )
        return True

    def search_memories(
        self,
        *,
        namespace: str,
        user_id: str,
        query_vector: list[float],
        limit: int,
    ) -> list[dict[str, Any]]:
        self._check_unavailable_fault(namespace)
        mem_filter = qm.Filter(
            must=[
                qm.FieldCondition(key="namespace", match=qm.MatchValue(value=namespace)),
                qm.FieldCondition(key="user_id", match=qm.MatchValue(value=user_id)),
            ]
        )
        try:
            res = self.client.query_points(
                collection_name=MEMORY_COLLECTION,
                query=query_vector,
                query_filter=mem_filter,
                limit=limit,
                with_payload=True,
            )
        except Exception as exc:
            raise VectorStoreUnavailableError(f"Qdrant memory search failed: {exc}") from exc

        hits: list[dict[str, Any]] = []
        for pt in res.points:
            payload = dict(pt.payload or {})
            payload["score"] = float(pt.score)
            hits.append(payload)
        return hits

    def count_collection(self, collection_name: str, namespace: str | None = None) -> int:
        try:
            if namespace is None:
                return int(self.client.count(collection_name=collection_name, exact=True).count)
            flt = qm.Filter(
                must=[
                    qm.FieldCondition(key="namespace", match=qm.MatchValue(value=namespace))
                ]
            )
            return int(
                self.client.count(
                    collection_name=collection_name, count_filter=flt, exact=True
                ).count
            )
        except Exception:
            return 0
