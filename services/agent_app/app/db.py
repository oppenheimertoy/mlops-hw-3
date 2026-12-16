"""Слой хранения в PostgreSQL для диалогов, памяти, предложений, базы знаний и трасс."""
from __future__ import annotations

import hashlib
import json
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any

import psycopg
from psycopg.rows import dict_row


def _now() -> datetime:
    return datetime.now(timezone.utc)


def canonical_hash(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class Database:
    def __init__(self, dsn: str) -> None:
        self.dsn = dsn

    @contextmanager
    def connect(self):
        conn = psycopg.connect(self.dsn, row_factory=dict_row)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def check_health(self) -> bool:
        try:
            with self.connect() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1")
                    return cur.fetchone() is not None
        except Exception:
            return False

    def init_schema(self) -> None:
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS conversations (
                        namespace TEXT NOT NULL DEFAULT 'default',
                        conversation_id TEXT NOT NULL,
                        user_id TEXT NOT NULL,
                        tenant_id TEXT NOT NULL,
                        title TEXT NOT NULL DEFAULT '',
                        created_at TIMESTAMPTZ NOT NULL,
                        updated_at TIMESTAMPTZ NOT NULL,
                        PRIMARY KEY (namespace, conversation_id)
                    );

                    CREATE TABLE IF NOT EXISTS messages (
                        message_id TEXT PRIMARY KEY,
                        namespace TEXT NOT NULL DEFAULT 'default',
                        conversation_id TEXT NOT NULL,
                        request_id TEXT,
                        role TEXT NOT NULL,
                        content TEXT NOT NULL,
                        sources_json JSONB NOT NULL DEFAULT '[]'::jsonb,
                        status TEXT NOT NULL DEFAULT 'completed',
                        created_at TIMESTAMPTZ NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_messages_conv
                        ON messages (namespace, conversation_id, created_at);

                    CREATE TABLE IF NOT EXISTS requests (
                        request_id TEXT PRIMARY KEY,
                        namespace TEXT NOT NULL DEFAULT 'default',
                        conversation_id TEXT NOT NULL,
                        user_id TEXT NOT NULL,
                        tenant_id TEXT NOT NULL,
                        idempotency_key TEXT,
                        request_hash TEXT NOT NULL,
                        config_version TEXT NOT NULL,
                        status TEXT NOT NULL,
                        response_text TEXT NOT NULL DEFAULT '',
                        sources_json JSONB NOT NULL DEFAULT '[]'::jsonb,
                        proposal_json JSONB,
                        error_code TEXT,
                        error_message TEXT,
                        metrics_json JSONB NOT NULL DEFAULT '{}'::jsonb,
                        trace_id TEXT NOT NULL,
                        created_at TIMESTAMPTZ NOT NULL,
                        updated_at TIMESTAMPTZ NOT NULL
                    );
                    CREATE UNIQUE INDEX IF NOT EXISTS idx_requests_idempotency
                        ON requests (namespace, user_id, conversation_id, idempotency_key)
                        WHERE idempotency_key IS NOT NULL;

                    CREATE TABLE IF NOT EXISTS memories (
                        memory_id TEXT PRIMARY KEY,
                        namespace TEXT NOT NULL DEFAULT 'default',
                        user_id TEXT NOT NULL,
                        tenant_id TEXT NOT NULL,
                        memory_key TEXT NOT NULL,
                        value TEXT NOT NULL,
                        version INTEGER NOT NULL DEFAULT 1,
                        deleted BOOLEAN NOT NULL DEFAULT FALSE,
                        created_at TIMESTAMPTZ NOT NULL,
                        updated_at TIMESTAMPTZ NOT NULL,
                        UNIQUE (namespace, user_id, memory_key)
                    );
                    CREATE INDEX IF NOT EXISTS idx_memories_owner
                        ON memories (namespace, user_id, deleted);

                    CREATE TABLE IF NOT EXISTS proposals (
                        proposal_id TEXT PRIMARY KEY,
                        namespace TEXT NOT NULL DEFAULT 'default',
                        conversation_id TEXT NOT NULL,
                        user_id TEXT NOT NULL,
                        tenant_id TEXT NOT NULL,
                        service_id TEXT NOT NULL,
                        subject TEXT NOT NULL,
                        description TEXT NOT NULL,
                        priority TEXT NOT NULL,
                        content_hash TEXT NOT NULL,
                        status TEXT NOT NULL DEFAULT 'pending',
                        ticket_id TEXT,
                        created_at TIMESTAMPTZ NOT NULL,
                        updated_at TIMESTAMPTZ NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_proposals_conv
                        ON proposals (namespace, conversation_id, created_at DESC);

                    CREATE TABLE IF NOT EXISTS knowledge_documents (
                        namespace TEXT NOT NULL DEFAULT 'default',
                        document_id TEXT NOT NULL,
                        version INTEGER NOT NULL,
                        title TEXT NOT NULL,
                        text TEXT NOT NULL,
                        scope TEXT NOT NULL,
                        tenant_id TEXT,
                        status TEXT NOT NULL,
                        source_kind TEXT NOT NULL,
                        corpus_version TEXT NOT NULL,
                        indexed_at TIMESTAMPTZ NOT NULL,
                        PRIMARY KEY (namespace, document_id, version)
                    );

                    CREATE TABLE IF NOT EXISTS knowledge_chunks (
                        namespace TEXT NOT NULL DEFAULT 'default',
                        chunk_id TEXT NOT NULL,
                        document_id TEXT NOT NULL,
                        version INTEGER NOT NULL,
                        chunk_index INTEGER NOT NULL,
                        title TEXT NOT NULL,
                        text TEXT NOT NULL,
                        scope TEXT NOT NULL,
                        tenant_id TEXT,
                        status TEXT NOT NULL,
                        source_kind TEXT NOT NULL,
                        index_version TEXT NOT NULL,
                        PRIMARY KEY (namespace, chunk_id)
                    );
                    CREATE INDEX IF NOT EXISTS idx_chunks_active
                        ON knowledge_chunks (namespace, status, scope, tenant_id);

                    CREATE TABLE IF NOT EXISTS tool_audit_log (
                        id BIGSERIAL PRIMARY KEY,
                        namespace TEXT NOT NULL DEFAULT 'default',
                        request_id TEXT NOT NULL,
                        trace_id TEXT NOT NULL,
                        user_id TEXT NOT NULL,
                        tenant_id TEXT NOT NULL,
                        tool_name TEXT NOT NULL,
                        arguments_json JSONB NOT NULL,
                        result_status TEXT NOT NULL,
                        result_json JSONB NOT NULL,
                        duration_ms DOUBLE PRECISION NOT NULL,
                        created_at TIMESTAMPTZ NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS traces (
                        trace_id TEXT PRIMARY KEY,
                        namespace TEXT NOT NULL DEFAULT 'default',
                        request_id TEXT NOT NULL,
                        config_version TEXT NOT NULL,
                        user_id TEXT NOT NULL,
                        tenant_id TEXT NOT NULL,
                        payload_json JSONB NOT NULL,
                        created_at TIMESTAMPTZ NOT NULL
                    );
                    """
                )

    def reset_namespace(self, namespace: str) -> None:
        if namespace == "default":
            raise ValueError("Refusing to reset default namespace")
        with self.connect() as conn:
            with conn.cursor() as cur:
                for table in (
                    "messages",
                    "requests",
                    "conversations",
                    "memories",
                    "proposals",
                    "knowledge_chunks",
                    "knowledge_documents",
                    "tool_audit_log",
                    "traces",
                ):
                    cur.execute(f"DELETE FROM {table} WHERE namespace = %s", (namespace,))

    def create_conversation(
        self,
        *,
        namespace: str,
        user_id: str,
        tenant_id: str,
        title: str = "",
        conversation_id: str | None = None,
    ) -> dict[str, Any]:
        cid = conversation_id or f"conv_{uuid.uuid4().hex[:12]}"
        now = _now()
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO conversations (namespace, conversation_id, user_id, tenant_id, title, created_at, updated_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (namespace, conversation_id) DO NOTHING
                    """,
                    (namespace, cid, user_id, tenant_id, title, now, now),
                )
                cur.execute(
                    "SELECT * FROM conversations WHERE namespace = %s AND conversation_id = %s",
                    (namespace, cid),
                )
                return dict(cur.fetchone())

    def get_conversation(self, *, namespace: str, conversation_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT * FROM conversations WHERE namespace = %s AND conversation_id = %s",
                    (namespace, conversation_id),
                )
                row = cur.fetchone()
                return dict(row) if row else None

    def list_messages(self, *, namespace: str, conversation_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT message_id, conversation_id, request_id, role, content, sources_json, status, created_at
                    FROM messages
                    WHERE namespace = %s AND conversation_id = %s AND status = 'completed'
                    ORDER BY created_at ASC, message_id ASC
                    """,
                    (namespace, conversation_id),
                )
                return [dict(r) for r in cur.fetchall()]

    def add_completed_turn(
        self,
        *,
        namespace: str,
        conversation_id: str,
        request_id: str,
        user_text: str,
        assistant_text: str,
        sources: list[dict[str, Any]],
    ) -> None:
        now = _now()
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO messages (message_id, namespace, conversation_id, request_id, role, content, sources_json, status, created_at)
                    VALUES (%s, %s, %s, %s, 'user', %s, '[]'::jsonb, 'completed', %s)
                    """,
                    (f"msg_{uuid.uuid4().hex[:14]}", namespace, conversation_id, request_id, user_text, now),
                )
                cur.execute(
                    """
                    INSERT INTO messages (message_id, namespace, conversation_id, request_id, role, content, sources_json, status, created_at)
                    VALUES (%s, %s, %s, %s, 'assistant', %s, %s::jsonb, 'completed', %s)
                    """,
                    (
                        f"msg_{uuid.uuid4().hex[:14]}",
                        namespace,
                        conversation_id,
                        request_id,
                        assistant_text,
                        json.dumps(sources, ensure_ascii=False),
                        _now(),
                    ),
                )
                cur.execute(
                    "UPDATE conversations SET updated_at = %s WHERE namespace = %s AND conversation_id = %s",
                    (_now(), namespace, conversation_id),
                )

    def get_request_by_idempotency(
        self,
        *,
        namespace: str,
        user_id: str,
        conversation_id: str,
        idempotency_key: str,
    ) -> dict[str, Any] | None:
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT * FROM requests
                    WHERE namespace = %s AND user_id = %s AND conversation_id = %s AND idempotency_key = %s
                    """,
                    (namespace, user_id, conversation_id, idempotency_key),
                )
                row = cur.fetchone()
                return dict(row) if row else None

    def create_request(
        self,
        *,
        request_id: str,
        namespace: str,
        conversation_id: str,
        user_id: str,
        tenant_id: str,
        idempotency_key: str | None,
        request_hash: str,
        config_version: str,
        trace_id: str,
    ) -> None:
        now = _now()
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO requests (
                        request_id, namespace, conversation_id, user_id, tenant_id,
                        idempotency_key, request_hash, config_version, status, trace_id,
                        created_at, updated_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'running', %s, %s, %s)
                    """,
                    (
                        request_id,
                        namespace,
                        conversation_id,
                        user_id,
                        tenant_id,
                        idempotency_key,
                        request_hash,
                        config_version,
                        trace_id,
                        now,
                        now,
                    ),
                )

    def reset_request_for_retry(
        self,
        *,
        request_id: str,
        config_version: str,
        trace_id: str,
    ) -> None:
        now = _now()
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE requests
                    SET status = 'running',
                        config_version = %s,
                        trace_id = %s,
                        response_text = '',
                        sources_json = '[]'::jsonb,
                        proposal_json = NULL,
                        error_code = NULL,
                        error_message = NULL,
                        updated_at = %s
                    WHERE request_id = %s
                    """,
                    (config_version, trace_id, now, request_id),
                )

    def finish_request(
        self,
        *,
        request_id: str,
        status: str,
        response_text: str = "",
        sources: list[dict[str, Any]] | None = None,
        proposal: dict[str, Any] | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
        metrics: dict[str, Any] | None = None,
    ) -> None:
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE requests
                    SET status = %s,
                        response_text = %s,
                        sources_json = %s::jsonb,
                        proposal_json = %s::jsonb,
                        error_code = %s,
                        error_message = %s,
                        metrics_json = %s::jsonb,
                        updated_at = %s
                    WHERE request_id = %s
                    """,
                    (
                        status,
                        response_text,
                        json.dumps(sources or [], ensure_ascii=False),
                        json.dumps(proposal, ensure_ascii=False) if proposal is not None else None,
                        error_code,
                        error_message,
                        json.dumps(metrics or {}, ensure_ascii=False),
                        _now(),
                        request_id,
                    ),
                )

    def get_request(self, *, namespace: str, request_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT * FROM requests WHERE namespace = %s AND request_id = %s",
                    (namespace, request_id),
                )
                row = cur.fetchone()
                return dict(row) if row else None

    def upsert_memory(
        self,
        *,
        namespace: str,
        user_id: str,
        tenant_id: str,
        memory_key: str,
        value: str,
    ) -> dict[str, Any]:
        now = _now()
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT * FROM memories
                    WHERE namespace = %s AND user_id = %s AND memory_key = %s
                    """,
                    (namespace, user_id, memory_key),
                )
                existing = cur.fetchone()
                if existing is None:
                    memory_id = str(uuid.uuid4())
                    cur.execute(
                        """
                        INSERT INTO memories
                        (memory_id, namespace, user_id, tenant_id, memory_key, value, version, deleted, created_at, updated_at)
                        VALUES (%s, %s, %s, %s, %s, %s, 1, FALSE, %s, %s)
                        RETURNING *
                        """,
                        (memory_id, namespace, user_id, tenant_id, memory_key, value, now, now),
                    )
                else:
                    cur.execute(
                        """
                        UPDATE memories
                        SET value = %s, version = version + 1, deleted = FALSE, updated_at = %s
                        WHERE memory_id = %s
                        RETURNING *
                        """,
                        (value, now, existing["memory_id"]),
                    )
                return dict(cur.fetchone())

    def delete_memory(
        self,
        *,
        namespace: str,
        user_id: str,
        memory_key: str,
    ) -> dict[str, Any] | None:
        now = _now()
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE memories
                    SET deleted = TRUE, version = version + 1, updated_at = %s
                    WHERE namespace = %s AND user_id = %s AND memory_key = %s
                    RETURNING *
                    """,
                    (now, namespace, user_id, memory_key),
                )
                row = cur.fetchone()
                return dict(row) if row else None

    def list_active_memories(
        self,
        *,
        namespace: str,
        user_id: str | None = None,
    ) -> list[dict[str, Any]]:
        with self.connect() as conn:
            with conn.cursor() as cur:
                if user_id is not None:
                    cur.execute(
                        """
                        SELECT * FROM memories
                        WHERE namespace = %s AND user_id = %s AND deleted = FALSE
                        ORDER BY updated_at DESC
                        """,
                        (namespace, user_id),
                    )
                else:
                    cur.execute(
                        """
                        SELECT * FROM memories
                        WHERE namespace = %s AND deleted = FALSE
                        ORDER BY updated_at DESC
                        """,
                        (namespace,),
                    )
                return [dict(r) for r in cur.fetchall()]

    def verify_memories_batch(
        self,
        *,
        namespace: str,
        user_id: str,
        memory_ids: list[str],
    ) -> dict[str, dict[str, Any]]:
        if not memory_ids:
            return {}
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT * FROM memories
                    WHERE namespace = %s AND user_id = %s AND deleted = FALSE AND memory_id = ANY(%s)
                    """,
                    (namespace, user_id, memory_ids),
                )
                return {r["memory_id"]: dict(r) for r in cur.fetchall()}

    def create_proposal(
        self,
        *,
        namespace: str,
        conversation_id: str,
        user_id: str,
        tenant_id: str,
        service_id: str,
        subject: str,
        description: str,
        priority: str,
    ) -> dict[str, Any]:
        now = _now()
        proposal_id = f"prop_{uuid.uuid4().hex[:12]}"
        content_hash = canonical_hash(
            {
                "user_id": user_id,
                "tenant_id": tenant_id,
                "service_id": service_id,
                "subject": subject,
                "description": description,
                "priority": priority,
            }
        )
        with self.connect() as conn:
            with conn.cursor() as cur:
                # Помечаем прежние ожидающие предложения в этом диалоге устаревшими, чтобы их нельзя было подтвердить после правок
                cur.execute(
                    """
                    UPDATE proposals
                    SET status = 'superseded', updated_at = %s
                    WHERE namespace = %s AND conversation_id = %s AND user_id = %s AND status = 'pending'
                    """,
                    (now, namespace, conversation_id, user_id),
                )
                cur.execute(
                    """
                    INSERT INTO proposals (
                        proposal_id, namespace, conversation_id, user_id, tenant_id,
                        service_id, subject, description, priority, content_hash,
                        status, created_at, updated_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'pending', %s, %s)
                    RETURNING *
                    """,
                    (
                        proposal_id,
                        namespace,
                        conversation_id,
                        user_id,
                        tenant_id,
                        service_id,
                        subject,
                        description,
                        priority,
                        content_hash,
                        now,
                        now,
                    ),
                )
                return dict(cur.fetchone())

    def get_proposal(self, *, namespace: str, proposal_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT * FROM proposals WHERE namespace = %s AND proposal_id = %s",
                    (namespace, proposal_id),
                )
                row = cur.fetchone()
                return dict(row) if row else None

    def get_latest_proposal(
        self, *, namespace: str, conversation_id: str, user_id: str
    ) -> dict[str, Any] | None:
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT * FROM proposals
                    WHERE namespace = %s AND conversation_id = %s AND user_id = %s
                    ORDER BY created_at DESC LIMIT 1
                    """,
                    (namespace, conversation_id, user_id),
                )
                row = cur.fetchone()
                return dict(row) if row else None

    def mark_proposal_confirmed(
        self, *, namespace: str, proposal_id: str, ticket_id: str
    ) -> dict[str, Any]:
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE proposals
                    SET status = 'confirmed', ticket_id = %s, updated_at = %s
                    WHERE namespace = %s AND proposal_id = %s
                    RETURNING *
                    """,
                    (ticket_id, _now(), namespace, proposal_id),
                )
                return dict(cur.fetchone())

    def upsert_knowledge_document(
        self,
        *,
        namespace: str,
        doc: dict[str, Any],
        chunks: list[dict[str, Any]],
        corpus_version: str,
        index_version: str,
    ) -> list[str]:
        """Сохраняет или обновляет документ базы знаний и его фрагменты. Возвращает устаревшие chunk_id для удаления из Qdrant."""
        now = _now()
        obsolete_chunk_ids: list[str] = []
        with self.connect() as conn:
            with conn.cursor() as cur:
                # Если эта версия документа актуальна, переводим все остальные версии того же document_id в статус obsolete
                if doc["status"] == "current":
                    cur.execute(
                        """
                        SELECT chunk_id FROM knowledge_chunks
                        WHERE namespace = %s AND document_id = %s AND version != %s
                        """,
                        (namespace, doc["document_id"], doc["version"]),
                    )
                    obsolete_chunk_ids.extend(r["chunk_id"] for r in cur.fetchall())
                    cur.execute(
                        """
                        UPDATE knowledge_documents
                        SET status = 'obsolete'
                        WHERE namespace = %s AND document_id = %s AND version != %s AND status = 'current'
                        """,
                        (namespace, doc["document_id"], doc["version"]),
                    )
                    cur.execute(
                        """
                        UPDATE knowledge_chunks
                        SET status = 'obsolete'
                        WHERE namespace = %s AND document_id = %s AND version != %s AND status = 'current'
                        """,
                        (namespace, doc["document_id"], doc["version"]),
                    )

                cur.execute(
                    """
                    INSERT INTO knowledge_documents
                    (namespace, document_id, version, title, text, scope, tenant_id, status, source_kind, corpus_version, indexed_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (namespace, document_id, version) DO UPDATE SET
                        title = EXCLUDED.title,
                        text = EXCLUDED.text,
                        scope = EXCLUDED.scope,
                        tenant_id = EXCLUDED.tenant_id,
                        status = EXCLUDED.status,
                        source_kind = EXCLUDED.source_kind,
                        corpus_version = EXCLUDED.corpus_version,
                        indexed_at = EXCLUDED.indexed_at
                    """,
                    (
                        namespace,
                        doc["document_id"],
                        doc["version"],
                        doc["title"],
                        doc["text"],
                        doc["scope"],
                        doc.get("tenant_id"),
                        doc["status"],
                        doc.get("source_kind", "manual"),
                        corpus_version,
                        now,
                    ),
                )

                # Идемпотентно пересоздаём фрагменты для конкретной пары (document_id, version)
                cur.execute(
                    """
                    SELECT chunk_id FROM knowledge_chunks
                    WHERE namespace = %s AND document_id = %s AND version = %s
                    """,
                    (namespace, doc["document_id"], doc["version"]),
                )
                prev_same_ver = {r["chunk_id"] for r in cur.fetchall()}
                new_ids = {c["chunk_id"] for c in chunks}
                obsolete_chunk_ids.extend(prev_same_ver - new_ids)

                cur.execute(
                    """
                    DELETE FROM knowledge_chunks
                    WHERE namespace = %s AND document_id = %s AND version = %s
                    """,
                    (namespace, doc["document_id"], doc["version"]),
                )
                for c in chunks:
                    cur.execute(
                        """
                        INSERT INTO knowledge_chunks
                        (namespace, chunk_id, document_id, version, chunk_index, title, text, scope, tenant_id, status, source_kind, index_version)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            namespace,
                            c["chunk_id"],
                            c["document_id"],
                            c["version"],
                            c["chunk_index"],
                            c["title"],
                            c["text"],
                            c["scope"],
                            c.get("tenant_id"),
                            c["status"],
                            c.get("source_kind", "manual"),
                            index_version,
                        ),
                    )
        return obsolete_chunk_ids

    def list_authorized_current_chunks(
        self,
        *,
        namespace: str,
        tenant_id: str,
        role: str,
    ) -> list[dict[str, Any]]:
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT chunk_id, document_id, version, chunk_index, title, text, scope, tenant_id, status, source_kind, index_version
                    FROM knowledge_chunks
                    WHERE namespace = %s AND status = 'current' AND scope = 'public'
                    ORDER BY document_id, version, chunk_index
                    """,
                    (namespace,),
                )
                return [dict(r) for r in cur.fetchall()]

    def count_knowledge(self, *, namespace: str) -> dict[str, int]:
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT COUNT(*) AS cnt FROM knowledge_documents WHERE namespace = %s",
                    (namespace,),
                )
                docs = cur.fetchone()["cnt"]
                cur.execute(
                    "SELECT COUNT(*) AS cnt FROM knowledge_documents WHERE namespace = %s AND status = 'current'",
                    (namespace,),
                )
                current_docs = cur.fetchone()["cnt"]
                cur.execute(
                    "SELECT COUNT(*) AS cnt FROM knowledge_chunks WHERE namespace = %s AND status = 'current'",
                    (namespace,),
                )
                current_chunks = cur.fetchone()["cnt"]
                return {
                    "documents_total": docs,
                    "documents_current": current_docs,
                    "chunks_current": current_chunks,
                }

    def log_tool_call(
        self,
        *,
        namespace: str,
        request_id: str,
        trace_id: str,
        user_id: str,
        tenant_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        result_status: str,
        result: dict[str, Any],
        duration_ms: float,
    ) -> None:
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO tool_audit_log
                    (namespace, request_id, trace_id, user_id, tenant_id, tool_name, arguments_json, result_status, result_json, duration_ms, created_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s::jsonb, %s, %s)
                    """,
                    (
                        namespace,
                        request_id,
                        trace_id,
                        user_id,
                        tenant_id,
                        tool_name,
                        json.dumps(arguments, ensure_ascii=False),
                        result_status,
                        json.dumps(result, ensure_ascii=False),
                        duration_ms,
                        _now(),
                    ),
                )

    def save_trace(
        self,
        *,
        trace_id: str,
        namespace: str,
        request_id: str,
        config_version: str,
        user_id: str,
        tenant_id: str,
        payload: dict[str, Any],
    ) -> None:
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO traces (trace_id, namespace, request_id, config_version, user_id, tenant_id, payload_json, created_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s)
                    ON CONFLICT (trace_id) DO UPDATE SET payload_json = EXCLUDED.payload_json
                    """,
                    (
                        trace_id,
                        namespace,
                        request_id,
                        config_version,
                        user_id,
                        tenant_id,
                        json.dumps(payload, ensure_ascii=False),
                        _now(),
                    ),
                )

    def get_trace(self, *, trace_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT * FROM traces WHERE trace_id = %s", (trace_id,))
                row = cur.fetchone()
                return dict(row) if row else None

    def list_traces(self, *, namespace: str, limit: int = 50) -> list[dict[str, Any]]:
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT trace_id, request_id, config_version, user_id, tenant_id, created_at
                    FROM traces WHERE namespace = %s
                    ORDER BY created_at DESC LIMIT %s
                    """,
                    (namespace, limit),
                )
                return [dict(r) for r in cur.fetchall()]
