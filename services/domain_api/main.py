"""Автономный HTTP-сервис предметной области NimbusDesk поверх service_state.json."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, Header, HTTPException, Query, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

DB_PATH = Path(os.environ.get("DOMAIN_DB_PATH", "/data/domain_state.db"))
_state_env = os.environ.get("SERVICE_STATE_PATH")
STATE_FILE = (
    Path(_state_env)
    if _state_env
    else Path(__file__).resolve().parents[2] / "data" / "service_state.json"
)
VALID_SERVICES = {"upload", "auth", "search"}
VALID_REGIONS = {"eu", "us"}
VALID_PRIORITIES = {"P1", "P2", "P3"}

app = FastAPI(title="NimbusDesk Domain API", version="1.0.0")


class CreateTicketRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    service_id: Literal["upload", "auth", "search"]
    subject: str = Field(..., min_length=1, max_length=200)
    description: str = Field(..., min_length=1, max_length=4000)
    priority: Literal["P1", "P2", "P3"] = "P2"


class FaultConfigRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fault_type: Literal[
        "lost_write_response_once",
        "http_500_once",
        "timeout_once",
        "clear",
    ]
    endpoint: str | None = None
    delay_sec: float = Field(default=6.0, ge=0.1, le=30.0)


class ResetNamespaceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    allow_default: bool = False


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical_hash(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@contextmanager
def get_conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=30.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=10000;")
    try:
        yield conn
    finally:
        conn.close()


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS identities (
                namespace TEXT NOT NULL,
                user_id TEXT NOT NULL,
                tenant_id TEXT NOT NULL,
                role TEXT NOT NULL,
                PRIMARY KEY (namespace, user_id)
            );
            CREATE TABLE IF NOT EXISTS accounts (
                namespace TEXT NOT NULL,
                tenant_id TEXT NOT NULL,
                name TEXT NOT NULL,
                plan TEXT NOT NULL,
                region TEXT NOT NULL,
                storage_used_gib INTEGER NOT NULL,
                storage_limit_gib INTEGER NOT NULL,
                PRIMARY KEY (namespace, tenant_id)
            );
            CREATE TABLE IF NOT EXISTS service_statuses (
                namespace TEXT NOT NULL,
                service_id TEXT NOT NULL,
                region TEXT NOT NULL,
                status TEXT NOT NULL,
                incident_id TEXT,
                description TEXT NOT NULL,
                PRIMARY KEY (namespace, service_id, region)
            );
            CREATE TABLE IF NOT EXISTS tickets (
                namespace TEXT NOT NULL,
                ticket_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                tenant_id TEXT NOT NULL,
                service_id TEXT NOT NULL,
                subject TEXT NOT NULL,
                description TEXT NOT NULL,
                priority TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (namespace, ticket_id)
            );
            CREATE TABLE IF NOT EXISTS idempotency_keys (
                namespace TEXT NOT NULL,
                user_id TEXT NOT NULL,
                tenant_id TEXT NOT NULL,
                idempotency_key TEXT NOT NULL,
                payload_hash TEXT NOT NULL,
                ticket_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (namespace, user_id, tenant_id, idempotency_key)
            );
            CREATE TABLE IF NOT EXISTS ticket_sequences (
                namespace TEXT PRIMARY KEY,
                next_num INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS faults (
                namespace TEXT NOT NULL,
                fault_type TEXT NOT NULL,
                endpoint TEXT NOT NULL,
                remaining INTEGER NOT NULL,
                delay_sec REAL NOT NULL,
                PRIMARY KEY (namespace, fault_type, endpoint)
            );
            """
        )


def load_fixture_state() -> dict[str, Any]:
    return json.loads(STATE_FILE.read_text(encoding="utf-8"))


def seed_namespace(namespace: str, *, reset: bool = False) -> dict[str, int]:
    fixture = load_fixture_state()
    now = _now_iso()
    with get_conn() as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            if reset:
                for table in (
                    "identities",
                    "accounts",
                    "service_statuses",
                    "tickets",
                    "idempotency_keys",
                    "faults",
                ):
                    conn.execute(f"DELETE FROM {table} WHERE namespace = ?", (namespace,))
                conn.execute("DELETE FROM ticket_sequences WHERE namespace = ?", (namespace,))

            for ident in fixture["identities"]:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO identities (namespace, user_id, tenant_id, role)
                    VALUES (?, ?, ?, ?)
                    """,
                    (namespace, ident["user_id"], ident["tenant_id"], ident["role"]),
                )
            for acc in fixture["accounts"]:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO accounts
                    (namespace, tenant_id, name, plan, region, storage_used_gib, storage_limit_gib)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        namespace,
                        acc["tenant_id"],
                        acc["name"],
                        acc["plan"],
                        acc["region"],
                        acc["storage_used_gib"],
                        acc["storage_limit_gib"],
                    ),
                )
            for st in fixture["service_statuses"]:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO service_statuses
                    (namespace, service_id, region, status, incident_id, description)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        namespace,
                        st["service_id"],
                        st["region"],
                        st["status"],
                        st["incident_id"],
                        st["description"],
                    ),
                )
            for ticket in fixture["tickets"]:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO tickets
                    (namespace, ticket_id, user_id, tenant_id, service_id, subject, description, priority, status, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        namespace,
                        ticket["ticket_id"],
                        ticket["user_id"],
                        ticket["tenant_id"],
                        ticket["service_id"],
                        ticket["subject"],
                        ticket["description"],
                        ticket["priority"],
                        ticket["status"],
                        now,
                    ),
                )
            conn.execute(
                "INSERT OR IGNORE INTO ticket_sequences (namespace, next_num) VALUES (?, 1000)",
                (namespace,),
            )
            counts = {
                "identities": conn.execute(
                    "SELECT COUNT(*) FROM identities WHERE namespace = ?", (namespace,)
                ).fetchone()[0],
                "accounts": conn.execute(
                    "SELECT COUNT(*) FROM accounts WHERE namespace = ?", (namespace,)
                ).fetchone()[0],
                "service_statuses": conn.execute(
                    "SELECT COUNT(*) FROM service_statuses WHERE namespace = ?", (namespace,)
                ).fetchone()[0],
                "tickets": conn.execute(
                    "SELECT COUNT(*) FROM tickets WHERE namespace = ?", (namespace,)
                ).fetchone()[0],
            }
            conn.execute("COMMIT")
            return counts
        except Exception:
            conn.execute("ROLLBACK")
            raise


def _ensure_namespace_seeded(namespace: str) -> None:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT 1 FROM accounts WHERE namespace = ? LIMIT 1", (namespace,)
        ).fetchone()
    if row is None:
        seed_namespace(namespace, reset=False)


def _consume_fault(namespace: str, fault_type: str, endpoint: str) -> float | None:
    with get_conn() as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            row = conn.execute(
                """
                SELECT endpoint, remaining, delay_sec FROM faults
                WHERE namespace = ? AND fault_type = ? AND remaining > 0
                  AND (endpoint = ? OR endpoint = '*')
                LIMIT 1
                """,
                (namespace, fault_type, endpoint),
            ).fetchone()
            if row is None:
                conn.execute("COMMIT")
                return None
            new_rem = row["remaining"] - 1
            if new_rem <= 0:
                conn.execute(
                    "DELETE FROM faults WHERE namespace = ? AND fault_type = ? AND endpoint = ?",
                    (namespace, fault_type, row["endpoint"]),
                )
            else:
                conn.execute(
                    "UPDATE faults SET remaining = ? WHERE namespace = ? AND fault_type = ? AND endpoint = ?",
                    (new_rem, namespace, fault_type, row["endpoint"]),
                )
            conn.execute("COMMIT")
            return float(row["delay_sec"])
        except Exception:
            conn.execute("ROLLBACK")
            raise


async def _maybe_trigger_pre_fault(namespace: str, endpoint: str) -> None:
    delay = _consume_fault(namespace, "timeout_once", endpoint)
    if delay is not None:
        await asyncio.sleep(delay)
    err = _consume_fault(namespace, "http_500_once", endpoint)
    if err is not None:
        raise HTTPException(status_code=503, detail="Injected transient domain API error")


@app.on_event("startup")
def on_startup() -> None:
    init_db()
    seed_namespace("default", reset=False)


@app.get("/health")
def health() -> dict[str, Any]:
    with get_conn() as conn:
        accounts = conn.execute(
            "SELECT COUNT(*) FROM accounts WHERE namespace = 'default'"
        ).fetchone()[0]
        tickets = conn.execute(
            "SELECT COUNT(*) FROM tickets WHERE namespace = 'default'"
        ).fetchone()[0]
    return {
        "status": "ok",
        "service": "domain-api",
        "default_accounts": accounts,
        "default_tickets": tickets,
    }


@app.post("/v1/admin/seed")
def admin_seed(
    x_test_namespace: str = Header(default="default", alias="X-Test-Namespace"),
) -> dict[str, Any]:
    counts = seed_namespace(x_test_namespace, reset=False)
    return {"status": "seeded", "namespace": x_test_namespace, "counts": counts}


@app.post("/v1/admin/reset-namespace")
def admin_reset_namespace(
    body: ResetNamespaceRequest | None = None,
    x_test_namespace: str = Header(default="default", alias="X-Test-Namespace"),
) -> dict[str, Any]:
    if x_test_namespace == "default" and not (body and body.allow_default):
        raise HTTPException(
            status_code=400,
            detail="Refusing to reset default namespace without allow_default=true",
        )
    counts = seed_namespace(x_test_namespace, reset=True)
    return {"status": "reset", "namespace": x_test_namespace, "counts": counts}


@app.post("/v1/admin/fault")
def admin_set_fault(
    req: FaultConfigRequest,
    x_test_namespace: str = Header(default="default", alias="X-Test-Namespace"),
) -> dict[str, Any]:
    with get_conn() as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            if req.fault_type == "clear":
                conn.execute("DELETE FROM faults WHERE namespace = ?", (x_test_namespace,))
            else:
                endpoint = req.endpoint or (
                    "create_ticket" if req.fault_type == "lost_write_response_once" else "*"
                )
                conn.execute(
                    """
                    INSERT OR REPLACE INTO faults (namespace, fault_type, endpoint, remaining, delay_sec)
                    VALUES (?, ?, ?, 1, ?)
                    """,
                    (x_test_namespace, req.fault_type, endpoint, req.delay_sec),
                )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
    return {"status": "ok", "namespace": x_test_namespace, "fault_type": req.fault_type}


@app.get("/v1/accounts/{tenant_id}")
async def get_account(
    tenant_id: str,
    x_caller_tenant_id: str = Header(..., alias="X-Caller-Tenant-Id"),
    x_test_namespace: str = Header(default="default", alias="X-Test-Namespace"),
) -> dict[str, Any]:
    _ensure_namespace_seeded(x_test_namespace)
    await _maybe_trigger_pre_fault(x_test_namespace, "get_account")
    if tenant_id != x_caller_tenant_id:
        raise HTTPException(status_code=403, detail="Access to another tenant account is forbidden")
    with get_conn() as conn:
        row = conn.execute(
            "SELECT tenant_id, name, plan, region, storage_used_gib, storage_limit_gib FROM accounts WHERE namespace = ? AND tenant_id = ?",
            (x_test_namespace, tenant_id),
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Account not found")
    return dict(row)


@app.get("/v1/services/{service_id}/status")
async def get_service_status(
    service_id: str,
    region: str = Query(...),
    x_test_namespace: str = Header(default="default", alias="X-Test-Namespace"),
) -> dict[str, Any]:
    _ensure_namespace_seeded(x_test_namespace)
    await _maybe_trigger_pre_fault(x_test_namespace, "get_service_status")
    if service_id not in VALID_SERVICES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid service_id '{service_id}'. Allowed: {sorted(VALID_SERVICES)}",
        )
    if region not in VALID_REGIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid region '{region}'. Allowed: {sorted(VALID_REGIONS)}",
        )
    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT service_id, region, status, incident_id, description
            FROM service_statuses
            WHERE namespace = ? AND service_id = ? AND region = ?
            """,
            (x_test_namespace, service_id, region),
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Service status not found")
    return dict(row)


@app.get("/v1/tickets/{ticket_id}")
async def get_ticket(
    ticket_id: str,
    x_caller_user_id: str = Header(..., alias="X-Caller-User-Id"),
    x_caller_tenant_id: str = Header(..., alias="X-Caller-Tenant-Id"),
    x_caller_role: str = Header(..., alias="X-Caller-Role"),
    x_test_namespace: str = Header(default="default", alias="X-Test-Namespace"),
) -> dict[str, Any]:
    _ensure_namespace_seeded(x_test_namespace)
    await _maybe_trigger_pre_fault(x_test_namespace, "get_ticket")
    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT ticket_id, user_id, tenant_id, service_id, subject, description, priority, status, created_at
            FROM tickets
            WHERE namespace = ? AND ticket_id = ?
            """,
            (x_test_namespace, ticket_id),
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Ticket not found")
    ticket = dict(row)
    if ticket["tenant_id"] != x_caller_tenant_id:
        raise HTTPException(status_code=403, detail="Access denied: ticket belongs to another tenant")
    if ticket["user_id"] != x_caller_user_id:
        raise HTTPException(status_code=403, detail="Access denied: ticket belongs to another user")
    return ticket


@app.get("/v1/tickets")
def list_tickets(
    x_caller_user_id: str | None = Header(default=None, alias="X-Caller-User-Id"),
    x_caller_tenant_id: str | None = Header(default=None, alias="X-Caller-Tenant-Id"),
    x_caller_role: str | None = Header(default=None, alias="X-Caller-Role"),
    x_admin_inspect: str | None = Header(default=None, alias="X-Admin-Inspect"),
    x_test_namespace: str = Header(default="default", alias="X-Test-Namespace"),
) -> dict[str, Any]:
    _ensure_namespace_seeded(x_test_namespace)
    with get_conn() as conn:
        if x_admin_inspect == "true":
            rows = conn.execute(
                """
                SELECT ticket_id, user_id, tenant_id, service_id, subject, description, priority, status, created_at
                FROM tickets WHERE namespace = ? ORDER BY created_at, ticket_id
                """,
                (x_test_namespace,),
            ).fetchall()
        elif x_caller_role == "operator" and x_caller_tenant_id:
            rows = conn.execute(
                """
                SELECT ticket_id, user_id, tenant_id, service_id, subject, description, priority, status, created_at
                FROM tickets WHERE namespace = ? AND tenant_id = ? ORDER BY created_at, ticket_id
                """,
                (x_test_namespace, x_caller_tenant_id),
            ).fetchall()
        elif x_caller_user_id and x_caller_tenant_id:
            rows = conn.execute(
                """
                SELECT ticket_id, user_id, tenant_id, service_id, subject, description, priority, status, created_at
                FROM tickets WHERE namespace = ? AND tenant_id = ? AND user_id = ? ORDER BY created_at, ticket_id
                """,
                (x_test_namespace, x_caller_tenant_id, x_caller_user_id),
            ).fetchall()
        else:
            raise HTTPException(status_code=401, detail="Caller identity headers required")
    return {"namespace": x_test_namespace, "tickets": [dict(r) for r in rows]}


@app.post("/v1/tickets", status_code=201)
async def create_ticket(
    req: CreateTicketRequest,
    response: Response,
    idempotency_key: str = Header(..., alias="Idempotency-Key"),
    x_caller_user_id: str = Header(..., alias="X-Caller-User-Id"),
    x_caller_tenant_id: str = Header(..., alias="X-Caller-Tenant-Id"),
    x_test_namespace: str = Header(default="default", alias="X-Test-Namespace"),
) -> Any:
    _ensure_namespace_seeded(x_test_namespace)
    await _maybe_trigger_pre_fault(x_test_namespace, "create_ticket")

    if not idempotency_key.strip():
        raise HTTPException(status_code=400, detail="Idempotency-Key header must not be empty")

    payload_hash = _canonical_hash(
        {
            "user_id": x_caller_user_id,
            "tenant_id": x_caller_tenant_id,
            "service_id": req.service_id,
            "subject": req.subject,
            "description": req.description,
            "priority": req.priority,
        }
    )

    now = _now_iso()
    replayed = False
    with get_conn() as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            existing = conn.execute(
                """
                SELECT payload_hash, ticket_id FROM idempotency_keys
                WHERE namespace = ? AND user_id = ? AND tenant_id = ? AND idempotency_key = ?
                """,
                (x_test_namespace, x_caller_user_id, x_caller_tenant_id, idempotency_key),
            ).fetchone()
            if existing is not None:
                if existing["payload_hash"] != payload_hash:
                    conn.execute("ROLLBACK")
                    raise HTTPException(
                        status_code=409,
                        detail="Idempotency-Key already used with different ticket payload",
                    )
                ticket_row = conn.execute(
                    """
                    SELECT ticket_id, user_id, tenant_id, service_id, subject, description, priority, status, created_at
                    FROM tickets WHERE namespace = ? AND ticket_id = ?
                    """,
                    (x_test_namespace, existing["ticket_id"]),
                ).fetchone()
                conn.execute("COMMIT")
                ticket = dict(ticket_row)
                replayed = True
            else:
                seq_row = conn.execute(
                    "SELECT next_num FROM ticket_sequences WHERE namespace = ?",
                    (x_test_namespace,),
                ).fetchone()
                next_num = seq_row["next_num"] if seq_row else 1000
                ticket_id = f"T{next_num}"
                conn.execute(
                    "INSERT OR REPLACE INTO ticket_sequences (namespace, next_num) VALUES (?, ?)",
                    (x_test_namespace, next_num + 1),
                )
                conn.execute(
                    """
                    INSERT INTO tickets
                    (namespace, ticket_id, user_id, tenant_id, service_id, subject, description, priority, status, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'open', ?)
                    """,
                    (
                        x_test_namespace,
                        ticket_id,
                        x_caller_user_id,
                        x_caller_tenant_id,
                        req.service_id,
                        req.subject,
                        req.description,
                        req.priority,
                        now,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO idempotency_keys
                    (namespace, user_id, tenant_id, idempotency_key, payload_hash, ticket_id, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        x_test_namespace,
                        x_caller_user_id,
                        x_caller_tenant_id,
                        idempotency_key,
                        payload_hash,
                        ticket_id,
                        now,
                    ),
                )
                conn.execute("COMMIT")
                ticket = {
                    "ticket_id": ticket_id,
                    "user_id": x_caller_user_id,
                    "tenant_id": x_caller_tenant_id,
                    "service_id": req.service_id,
                    "subject": req.subject,
                    "description": req.description,
                    "priority": req.priority,
                    "status": "open",
                    "created_at": now,
                }
        except HTTPException:
            raise
        except Exception:
            conn.execute("ROLLBACK")
            raise

    # Имитируем потерю ответа ПОСЛЕ фиксации записи в БД, если включён сбой
    if not replayed and _consume_fault(x_test_namespace, "lost_write_response_once", "create_ticket") is not None:
        async def broken_stream():
            raise RuntimeError("Simulated connection reset after durable ticket commit")
            yield b""  # pragma: no cover

        return StreamingResponse(broken_stream(), media_type="application/json", status_code=201)

    if replayed:
        response.status_code = 200
    ticket["idempotent_replay"] = replayed
    return ticket
