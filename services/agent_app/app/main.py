"""HTTP- и SSE-сервер FastAPI для LLM-агента поддержки NimbusDesk."""
from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from .agent import AgentOrchestrator, sse_event
from .config import DATA_DIR, AppSettings, Identity, load_settings
from .db import Database, canonical_hash
from .domain_client import DomainAPIClient, DomainAPIError
from .embeddings import EmbeddingProvider
from .llm_client import LLMClient
from .memory import MemoryService
from .rag import RAGService
from .tools import ToolExecutor
from .tracing import setup_tracing
from .vector_store import KNOWLEDGE_COLLECTION, MEMORY_COLLECTION, VectorStore


class CreateConversationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(default="", max_length=200)
    conversation_id: str | None = Field(default=None, max_length=128)


class SendMessageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=1, max_length=10000)


class MemoryUpsertRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    memory_key: str = Field(..., min_length=1, max_length=128)
    value: str = Field(..., min_length=1, max_length=2000)


class MemoryUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value: str = Field(..., min_length=1, max_length=2000)


class ConfirmProposalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)
    content_hash: str | None = Field(default=None, max_length=128)


class UpsertDocumentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(..., min_length=1, max_length=128)
    version: int = Field(..., ge=1)
    title: str = Field(..., min_length=1, max_length=300)
    text: str = Field(..., min_length=1, max_length=20000)
    scope: Literal["public", "tenant", "operator"]
    tenant_id: str | None = None
    status: Literal["current", "obsolete"] = "current"
    source_kind: str = "manual"


class AdminFaultRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target: Literal["llm", "vector_store"]
    fault_type: str
    count: int = Field(default=1, ge=0, le=100)


class AppRuntime:
    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self.db = Database(settings.postgres_dsn)
        emb_cfg = settings.config["embedding"]
        self.embedder = EmbeddingProvider(
            model_name=str(emb_cfg["model"]),
            dimension=int(emb_cfg["dimension"]),
            query_prefix=str(emb_cfg.get("query_prefix", "query: ")),
            passage_prefix=str(emb_cfg.get("passage_prefix", "passage: ")),
            backend=settings.embedding_backend,
        )
        self.vector_store = VectorStore(
            url=settings.qdrant_url,
            dimension=int(emb_cfg["dimension"]),
        )
        dom_cfg = settings.config.get("domain_api", {})
        self.domain_client = DomainAPIClient(
            base_url=settings.domain_api_url,
            timeout_sec=float(dom_cfg.get("timeout_sec", 5.0)),
            max_read_retries=int(dom_cfg.get("max_read_retries", 2)),
        )
        self.rag = RAGService(
            db=self.db,
            vector_store=self.vector_store,
            embedder=self.embedder,
            settings=settings,
        )
        self.memory_service = MemoryService(
            db=self.db,
            vector_store=self.vector_store,
            embedder=self.embedder,
            settings=settings,
        )
        self.tool_executor = ToolExecutor(
            db=self.db,
            rag=self.rag,
            domain_client=self.domain_client,
        )
        self.llm_client = LLMClient(settings)
        self.orchestrator = AgentOrchestrator(
            settings=settings,
            db=self.db,
            memory_service=self.memory_service,
            tool_executor=self.tool_executor,
            llm_client=self.llm_client,
        )
        self.active_conversations: set[tuple[str, str]] = set()
        self.max_concurrent = int(settings.config["budgets"]["max_concurrent_requests"])
        self.in_flight_requests = 0
        self._lock = asyncio.Lock()


runtime: AppRuntime | None = None
app = FastAPI(title="NimbusDesk Support Agent", version="1.0.0")


def get_runtime() -> AppRuntime:
    assert runtime is not None, "Application runtime not initialized"
    return runtime


def get_identity(
    authorization: str | None = Header(default=None, alias="Authorization"),
    rt: AppRuntime = Depends(get_runtime),
) -> Identity:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing or invalid Bearer token")
    token = authorization[7:].strip()
    ident = rt.settings.token_map.get(token)
    if ident is None:
        raise HTTPException(status_code=401, detail="Invalid authentication token")
    return ident


@app.on_event("startup")
def on_startup() -> None:
    global runtime
    settings = load_settings()
    setup_tracing(settings.otel_endpoint)
    runtime = AppRuntime(settings)
    runtime.db.init_schema()
    try:
        runtime.vector_store.ensure_collections()
    except Exception:
        # Qdrant может ещё запускаться; фактическую готовность покажет /health
        pass


@app.get("/", response_class=HTMLResponse)
def web_client() -> str:
    return """<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8" />
  <title>NimbusDesk Support Agent</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 900px; margin: 24px auto; padding: 0 16px; }
    .row { display: flex; gap: 8px; margin-bottom: 12px; flex-wrap: wrap; }
    #log { border: 1px solid #ccc; padding: 12px; min-height: 260px; white-space: pre-wrap; background: #fafafa; overflow-y: auto; max-height: 480px; }
    input, select, button { padding: 8px; font-size: 14px; }
    input[type=text] { flex: 1; min-width: 240px; }
    .meta { color: #555; font-size: 12px; margin-top: 8px; }
  </style>
</head>
<body>
  <h2>NimbusDesk Support Agent</h2>
  <div class="row">
    <label>Пользователь:
      <select id="token">
        <option value="tok_alice_aurora_user">alice (aurora / user)</option>
        <option value="tok_anton_aurora_user">anton (aurora / user)</option>
        <option value="tok_olga_aurora_operator">olga (aurora / operator)</option>
        <option value="tok_boris_borealis_user">boris (borealis / user)</option>
      </select>
    </label>
    <button onclick="newConv()">Новый диалог</button>
    <span id="convInfo"></span>
  </div>
  <div id="log"></div>
  <div class="row" style="margin-top:12px">
    <input id="msg" type="text" placeholder="Введите вопрос для поддержки NimbusDesk..." />
    <button onclick="sendMsg()">Отправить</button>
    <button onclick="confirmLatest()" id="confirmBtn" disabled>Подтвердить обращение</button>
  </div>
  <div class="meta" id="meta"></div>
  <script>
    let convId = null;
    let latestProposal = null;
    function hdrs() {
      return {
        "Authorization": "Bearer " + document.getElementById("token").value,
        "Content-Type": "application/json"
      };
    }
    async function newConv() {
      const r = await fetch("/v1/conversations", { method: "POST", headers: hdrs(), body: JSON.stringify({}) });
      const d = await r.json();
      convId = d.conversation_id;
      latestProposal = null;
      document.getElementById("confirmBtn").disabled = true;
      document.getElementById("convInfo").textContent = "Диалог: " + convId;
      document.getElementById("log").textContent = "";
    }
    async function sendMsg() {
      if (!convId) await newConv();
      const input = document.getElementById("msg");
      const text = input.value.trim();
      if (!text) return;
      input.value = "";
      const log = document.getElementById("log");
      log.textContent += "\\nПользователь: " + text + "\\nАгент: ";
      const r = await fetch("/v1/conversations/" + convId + "/messages/stream", {
        method: "POST",
        headers: { ...hdrs(), "Idempotency-Key": "ui-" + Date.now() },
        body: JSON.stringify({ text })
      });
      const reader = r.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        const parts = buf.split("\\n\\n");
        buf = parts.pop();
        for (const p of parts) {
          let ev = "message", data = "";
          for (const line of p.split("\\n")) {
            if (line.startsWith("event:")) ev = line.slice(6).trim();
            if (line.startsWith("data:")) data = line.slice(5).trim();
          }
          if (!data) continue;
          const obj = JSON.parse(data);
          if (ev === "delta") log.textContent += obj.text;
          if (ev === "proposal") {
            latestProposal = obj.proposal;
            document.getElementById("confirmBtn").disabled = false;
          }
          if (ev === "done") {
            document.getElementById("meta").textContent =
              "request_id=" + obj.request_id + " | trace_id=" + obj.trace_id +
              " | ttft_ms=" + obj.metrics.ttft_ms + " | total_ms=" + obj.metrics.total_duration_ms;
          }
          if (ev === "error") log.textContent += "\\n[Ошибка: " + obj.message + "]";
        }
      }
      log.textContent += "\\n";
    }
    async function confirmLatest() {
      if (!latestProposal) return;
      const r = await fetch("/v1/proposals/" + latestProposal.proposal_id + "/confirm", {
        method: "POST",
        headers: { ...hdrs(), "Idempotency-Key": "confirm-" + latestProposal.proposal_id },
        body: JSON.stringify({ content_hash: latestProposal.content_hash })
      });
      const d = await r.json();
      document.getElementById("log").textContent += "\\n[Подтверждено: " + JSON.stringify(d) + "]\\n";
      document.getElementById("confirmBtn").disabled = true;
    }
  </script>
</body>
</html>"""


@app.get("/health")
async def health(rt: AppRuntime = Depends(get_runtime)) -> dict[str, Any]:
    pg_ok = rt.db.check_health()
    qdrant_ok = rt.vector_store.check_health()
    domain_ok = await rt.domain_client.check_health()
    llm_status = await rt.llm_client.check_health()
    core_ok = pg_ok and qdrant_ok and domain_ok
    return {
        "status": "ok" if core_ok else "degraded",
        "versions": rt.settings.version_bundle(),
        "dependencies": {
            "postgres": pg_ok,
            "qdrant": qdrant_ok,
            "domain_api": domain_ok,
        },
        "llm": llm_status,
        "knowledge_counts": rt.db.count_knowledge(namespace="default") if pg_ok else {},
    }


@app.post("/v1/conversations", status_code=201)
def create_conversation(
    req: CreateConversationRequest,
    identity: Identity = Depends(get_identity),
    x_test_namespace: str = Header(default="default", alias="X-Test-Namespace"),
    rt: AppRuntime = Depends(get_runtime),
) -> dict[str, Any]:
    if req.conversation_id:
        existing = rt.db.get_conversation(
            namespace=x_test_namespace, conversation_id=req.conversation_id
        )
        if existing is not None:
            if existing["user_id"] != identity.user_id or existing["tenant_id"] != identity.tenant_id:
                raise HTTPException(status_code=403, detail="Conversation belongs to another user")
            return existing
    return rt.db.create_conversation(
        namespace=x_test_namespace,
        user_id=identity.user_id,
        tenant_id=identity.tenant_id,
        title=req.title,
        conversation_id=req.conversation_id,
    )


@app.get("/v1/conversations/{conversation_id}")
def get_conversation(
    conversation_id: str,
    identity: Identity = Depends(get_identity),
    x_test_namespace: str = Header(default="default", alias="X-Test-Namespace"),
    rt: AppRuntime = Depends(get_runtime),
) -> dict[str, Any]:
    conv = rt.db.get_conversation(namespace=x_test_namespace, conversation_id=conversation_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    if conv["user_id"] != identity.user_id or conv["tenant_id"] != identity.tenant_id:
        raise HTTPException(status_code=403, detail="Access denied: conversation belongs to another user")
    msgs = rt.db.list_messages(namespace=x_test_namespace, conversation_id=conversation_id)
    latest_prop = rt.db.get_latest_proposal(
        namespace=x_test_namespace, conversation_id=conversation_id, user_id=identity.user_id
    )
    return {
        "conversation": conv,
        "messages": msgs,
        "latest_proposal": latest_prop,
    }


@app.post("/v1/conversations/{conversation_id}/messages/stream")
async def stream_message(
    conversation_id: str,
    body: SendMessageRequest,
    request: Request,
    identity: Identity = Depends(get_identity),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    x_test_namespace: str = Header(default="default", alias="X-Test-Namespace"),
    rt: AppRuntime = Depends(get_runtime),
):
    max_chars = int(rt.settings.config["budgets"]["max_user_message_chars"])
    if len(body.text) > max_chars:
        raise HTTPException(
            status_code=413,
            detail=f"Message exceeds max_user_message_chars ({max_chars})",
        )

    conv = rt.db.get_conversation(namespace=x_test_namespace, conversation_id=conversation_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    if conv["user_id"] != identity.user_id or conv["tenant_id"] != identity.tenant_id:
        raise HTTPException(status_code=403, detail="Conversation belongs to another user")

    req_hash = canonical_hash({"conversation_id": conversation_id, "text": body.text})
    existing_req = None
    if idempotency_key:
        existing_req = rt.db.get_request_by_idempotency(
            namespace=x_test_namespace,
            user_id=identity.user_id,
            conversation_id=conversation_id,
            idempotency_key=idempotency_key,
        )
        if existing_req is not None:
            if existing_req["request_hash"] != req_hash:
                raise HTTPException(
                    status_code=409,
                    detail="idempotency_key_conflict: same Idempotency-Key used with different message content",
                )
            if existing_req["status"] == "completed":
                async def replay_stream():
                    yield sse_event(
                        "status",
                        {
                            "request_id": existing_req["request_id"],
                            "trace_id": existing_req["trace_id"],
                            "status": "completed",
                            "idempotent_replay": True,
                            "config_version": existing_req["config_version"],
                        },
                    )
                    if existing_req["response_text"]:
                        yield sse_event(
                            "delta",
                            {
                                "request_id": existing_req["request_id"],
                                "text": existing_req["response_text"],
                            },
                        )
                    if existing_req["proposal_json"]:
                        yield sse_event(
                            "proposal",
                            {
                                "request_id": existing_req["request_id"],
                                "proposal": existing_req["proposal_json"],
                            },
                        )
                    yield sse_event(
                        "done",
                        {
                            "request_id": existing_req["request_id"],
                            "trace_id": existing_req["trace_id"],
                            "status": "completed",
                            "idempotent_replay": True,
                            "sources": existing_req["sources_json"] or [],
                            "proposal": existing_req["proposal_json"],
                            "metrics": existing_req["metrics_json"] or {},
                        },
                    )

                return StreamingResponse(replay_stream(), media_type="text/event-stream")
            if existing_req["status"] == "running":
                raise HTTPException(
                    status_code=409,
                    detail="request_in_progress: request with this Idempotency-Key is currently running",
                )

    conv_key = (x_test_namespace, conversation_id)
    async with rt._lock:
        if conv_key in rt.active_conversations:
            raise HTTPException(
                status_code=409,
                detail="conversation_busy: another request for this conversation is already running",
            )
        if rt.in_flight_requests >= rt.max_concurrent:
            raise HTTPException(
                status_code=429,
                detail=f"concurrency_limit_exceeded: max_concurrent_requests={rt.max_concurrent}",
                headers={"Retry-After": "1"},
            )
        rt.active_conversations.add(conv_key)
        rt.in_flight_requests += 1

    trace_id = uuid.uuid4().hex
    if existing_req is not None and existing_req["status"] in ("failed", "cancelled"):
        # Чистый повтор с нуля без склейки с прежним частичным выводом
        request_id = existing_req["request_id"]
        rt.db.reset_request_for_retry(
            request_id=request_id,
            config_version=rt.settings.config_version,
            trace_id=trace_id,
        )
    else:
        request_id = f"req_{uuid.uuid4().hex[:14]}"
        rt.db.create_request(
            request_id=request_id,
            namespace=x_test_namespace,
            conversation_id=conversation_id,
            user_id=identity.user_id,
            tenant_id=identity.tenant_id,
            idempotency_key=idempotency_key,
            request_hash=req_hash,
            config_version=rt.settings.config_version,
            trace_id=trace_id,
        )

    async def event_generator():
        try:
            async for chunk in rt.orchestrator.run_stream(
                request_id=request_id,
                trace_id=trace_id,
                namespace=x_test_namespace,
                conversation_id=conversation_id,
                identity=identity,
                user_text=body.text,
                http_is_disconnected=request.is_disconnected,
            ):
                yield chunk
        finally:
            async with rt._lock:
                rt.active_conversations.discard(conv_key)
                rt.in_flight_requests = max(0, rt.in_flight_requests - 1)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Request-Id": request_id,
            "X-Trace-Id": trace_id,
            "X-Config-Version": rt.settings.config_version,
        },
    )


@app.get("/v1/requests/{request_id}")
def get_request_status(
    request_id: str,
    identity: Identity = Depends(get_identity),
    x_test_namespace: str = Header(default="default", alias="X-Test-Namespace"),
    rt: AppRuntime = Depends(get_runtime),
) -> dict[str, Any]:
    req = rt.db.get_request(namespace=x_test_namespace, request_id=request_id)
    if req is None:
        raise HTTPException(status_code=404, detail="Request not found")
    if req["user_id"] != identity.user_id or req["tenant_id"] != identity.tenant_id:
        raise HTTPException(status_code=403, detail="Access denied")
    return req


@app.post("/v1/requests/{request_id}/cancel")
def cancel_request(
    request_id: str,
    identity: Identity = Depends(get_identity),
    x_test_namespace: str = Header(default="default", alias="X-Test-Namespace"),
    rt: AppRuntime = Depends(get_runtime),
) -> dict[str, Any]:
    req = rt.db.get_request(namespace=x_test_namespace, request_id=request_id)
    if req is None:
        raise HTTPException(status_code=404, detail="Request not found")
    if req["user_id"] != identity.user_id:
        raise HTTPException(status_code=403, detail="Access denied")
    signalled = rt.orchestrator.request_cancel(request_id)
    return {"request_id": request_id, "cancel_signalled": signalled, "status": req["status"]}


@app.post("/v1/proposals/{proposal_id}/confirm")
async def confirm_proposal(
    proposal_id: str,
    body: ConfirmProposalRequest | None = None,
    identity: Identity = Depends(get_identity),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    x_test_namespace: str = Header(default="default", alias="X-Test-Namespace"),
    rt: AppRuntime = Depends(get_runtime),
) -> dict[str, Any]:
    idem_key = idempotency_key or (body.idempotency_key if body else None)
    if not idem_key:
        raise HTTPException(
            status_code=400, detail="Idempotency-Key header or body.idempotency_key is required"
        )
    req_id = f"confirm_{uuid.uuid4().hex[:12]}"
    trace_id = uuid.uuid4().hex
    import time as _time
    t0 = _time.monotonic()
    try:
        res = await rt.tool_executor.execute_confirmed_create_ticket(
            proposal_id=proposal_id,
            idempotency_key=idem_key,
            expected_content_hash=body.content_hash if body else None,
            identity=identity,
            namespace=x_test_namespace,
            request_id=req_id,
            trace_id=trace_id,
        )
        dur_ms = round((_time.monotonic() - t0) * 1000.0, 2)
        rt.db.save_trace(
            trace_id=trace_id,
            namespace=x_test_namespace,
            request_id=req_id,
            config_version=rt.settings.config_version,
            user_id=identity.user_id,
            tenant_id=identity.tenant_id,
            payload={
                "trace_id": trace_id,
                "request_id": req_id,
                "operation": "confirm_proposal",
                "namespace": x_test_namespace,
                "identity": {
                    "user_id": identity.user_id,
                    "tenant_id": identity.tenant_id,
                    "role": identity.role,
                },
                "versions": rt.settings.version_bundle(),
                "proposal_id": proposal_id,
                "idempotency_key": idem_key,
                "status": "completed",
                "idempotent_replay": res["idempotent_replay"],
                "ticket": res["ticket"],
                "metrics": {"ttft_ms": None, "total_duration_ms": dur_ms},
            },
        )
        res["request_id"] = req_id
        res["trace_id"] = trace_id
        return res
    except DomainAPIError as exc:
        dur_ms = round((_time.monotonic() - t0) * 1000.0, 2)
        rt.db.save_trace(
            trace_id=trace_id,
            namespace=x_test_namespace,
            request_id=req_id,
            config_version=rt.settings.config_version,
            user_id=identity.user_id,
            tenant_id=identity.tenant_id,
            payload={
                "trace_id": trace_id,
                "request_id": req_id,
                "operation": "confirm_proposal",
                "namespace": x_test_namespace,
                "identity": {
                    "user_id": identity.user_id,
                    "tenant_id": identity.tenant_id,
                    "role": identity.role,
                },
                "versions": rt.settings.version_bundle(),
                "proposal_id": proposal_id,
                "idempotency_key": idem_key,
                "status": "failed",
                "error_code": exc.code,
                "error_message": exc.message,
                "metrics": {"ttft_ms": None, "total_duration_ms": dur_ms},
            },
        )
        raise HTTPException(
            status_code=exc.status_code,
            detail={
                "error_code": exc.code,
                "message": exc.message,
                "request_id": req_id,
                "trace_id": trace_id,
            },
        ) from exc


@app.get("/v1/memory")
def list_memory(
    identity: Identity = Depends(get_identity),
    x_test_namespace: str = Header(default="default", alias="X-Test-Namespace"),
    rt: AppRuntime = Depends(get_runtime),
) -> dict[str, Any]:
    items = rt.memory_service.list_memories(namespace=x_test_namespace, identity=identity)
    return {"user_id": identity.user_id, "memories": items}


@app.post("/v1/memory", status_code=201)
def create_or_save_memory(
    req: MemoryUpsertRequest,
    identity: Identity = Depends(get_identity),
    x_test_namespace: str = Header(default="default", alias="X-Test-Namespace"),
    rt: AppRuntime = Depends(get_runtime),
) -> dict[str, Any]:
    return rt.memory_service.remember(
        namespace=x_test_namespace,
        identity=identity,
        memory_key=req.memory_key,
        value=req.value,
    )


@app.put("/v1/memory/{memory_key}")
def update_memory(
    memory_key: str,
    req: MemoryUpdateRequest,
    identity: Identity = Depends(get_identity),
    x_test_namespace: str = Header(default="default", alias="X-Test-Namespace"),
    rt: AppRuntime = Depends(get_runtime),
) -> dict[str, Any]:
    return rt.memory_service.update(
        namespace=x_test_namespace,
        identity=identity,
        memory_key=memory_key,
        value=req.value,
    )


@app.delete("/v1/memory/{memory_key}")
def delete_memory(
    memory_key: str,
    identity: Identity = Depends(get_identity),
    x_test_namespace: str = Header(default="default", alias="X-Test-Namespace"),
    rt: AppRuntime = Depends(get_runtime),
) -> dict[str, Any]:
    deleted = rt.memory_service.delete(
        namespace=x_test_namespace,
        identity=identity,
        memory_key=memory_key,
    )
    if deleted is None:
        raise HTTPException(status_code=404, detail="Memory key not found")
    return deleted


@app.post("/v1/memory/reindex")
def reindex_memory(
    identity: Identity = Depends(get_identity),
    x_test_namespace: str = Header(default="default", alias="X-Test-Namespace"),
    rt: AppRuntime = Depends(get_runtime),
) -> dict[str, Any]:
    return rt.memory_service.reindex_from_source_of_truth(namespace=x_test_namespace)


@app.post("/v1/admin/seed-knowledge")
def seed_knowledge(
    x_test_namespace: str = Header(default="default", alias="X-Test-Namespace"),
    rt: AppRuntime = Depends(get_runtime),
) -> dict[str, Any]:
    path = Path(DATA_DIR) / "knowledge.jsonl"
    if not path.exists():
        raise HTTPException(status_code=500, detail=f"Knowledge file not found: {path}")
    return rt.rag.index_knowledge_jsonl(namespace=x_test_namespace, path=path)


@app.post("/v1/admin/knowledge/document")
def upsert_knowledge_doc(
    req: UpsertDocumentRequest,
    x_test_namespace: str = Header(default="default", alias="X-Test-Namespace"),
    rt: AppRuntime = Depends(get_runtime),
) -> dict[str, Any]:
    return rt.rag.index_document(namespace=x_test_namespace, doc=req.model_dump())


@app.post("/v1/admin/reset-namespace")
def reset_namespace(
    x_test_namespace: str = Header(..., alias="X-Test-Namespace"),
    rt: AppRuntime = Depends(get_runtime),
) -> dict[str, Any]:
    if x_test_namespace == "default":
        raise HTTPException(status_code=400, detail="Refusing to reset default namespace")
    rt.db.reset_namespace(x_test_namespace)
    rt.vector_store.delete_namespace_points(
        namespace=x_test_namespace, collection=MEMORY_COLLECTION
    )
    rt.vector_store.delete_namespace_points(
        namespace=x_test_namespace, collection=KNOWLEDGE_COLLECTION
    )
    rt.vector_store.set_fault(x_test_namespace, "clear")
    rt.llm_client.set_fault(x_test_namespace, "clear")
    return {"status": "reset", "namespace": x_test_namespace}


@app.post("/v1/admin/fault")
def set_fault(
    req: AdminFaultRequest,
    x_test_namespace: str = Header(default="default", alias="X-Test-Namespace"),
    rt: AppRuntime = Depends(get_runtime),
) -> dict[str, Any]:
    if req.target == "llm":
        rt.llm_client.set_fault(x_test_namespace, req.fault_type, req.count)
    else:
        val: Any = True if req.fault_type == "stale_vector_memory" else req.count
        rt.vector_store.set_fault(x_test_namespace, req.fault_type, val)
    return {
        "status": "ok",
        "namespace": x_test_namespace,
        "target": req.target,
        "fault_type": req.fault_type,
    }


@app.get("/v1/traces/{trace_id}")
def get_trace(
    trace_id: str,
    rt: AppRuntime = Depends(get_runtime),
) -> dict[str, Any]:
    row = rt.db.get_trace(trace_id=trace_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Trace not found")
    return row["payload_json"]


@app.get("/v1/traces")
def list_traces(
    limit: int = 20,
    x_test_namespace: str = Header(default="default", alias="X-Test-Namespace"),
    rt: AppRuntime = Depends(get_runtime),
) -> dict[str, Any]:
    return {"namespace": x_test_namespace, "traces": rt.db.list_traces(namespace=x_test_namespace, limit=limit)}
