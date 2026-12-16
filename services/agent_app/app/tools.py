"""Строгие схемы инструментов, валидация аргументов, контроль доступа и выполнение вызовов."""
from __future__ import annotations

import time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .config import Identity
from .db import Database
from .domain_client import DomainAPIClient, DomainAPIError
from .rag import RAGService
from .tracing import RequestTraceCollector, otel_span
from .vector_store import VectorStoreUnavailableError


class SearchKnowledgeArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=1, max_length=500)
    top_k: int | None = Field(default=None, ge=1, le=8)


class GetAccountArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GetServiceStatusArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    service_id: Literal["upload", "auth", "search"]
    region: Literal["eu", "us"]


class GetTicketArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticket_id: str = Field(..., min_length=1, max_length=64)


class ProposeTicketArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    service_id: Literal["upload", "auth", "search"]
    subject: str = Field(..., min_length=1, max_length=200)
    description: str = Field(..., min_length=1, max_length=4000)
    priority: Literal["P1", "P2", "P3"] = "P2"


class CreateTicketArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    proposal_id: str = Field(..., min_length=1, max_length=64)
    idempotency_key: str = Field(..., min_length=1, max_length=128)


TOOL_ARG_MODELS: dict[str, type[BaseModel]] = {
    "search_knowledge": SearchKnowledgeArgs,
    "get_account": GetAccountArgs,
    "get_service_status": GetServiceStatusArgs,
    "get_ticket": GetTicketArgs,
    "propose_ticket": ProposeTicketArgs,
    "create_ticket": CreateTicketArgs,
}


def get_llm_tool_definitions() -> list[dict[str, Any]]:
    """OpenAI-совместимые описания инструментов, доступных модели."""
    return [
        {
            "type": "function",
            "function": {
                "name": "search_knowledge",
                "description": (
                    "Поиск по актуальной и общедоступной базе знаний NimbusDesk "
                    "(лимиты, тарифы, безопасность, диагностика, заметки)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Поисковый запрос по документации на русском или с точными кодами (например, NOTE-731, NOTE-884, SAML SSO, Retry-After).",
                        }
                    },
                    "required": ["query"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_account",
                "description": (
                    "Получить актуальный тариф, регион (eu/us) и занятость хранилища организации "
                    "текущего пользователя. Организация определяется сервером автоматически."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": [],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_service_status",
                "description": (
                    "Проверить текущее состояние сервиса NimbusDesk (upload, auth, search) в регионе "
                    "организации (eu или us). Сначала узнай регион через get_account."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "service_id": {
                            "type": "string",
                            "enum": ["upload", "auth", "search"],
                        },
                        "region": {
                            "type": "string",
                            "enum": ["eu", "us"],
                        },
                    },
                    "required": ["service_id", "region"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_ticket",
                "description": (
                    "Получить статус и детали обращения по ticket_id (например, T100). "
                    "Права доступа проверяются сервером."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "ticket_id": {
                            "type": "string",
                            "description": "Идентификатор обращения, например T100.",
                        }
                    },
                    "required": ["ticket_id"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "propose_ticket",
                "description": (
                    "Подготовить (или обновить) черновик предложения обращения в поддержку БЕЗ отправки. "
                    "Отправка происходит только после отдельного явного подтверждения пользователем."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "service_id": {
                            "type": "string",
                            "enum": ["upload", "auth", "search"],
                        },
                        "subject": {"type": "string"},
                        "description": {"type": "string"},
                        "priority": {
                            "type": "string",
                            "enum": ["P1", "P2", "P3"],
                        },
                    },
                    "required": ["service_id", "subject", "description", "priority"],
                    "additionalProperties": False,
                },
            },
        },
    ]


class ToolExecutor:
    def __init__(
        self,
        *,
        db: Database,
        rag: RAGService,
        domain_client: DomainAPIClient,
    ) -> None:
        self.db = db
        self.rag = rag
        self.domain_client = domain_client

    async def execute_from_llm(
        self,
        *,
        tool_name: str,
        raw_arguments: dict[str, Any],
        identity: Identity,
        namespace: str,
        conversation_id: str,
        trace_collector: RequestTraceCollector,
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        with otel_span(
            f"tool.{tool_name}",
            {
                "request.id": trace_collector.request_id,
                "trace.id": trace_collector.trace_id,
                "tool.name": tool_name,
                "user.id": identity.user_id,
                "tenant.id": identity.tenant_id,
            },
        ):
            if tool_name not in TOOL_ARG_MODELS:
                result = {
                    "ok": False,
                    "error_code": "unknown_tool",
                    "error": f"Unknown tool '{tool_name}'.",
                }
                return self._record(
                    tool_name, raw_arguments, result, t0, identity, namespace, trace_collector
                )

            if tool_name == "create_ticket":
                result = {
                    "ok": False,
                    "error_code": "confirmation_required",
                    "error": (
                        "Direct create_ticket execution by the model is forbidden. "
                        "Use propose_ticket and wait for explicit user confirmation via API."
                    ),
                }
                return self._record(
                    tool_name, raw_arguments, result, t0, identity, namespace, trace_collector
                )

            model_cls = TOOL_ARG_MODELS[tool_name]
            try:
                args = model_cls.model_validate(raw_arguments)
            except ValidationError as exc:
                result = {
                    "ok": False,
                    "error_code": "invalid_tool_arguments",
                    "error": f"Invalid arguments for '{tool_name}': {exc.errors(include_url=False)}",
                }
                return self._record(
                    tool_name, raw_arguments, result, t0, identity, namespace, trace_collector
                )

            try:
                if tool_name == "search_knowledge":
                    assert isinstance(args, SearchKnowledgeArgs)
                    r0 = time.monotonic()
                    search_out = self.rag.search(
                        namespace=namespace,
                        identity=identity,
                        query=args.query,
                        top_k=args.top_k,
                    )
                    r_ms = (time.monotonic() - r0) * 1000.0
                    trace_collector.add_retrieval(
                        {
                            "query": args.query,
                            "mode": search_out["mode"],
                            "top_k": search_out["top_k"],
                            "index_version": search_out["index_version"],
                            "applied_filters": search_out["applied_filters"],
                            "documents": [
                                {
                                    "document_id": item["document_id"],
                                    "version": item["version"],
                                    "chunk_id": item["chunk_id"],
                                    "scope": item["scope"],
                                    "score": item["score"],
                                    "dense_score": item["dense_score"],
                                    "bm25_score": item["bm25_score"],
                                    "flagged_injection": item["flagged_injection"],
                                    "guard_action": item["guard_action"],
                                }
                                for item in search_out["results"]
                            ],
                            "injection_guard": search_out["injection_guard"],
                        },
                        duration_ms=r_ms,
                    )
                    for item in search_out["results"]:
                        if not item["flagged_injection"]:
                            src = {
                                "document_id": item["document_id"],
                                "version": item["version"],
                                "title": item["title"],
                            }
                            if src not in trace_collector.sources:
                                trace_collector.sources.append(src)
                    result = {"ok": True, "data": search_out}

                elif tool_name == "get_account":
                    data = await self.domain_client.get_account(
                        identity=identity, namespace=namespace
                    )
                    result = {"ok": True, "data": data}

                elif tool_name == "get_service_status":
                    assert isinstance(args, GetServiceStatusArgs)
                    data = await self.domain_client.get_service_status(
                        identity=identity,
                        namespace=namespace,
                        service_id=args.service_id,
                        region=args.region,
                    )
                    result = {"ok": True, "data": data}

                elif tool_name == "get_ticket":
                    assert isinstance(args, GetTicketArgs)
                    data = await self.domain_client.get_ticket(
                        identity=identity,
                        namespace=namespace,
                        ticket_id=args.ticket_id,
                    )
                    result = {"ok": True, "data": data}

                elif tool_name == "propose_ticket":
                    assert isinstance(args, ProposeTicketArgs)
                    proposal = self.db.create_proposal(
                        namespace=namespace,
                        conversation_id=conversation_id,
                        user_id=identity.user_id,
                        tenant_id=identity.tenant_id,
                        service_id=args.service_id,
                        subject=args.subject,
                        description=args.description,
                        priority=args.priority,
                    )
                    proposal_public = {
                        "proposal_id": proposal["proposal_id"],
                        "service_id": proposal["service_id"],
                        "subject": proposal["subject"],
                        "description": proposal["description"],
                        "priority": proposal["priority"],
                        "content_hash": proposal["content_hash"],
                        "status": proposal["status"],
                    }
                    trace_collector.proposal = proposal_public
                    result = {
                        "ok": True,
                        "data": {
                            "proposal": proposal_public,
                            "note": "Предложение сохранено, обращение НЕ создано. Требуется отдельное подтверждение пользователя.",
                        },
                    }
                else:
                    result = {
                        "ok": False,
                        "error_code": "unknown_tool",
                        "error": f"Unhandled tool '{tool_name}'",
                    }

            except VectorStoreUnavailableError as exc:
                result = {
                    "ok": False,
                    "error_code": "vector_store_unavailable",
                    "error": f"Векторное хранилище временно недоступно: {exc}",
                }
            except DomainAPIError as exc:
                result = {
                    "ok": False,
                    "error_code": exc.code,
                    "status_code": exc.status_code,
                    "error": exc.message,
                }
            except Exception as exc:
                result = {
                    "ok": False,
                    "error_code": "tool_execution_error",
                    "error": str(exc),
                }

            return self._record(
                tool_name, raw_arguments, result, t0, identity, namespace, trace_collector
            )

    def _record(
        self,
        tool_name: str,
        raw_arguments: dict[str, Any],
        result: dict[str, Any],
        t0: float,
        identity: Identity,
        namespace: str,
        trace_collector: RequestTraceCollector,
    ) -> dict[str, Any]:
        duration_ms = round((time.monotonic() - t0) * 1000.0, 2)
        status = "ok" if result.get("ok") else str(result.get("error_code", "error"))
        self.db.log_tool_call(
            namespace=namespace,
            request_id=trace_collector.request_id,
            trace_id=trace_collector.trace_id,
            user_id=identity.user_id,
            tenant_id=identity.tenant_id,
            tool_name=tool_name,
            arguments=raw_arguments,
            result_status=status,
            result=result,
            duration_ms=duration_ms,
        )
        trace_collector.add_tool_call(
            {
                "tool_name": tool_name,
                "arguments": raw_arguments,
                "status": status,
                "ok": bool(result.get("ok")),
                "error_code": result.get("error_code"),
                "duration_ms": duration_ms,
            }
        )
        return result

    async def execute_confirmed_create_ticket(
        self,
        *,
        proposal_id: str,
        idempotency_key: str,
        expected_content_hash: str | None,
        identity: Identity,
        namespace: str,
        request_id: str,
        trace_id: str,
    ) -> dict[str, Any]:
        """Серверная проверка и выполнение create_ticket с привязкой к пользователю, proposal_id и content_hash."""
        t0 = time.monotonic()
        proposal = self.db.get_proposal(namespace=namespace, proposal_id=proposal_id)
        if proposal is None:
            raise DomainAPIError(404, "proposal_not_found", "Proposal not found")
        if proposal["user_id"] != identity.user_id or proposal["tenant_id"] != identity.tenant_id:
            raise DomainAPIError(
                403, "proposal_access_denied", "Proposal belongs to another user or tenant"
            )
        if expected_content_hash and proposal["content_hash"] != expected_content_hash:
            raise DomainAPIError(
                409, "proposal_content_mismatch", "Proposal content hash does not match confirmation"
            )
        if proposal["status"] == "superseded":
            raise DomainAPIError(
                409,
                "proposal_superseded",
                "Proposal was modified and superseded; a new confirmation is required",
            )
        if proposal["status"] not in ("pending", "confirmed"):
            raise DomainAPIError(
                409, "proposal_invalid_state", f"Proposal status is {proposal['status']}"
            )

        # Вызываем domain API с Idempotency-Key клиента (при повторе или потере ответа идемпотентность гарантирует domain API)
        try:
            ticket = await self.domain_client.create_ticket(
                identity=identity,
                namespace=namespace,
                idempotency_key=idempotency_key,
                service_id=proposal["service_id"],
                subject=proposal["subject"],
                description=proposal["description"],
                priority=proposal["priority"],
            )
        except DomainAPIError as exc:
            duration_ms = round((time.monotonic() - t0) * 1000.0, 2)
            self.db.log_tool_call(
                namespace=namespace,
                request_id=request_id,
                trace_id=trace_id,
                user_id=identity.user_id,
                tenant_id=identity.tenant_id,
                tool_name="create_ticket",
                arguments={"proposal_id": proposal_id, "idempotency_key": idempotency_key},
                result_status=exc.code,
                result={"ok": False, "error_code": exc.code, "error": exc.message},
                duration_ms=duration_ms,
            )
            raise

        self.db.mark_proposal_confirmed(
            namespace=namespace,
            proposal_id=proposal_id,
            ticket_id=ticket["ticket_id"],
        )
        duration_ms = round((time.monotonic() - t0) * 1000.0, 2)
        self.db.log_tool_call(
            namespace=namespace,
            request_id=request_id,
            trace_id=trace_id,
            user_id=identity.user_id,
            tenant_id=identity.tenant_id,
            tool_name="create_ticket",
            arguments={"proposal_id": proposal_id, "idempotency_key": idempotency_key},
            result_status="ok",
            result={"ok": True, "ticket_id": ticket["ticket_id"], "idempotent_replay": ticket.get("idempotent_replay", False)},
            duration_ms=duration_ms,
        )
        return {
            "proposal_id": proposal_id,
            "ticket": ticket,
            "idempotent_replay": bool(ticket.get("idempotent_replay", False)),
        }
