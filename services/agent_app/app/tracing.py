"""Трассировка OpenTelemetry + Arize Phoenix и структурированные снимки трасс без секретов."""
from __future__ import annotations

import logging
import re
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

logger = logging.getLogger(__name__)

_TRACER_INITIALIZED = False
_SECRET_RE = re.compile(r"(Bearer\s+[A-Za-z0-9._\-]+|sk-[A-Za-z0-9]{10,}|tok_[a-zA-Z0-9_]+)")


def redact_secrets(value: Any) -> Any:
    if isinstance(value, str):
        return _SECRET_RE.sub("[REDACTED]", value)
    if isinstance(value, list):
        return [redact_secrets(v) for v in value]
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            kl = str(k).lower()
            is_secret_key = (
                any(s in kl for s in ("api_key", "authorization", "password", "secret", "auth_token", "access_token", "bearer"))
                or kl == "token"
            )
            if is_secret_key:
                out[k] = "[REDACTED]"
            else:
                out[k] = redact_secrets(v)
        return out
    return value


def setup_tracing(otel_endpoint: str, service_name: str = "nimbusdesk-agent") -> None:
    global _TRACER_INITIALIZED
    if _TRACER_INITIALIZED:
        return
    try:
        resource = Resource.create({"service.name": service_name})
        provider = TracerProvider(resource=resource)
        if otel_endpoint and otel_endpoint.lower() != "disabled":
            exporter = OTLPSpanExporter(endpoint=otel_endpoint, timeout=3)
            provider.add_span_processor(BatchSpanProcessor(exporter))
        trace.set_tracer_provider(provider)
        _TRACER_INITIALIZED = True
    except Exception as exc:
        logger.warning("Failed to initialize OTLP tracing to %s: %s", otel_endpoint, exc)


def get_tracer():
    return trace.get_tracer("nimbusdesk.agent")


class RequestTraceCollector:
    """Собирает все этапы пользовательского запроса под общими trace_id и request_id."""

    def __init__(
        self,
        *,
        request_id: str,
        namespace: str,
        conversation_id: str,
        user_id: str,
        tenant_id: str,
        role: str,
        version_bundle: dict[str, str],
        trace_id: str | None = None,
    ) -> None:
        self.trace_id = trace_id or uuid.uuid4().hex
        self.request_id = request_id
        self.namespace = namespace
        self.conversation_id = conversation_id
        self.user_id = user_id
        self.tenant_id = tenant_id
        self.role = role
        self.version_bundle = dict(version_bundle)
        self.started_monotonic = time.monotonic()
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.finished_at: str | None = None
        self.status: str = "running"
        self.error_code: str | None = None
        self.error_message: str | None = None

        self.user_message_preview: str = ""
        self.history_snapshot: dict[str, Any] = {}
        self.memory_snapshot: dict[str, Any] = {}
        self.retrieval_events: list[dict[str, Any]] = []
        self.context_budget: dict[str, Any] = {}
        self.llm_calls: list[dict[str, Any]] = []
        self.tool_calls: list[dict[str, Any]] = []
        self.proposal: dict[str, Any] | None = None
        self.sources: list[dict[str, Any]] = []
        self.response_preview: str = ""

        self.ttft_ms: float | None = None
        self.total_duration_ms: float | None = None
        self.retrieval_duration_ms: float = 0.0
        self.tools_duration_ms: float = 0.0
        self.llm_total_duration_ms: float = 0.0
        self.retries_count: int = 0

    def mark_first_text_delta(self) -> None:
        if self.ttft_ms is None:
            self.ttft_ms = round((time.monotonic() - self.started_monotonic) * 1000.0, 2)

    def add_retrieval(self, event: dict[str, Any], duration_ms: float) -> None:
        self.retrieval_duration_ms = round(self.retrieval_duration_ms + duration_ms, 2)
        entry = dict(event)
        entry["duration_ms"] = round(duration_ms, 2)
        self.retrieval_events.append(entry)

    def add_tool_call(self, entry: dict[str, Any]) -> None:
        self.tools_duration_ms = round(
            self.tools_duration_ms + float(entry.get("duration_ms", 0.0)), 2
        )
        self.tool_calls.append(entry)

    def add_llm_call(self, entry: dict[str, Any]) -> None:
        self.llm_total_duration_ms = round(
            self.llm_total_duration_ms + float(entry.get("duration_ms", 0.0)), 2
        )
        self.retries_count += int(entry.get("retries", 0))
        self.llm_calls.append(entry)

    def finalize(
        self,
        *,
        status: str,
        response_text: str = "",
        error_code: str | None = None,
        error_message: str | None = None,
    ) -> dict[str, Any]:
        self.status = status
        self.error_code = error_code
        self.error_message = error_message
        self.response_preview = response_text[:2000]
        self.finished_at = datetime.now(timezone.utc).isoformat()
        self.total_duration_ms = round((time.monotonic() - self.started_monotonic) * 1000.0, 2)
        return self.to_dict()

    def summary_metrics(self) -> dict[str, Any]:
        input_tokens = sum(int(c.get("input_tokens", 0)) for c in self.llm_calls)
        output_tokens = sum(int(c.get("output_tokens", 0)) for c in self.llm_calls)
        total_cost = round(sum(float(c.get("cost_usd", 0.0)) for c in self.llm_calls), 8)
        llm_ttfts = [c["llm_ttft_ms"] for c in self.llm_calls if c.get("llm_ttft_ms") is not None]
        local_overhead_ms = None
        if self.total_duration_ms is not None:
            local_overhead_ms = round(
                max(0.0, self.total_duration_ms - self.llm_total_duration_ms), 2
            )
        return {
            "status": self.status,
            "error_code": self.error_code,
            "ttft_ms": self.ttft_ms,
            "first_llm_ttft_ms": llm_ttfts[0] if llm_ttfts else None,
            "total_duration_ms": self.total_duration_ms,
            "llm_duration_ms": self.llm_total_duration_ms,
            "local_overhead_ms": local_overhead_ms,
            "retrieval_duration_ms": self.retrieval_duration_ms,
            "tools_duration_ms": self.tools_duration_ms,
            "llm_calls": len(self.llm_calls),
            "tool_calls": len(self.tool_calls),
            "retries": self.retries_count,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "cost_usd": total_cost,
            "config_version": self.version_bundle.get("config_version"),
        }

    def to_dict(self) -> dict[str, Any]:
        raw = {
            "trace_id": self.trace_id,
            "request_id": self.request_id,
            "namespace": self.namespace,
            "conversation_id": self.conversation_id,
            "identity": {
                "user_id": self.user_id,
                "tenant_id": self.tenant_id,
                "role": self.role,
            },
            "versions": self.version_bundle,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "status": self.status,
            "error_code": self.error_code,
            "error_message": self.error_message,
            "user_message": self.user_message_preview,
            "history": self.history_snapshot,
            "memory": self.memory_snapshot,
            "retrieval_events": self.retrieval_events,
            "context_budget": self.context_budget,
            "llm_calls": self.llm_calls,
            "tool_calls": self.tool_calls,
            "proposal": self.proposal,
            "sources": self.sources,
            "response_preview": self.response_preview,
            "metrics": self.summary_metrics(),
        }
        return redact_secrets(raw)


@contextmanager
def otel_span(name: str, attributes: dict[str, Any] | None = None):
    tracer = get_tracer()
    with tracer.start_as_current_span(name) as span:
        if attributes:
            clean = redact_secrets(attributes)
            for k, v in clean.items():
                if v is None:
                    continue
                if isinstance(v, (str, bool, int, float)):
                    span.set_attribute(k, v)
                else:
                    span.set_attribute(k, str(v)[:1000])
        yield span
