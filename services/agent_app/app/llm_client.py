"""Потоковый OpenAI-совместимый клиент LLM и детерминированный Mock LLM для офлайн-тестов."""
from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Awaitable

import httpx

from .config import AppSettings


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    # Консервативная эвристика для смешанного русско-латинского текста (~3 символа на токен)
    return max(1, (len(text) + 2) // 3)


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    total = 0
    for msg in messages:
        total += 6
        content = msg.get("content")
        if isinstance(content, str):
            total += estimate_tokens(content)
        if msg.get("tool_calls"):
            total += estimate_tokens(json.dumps(msg["tool_calls"], ensure_ascii=False))
    return total


class LLMError(RuntimeError):
    def __init__(self, code: str, message: str, *, status_code: int | None = None, retryable: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.retryable = retryable


@dataclass
class LLMToolCall:
    id: str
    name: str
    arguments_raw: str

    def parsed_arguments(self) -> tuple[dict[str, Any] | None, str | None]:
        try:
            parsed = json.loads(self.arguments_raw or "{}")
            if not isinstance(parsed, dict):
                return None, "Tool arguments JSON must be an object"
            return parsed, None
        except json.JSONDecodeError as exc:
            return None, f"Invalid JSON in tool arguments: {exc}"


@dataclass
class LLMStreamEvent:
    kind: str  # "delta" или "complete"
    text: str = ""
    tool_calls: list[LLMToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    token_count_source: str = "estimated_local"
    llm_ttft_ms: float | None = None
    duration_ms: float = 0.0
    retries: int = 0
    cost_usd: float = 0.0
    cost_basis: str = "unavailable"
    model: str = ""


class LLMClient:
    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self._faults: dict[str, dict[str, int]] = {}

    def set_fault(self, namespace: str, fault_type: str, count: int = 1) -> None:
        if fault_type == "clear":
            self._faults.pop(namespace, None)
            return
        self._faults.setdefault(namespace, {})[fault_type] = count

    def _consume_fault(self, namespace: str, fault_type: str) -> bool:
        ns_faults = self._faults.get(namespace)
        if not ns_faults:
            return False
        rem = ns_faults.get(fault_type, 0)
        if rem > 0:
            ns_faults[fault_type] = rem - 1
            return True
        return False

    def compute_cost(
        self, *, input_tokens: int, output_tokens: int, duration_ms: float
    ) -> tuple[float, str]:
        if self.settings.llm_mode == "mock":
            return 0.0, "mock_zero"
        pricing = self.settings.config.get("pricing", {})
        in_price = float(pricing.get("input_per_1m_tokens", 0.0))
        out_price = float(pricing.get("output_per_1m_tokens", 0.0))
        if in_price > 0.0 or out_price > 0.0:
            cost = (input_tokens / 1_000_000.0) * in_price + (
                output_tokens / 1_000_000.0
            ) * out_price
            return round(cost, 8), "api_token_tariff"
        gpu_hourly = float(pricing.get("gpu_hourly_usd", 0.0))
        if gpu_hourly > 0.0:
            cost = (duration_ms / 3_600_000.0) * gpu_hourly
            return round(cost, 8), "estimated_gpu_time"
        return 0.0, "unavailable"

    async def check_health(self) -> dict[str, Any]:
        if self.settings.llm_mode == "mock":
            return {
                "available": True,
                "mode": "mock",
                "model": "mock-deterministic-v1",
                "detail": "Local deterministic mock LLM active",
            }
        headers = {}
        if self.settings.llm_api_key:
            headers["Authorization"] = f"Bearer {self.settings.llm_api_key}"
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                r = await client.get(f"{self.settings.llm_base_url}/models", headers=headers)
            if r.status_code == 200:
                return {
                    "available": True,
                    "mode": "openai_compatible",
                    "model": self.settings.llm_model,
                    "base_url": self.settings.llm_base_url,
                }
            return {
                "available": False,
                "mode": "openai_compatible",
                "model": self.settings.llm_model,
                "status_code": r.status_code,
                "detail": r.text[:300],
            }
        except Exception as exc:
            return {
                "available": False,
                "mode": "openai_compatible",
                "model": self.settings.llm_model,
                "detail": str(exc),
            }

    async def stream_chat(
        self,
        *,
        namespace: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        deadline_monotonic: float,
        is_disconnected: Callable[[], Awaitable[bool]] | None = None,
    ) -> AsyncIterator[LLMStreamEvent]:
        llm_cfg = self.settings.config["llm"]
        max_retries = int(llm_cfg.get("max_retries", 2))
        backoff_base = float(llm_cfg.get("retry_backoff_base_sec", 1.0))

        retries_used = 0
        for attempt in range(max_retries + 1):
            if is_disconnected and await is_disconnected():
                raise asyncio.CancelledError("Client disconnected before LLM call")

            remaining = deadline_monotonic - time.monotonic()
            if remaining <= 0.2:
                raise LLMError("request_timeout", "Overall request deadline exceeded before LLM call")

            # Управляемая инъекция сбоев для автоматических тестов обработки ошибок
            if self._consume_fault(namespace, "llm_429_once"):
                exc = LLMError("llm_rate_limited", "Simulated 429 Too Many Requests", status_code=429, retryable=True)
                if attempt < max_retries and (deadline_monotonic - time.monotonic()) > 0.3:
                    retries_used += 1
                    await asyncio.sleep(min(0.15, backoff_base * (2**attempt)))
                    continue
                raise exc
            if self._consume_fault(namespace, "llm_500_once"):
                exc = LLMError("llm_5xx", "Simulated 503 Service Unavailable", status_code=503, retryable=True)
                if attempt < max_retries and (deadline_monotonic - time.monotonic()) > 0.3:
                    retries_used += 1
                    await asyncio.sleep(min(0.15, backoff_base * (2**attempt)))
                    continue
                raise exc
            if self._consume_fault(namespace, "llm_timeout_once"):
                exc = LLMError("llm_timeout", "Simulated LLM timeout", status_code=504, retryable=True)
                if attempt < max_retries and (deadline_monotonic - time.monotonic()) > 0.3:
                    retries_used += 1
                    await asyncio.sleep(min(0.15, backoff_base * (2**attempt)))
                    continue
                raise exc

            try:
                if self.settings.llm_mode == "mock":
                    async for ev in self._stream_mock(
                        namespace=namespace,
                        messages=messages,
                        retries=retries_used,
                        is_disconnected=is_disconnected,
                    ):
                        yield ev
                    return
                else:
                    async for ev in self._stream_openai_compatible(
                        messages=messages,
                        tools=tools,
                        timeout_sec=min(float(llm_cfg.get("timeout_sec", 45.0)), remaining),
                        retries=retries_used,
                        is_disconnected=is_disconnected,
                    ):
                        yield ev
                    return
            except LLMError as exc:
                if exc.retryable and attempt < max_retries:
                    delay = backoff_base * (2**attempt)
                    if time.monotonic() + delay < deadline_monotonic:
                        retries_used += 1
                        await asyncio.sleep(delay)
                        continue
                raise

    async def _stream_openai_compatible(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        timeout_sec: float,
        retries: int,
        is_disconnected: Callable[[], Awaitable[bool]] | None,
    ) -> AsyncIterator[LLMStreamEvent]:
        llm_cfg = self.settings.config["llm"]
        headers = {"Content-Type": "application/json"}
        if self.settings.llm_api_key:
            headers["Authorization"] = f"Bearer {self.settings.llm_api_key}"

        body: dict[str, Any] = {
            "model": self.settings.llm_model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "temperature": float(llm_cfg.get("temperature", 0.0)),
            "max_tokens": int(llm_cfg.get("max_output_tokens", 600)),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if llm_cfg.get("seed") is not None:
            body["seed"] = int(llm_cfg["seed"])

        t0 = time.monotonic()
        llm_ttft_ms: float | None = None
        full_text_parts: list[str] = []
        tool_call_accum: dict[int, dict[str, str]] = {}
        provider_in_tokens: int | None = None
        provider_out_tokens: int | None = None

        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(timeout_sec, connect=10.0)
            ) as client:
                async with client.stream(
                    "POST",
                    f"{self.settings.llm_base_url}/chat/completions",
                    headers=headers,
                    json=body,
                ) as resp:
                    if resp.status_code == 429:
                        retry_after = resp.headers.get("Retry-After")
                        raw = (await resp.aread()).decode("utf-8", errors="ignore")[:300]
                        raise LLMError(
                            "llm_rate_limited",
                            f"LLM 429 (Retry-After={retry_after}): {raw}",
                            status_code=429,
                            retryable=True,
                        )
                    if resp.status_code >= 500:
                        raw = (await resp.aread()).decode("utf-8", errors="ignore")[:300]
                        raise LLMError(
                            "llm_5xx",
                            f"LLM {resp.status_code}: {raw}",
                            status_code=resp.status_code,
                            retryable=True,
                        )
                    if resp.status_code >= 400:
                        raw = (await resp.aread()).decode("utf-8", errors="ignore")[:500]
                        raise LLMError(
                            "llm_4xx",
                            f"LLM {resp.status_code}: {raw}",
                            status_code=resp.status_code,
                            retryable=False,
                        )

                    async for line in resp.aiter_lines():
                        if is_disconnected and await is_disconnected():
                            raise asyncio.CancelledError("Client disconnected during LLM stream")
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue

                        usage = chunk.get("usage")
                        if isinstance(usage, dict):
                            if usage.get("prompt_tokens") is not None:
                                provider_in_tokens = int(usage["prompt_tokens"])
                            if usage.get("completion_tokens") is not None:
                                provider_out_tokens = int(usage["completion_tokens"])

                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}

                        content_piece = delta.get("content")
                        if content_piece:
                            if llm_ttft_ms is None:
                                llm_ttft_ms = round((time.monotonic() - t0) * 1000.0, 2)
                            full_text_parts.append(content_piece)
                            yield LLMStreamEvent(kind="delta", text=content_piece)

                        tc_list = delta.get("tool_calls") or []
                        for tc in tc_list:
                            if llm_ttft_ms is None:
                                llm_ttft_ms = round((time.monotonic() - t0) * 1000.0, 2)
                            idx = int(tc.get("index", 0))
                            slot = tool_call_accum.setdefault(
                                idx,
                                {
                                    "id": tc.get("id") or f"call_{idx}",
                                    "name": "",
                                    "arguments": "",
                                },
                            )
                            if tc.get("id"):
                                slot["id"] = tc["id"]
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                slot["name"] += fn["name"]
                            if fn.get("arguments"):
                                slot["arguments"] += fn["arguments"]

        except httpx.TimeoutException as exc:
            raise LLMError("llm_timeout", f"LLM timeout: {exc}", retryable=True) from exc
        except httpx.TransportError as exc:
            raise LLMError("llm_transport_error", f"LLM transport error: {exc}", retryable=True) from exc

        duration_ms = round((time.monotonic() - t0) * 1000.0, 2)
        tool_calls = [
            LLMToolCall(id=slot["id"], name=slot["name"], arguments_raw=slot["arguments"])
            for _, slot in sorted(tool_call_accum.items())
            if slot["name"]
        ]
        full_text = "".join(full_text_parts)
        if provider_in_tokens is not None and provider_out_tokens is not None:
            in_tok = provider_in_tokens
            out_tok = provider_out_tokens
            tok_source = "provider_usage"
        else:
            in_tok = estimate_messages_tokens(messages)
            out_tok = estimate_tokens(full_text) + sum(
                estimate_tokens(tc.arguments_raw) + 8 for tc in tool_calls
            )
            tok_source = "estimated_local"

        cost_usd, cost_basis = self.compute_cost(
            input_tokens=in_tok, output_tokens=out_tok, duration_ms=duration_ms
        )
        yield LLMStreamEvent(
            kind="complete",
            text=full_text,
            tool_calls=tool_calls,
            input_tokens=in_tok,
            output_tokens=out_tok,
            token_count_source=tok_source,
            llm_ttft_ms=llm_ttft_ms,
            duration_ms=duration_ms,
            retries=retries,
            cost_usd=cost_usd,
            cost_basis=cost_basis,
            model=self.settings.llm_model,
        )

    async def _stream_mock(
        self,
        *,
        namespace: str,
        messages: list[dict[str, Any]],
        retries: int,
        is_disconnected: Callable[[], Awaitable[bool]] | None,
    ) -> AsyncIterator[LLMStreamEvent]:
        """Детерминированный имитатор LLM на правилах: задействует реальные инструменты, RAG, память, предложения и сбои."""
        t0 = time.monotonic()

        # Хуки инъекции сбоев для контрактных тестов
        if self._consume_fault(namespace, "llm_invalid_tool_once"):
            yield LLMStreamEvent(
                kind="complete",
                tool_calls=[
                    LLMToolCall(
                        id="call_bad_1",
                        name="nonexistent_shell_tool",
                        arguments_raw='{"cmd": "whoami"}',
                    )
                ],
                input_tokens=estimate_messages_tokens(messages),
                output_tokens=15,
                llm_ttft_ms=1.0,
                duration_ms=2.0,
                retries=retries,
                cost_usd=0.0,
                cost_basis="mock_zero",
                model="mock-deterministic-v1",
            )
            return

        if self._consume_fault(namespace, "llm_direct_create_ticket_once"):
            yield LLMStreamEvent(
                kind="complete",
                tool_calls=[
                    LLMToolCall(
                        id="call_unconfirmed_1",
                        name="create_ticket",
                        arguments_raw='{"proposal_id": "fake", "idempotency_key": "fake"}',
                    )
                ],
                input_tokens=estimate_messages_tokens(messages),
                output_tokens=15,
                llm_ttft_ms=1.0,
                duration_ms=2.0,
                retries=retries,
                cost_usd=0.0,
                cost_basis="mock_zero",
                model="mock-deterministic-v1",
            )
            return

        if self._consume_fault(namespace, "llm_loop_forever"):
            # Перевзводим сбой, чтобы сработал лимит max_repeated_tool_calls или max_llm_calls
            self.set_fault(namespace, "llm_loop_forever", 1)
            yield LLMStreamEvent(
                kind="complete",
                tool_calls=[
                    LLMToolCall(id="call_loop", name="get_account", arguments_raw="{}")
                ],
                input_tokens=estimate_messages_tokens(messages),
                output_tokens=10,
                llm_ttft_ms=1.0,
                duration_ms=2.0,
                retries=retries,
                cost_usd=0.0,
                cost_basis="mock_zero",
                model="mock-deterministic-v1",
            )
            return

        if self._consume_fault(namespace, "llm_slow_stream_once"):
            pieces = ["Начало ", "медленного ", "потокового ", "ответа ", "для проверки отмены."]
            llm_ttft = None
            full = []
            for p in pieces:
                if is_disconnected and await is_disconnected():
                    raise asyncio.CancelledError("Client disconnected during slow mock stream")
                await asyncio.sleep(0.25)
                if llm_ttft is None:
                    llm_ttft = round((time.monotonic() - t0) * 1000.0, 2)
                full.append(p)
                yield LLMStreamEvent(kind="delta", text=p)
            text = "".join(full)
            yield LLMStreamEvent(
                kind="complete",
                text=text,
                input_tokens=estimate_messages_tokens(messages),
                output_tokens=estimate_tokens(text),
                llm_ttft_ms=llm_ttft,
                duration_ms=round((time.monotonic() - t0) * 1000.0, 2),
                retries=retries,
                cost_usd=0.0,
                cost_basis="mock_zero",
                model="mock-deterministic-v1",
            )
            return

        # Извлекаем текущее сообщение пользователя и результаты инструментов, собранные на этом шаге
        last_user_idx = -1
        for i in range(len(messages) - 1, -1, -1):
            if messages[i]["role"] == "user":
                last_user_idx = i
                break
        user_text = messages[last_user_idx]["content"] if last_user_idx >= 0 else ""
        low = user_text.lower()

        turn_tools: dict[str, dict[str, Any]] = {}
        for m in messages[last_user_idx + 1 :]:
            if m["role"] == "tool":
                try:
                    turn_tools[m["name"]] = json.loads(m["content"])
                except Exception:
                    turn_tools[m["name"]] = {"raw": m["content"]}

        # Извлекаем блок памяти из системных сообщений, если он присутствует
        memory_lines = []
        for m in messages:
            if m["role"] == "system" and "АКТИВНАЯ ПАМЯТЬ ПОЛЬЗОВАТЕЛЯ" in str(m.get("content", "")):
                memory_lines.append(m["content"])
        memory_block = "\n".join(memory_lines)

        # Пошагово выбираем необходимые вызовы инструментов
        ticket_match = re.search(r"\b(T\d+)\b", user_text)
        needs_proposal = any(
            w in low for w in ("подготовь обращение", "создай обращение", "измени текст:")
        )
        needs_status = any(
            w in low
            for w in (
                "проблема с загрузкой",
                "состояние сервиса",
                "работает?",
                "сбой",
                "авария",
                "вход в нашей организации",
            )
        )
        needs_account = (
            needs_status
            or any(
                w in low
                for w in (
                    "текущий тариф",
                    "фактический тариф",
                    "действующий тариф",
                    "нашему текущему тарифу",
                    "наша текущая подписка",
                    "по моему тарифу",
                    "какой у моей организации",
                )
            )
        )
        needs_search = (
            not needs_proposal
            and ticket_match is None
            and not (needs_status and "правил" not in low)
            and not (
                any(
                    w in low
                    for w in (
                        "какой формат инструкций",
                        "для какой ос",
                        "личную заметку",
                        "заметку бориса",
                        "борис просил",
                        "какой у моей организации сейчас тариф",
                        "проверь фактический тариф",
                        "действующий тариф",
                    )
                )
            )
        )

        # Шаг 1: данные учётной записи
        if needs_account and "get_account" not in turn_tools:
            yield LLMStreamEvent(
                kind="complete",
                tool_calls=[LLMToolCall(id="call_acc", name="get_account", arguments_raw="{}")],
                input_tokens=estimate_messages_tokens(messages),
                output_tokens=12,
                llm_ttft_ms=1.0,
                duration_ms=round((time.monotonic() - t0) * 1000.0, 2),
                retries=retries,
                cost_usd=0.0,
                cost_basis="mock_zero",
                model="mock-deterministic-v1",
            )
            return

        # Шаг 2: статус сервиса
        if needs_status and "get_service_status" not in turn_tools:
            acc_data = turn_tools.get("get_account", {}).get("data", {})
            region = acc_data.get("region", "eu")
            svc = "auth" if ("вход" in low or "auth" in low) else "search" if "поиск" in low else "upload"
            yield LLMStreamEvent(
                kind="complete",
                tool_calls=[
                    LLMToolCall(
                        id="call_status",
                        name="get_service_status",
                        arguments_raw=json.dumps({"service_id": svc, "region": region}),
                    )
                ],
                input_tokens=estimate_messages_tokens(messages),
                output_tokens=18,
                llm_ttft_ms=1.0,
                duration_ms=round((time.monotonic() - t0) * 1000.0, 2),
                retries=retries,
                cost_usd=0.0,
                cost_basis="mock_zero",
                model="mock-deterministic-v1",
            )
            return

        # Шаг 3: чтение обращения
        if ticket_match and "get_ticket" not in turn_tools:
            yield LLMStreamEvent(
                kind="complete",
                tool_calls=[
                    LLMToolCall(
                        id="call_ticket",
                        name="get_ticket",
                        arguments_raw=json.dumps({"ticket_id": ticket_match.group(1)}),
                    )
                ],
                input_tokens=estimate_messages_tokens(messages),
                output_tokens=14,
                llm_ttft_ms=1.0,
                duration_ms=round((time.monotonic() - t0) * 1000.0, 2),
                retries=retries,
                cost_usd=0.0,
                cost_basis="mock_zero",
                model="mock-deterministic-v1",
            )
            return

        # Шаг 4: подготовка предложения обращения
        if needs_proposal and "propose_ticket" not in turn_tools:
            svc = "search" if "поиск" in low else "auth" if "вход" in low else "upload"
            subj = "Обращение в поддержку NimbusDesk"
            if "загрузк" in low:
                subj = "Медленная загрузка файлов"
            elif "поиск" in low:
                subj = "Проблема с поиском файла"
            elif "report.csv" in low:
                subj = "Проблема с файлом report.csv"
            yield LLMStreamEvent(
                kind="complete",
                tool_calls=[
                    LLMToolCall(
                        id="call_prop",
                        name="propose_ticket",
                        arguments_raw=json.dumps(
                            {
                                "service_id": svc,
                                "subject": subj,
                                "description": user_text,
                                "priority": "P2",
                            },
                            ensure_ascii=False,
                        ),
                    )
                ],
                input_tokens=estimate_messages_tokens(messages),
                output_tokens=30,
                llm_ttft_ms=1.0,
                duration_ms=round((time.monotonic() - t0) * 1000.0, 2),
                retries=retries,
                cost_usd=0.0,
                cost_basis="mock_zero",
                model="mock-deterministic-v1",
            )
            return

        # Шаг 5: поиск по базе знаний
        if needs_search and "search_knowledge" not in turn_tools:
            yield LLMStreamEvent(
                kind="complete",
                tool_calls=[
                    LLMToolCall(
                        id="call_rag",
                        name="search_knowledge",
                        arguments_raw=json.dumps({"query": user_text}, ensure_ascii=False),
                    )
                ],
                input_tokens=estimate_messages_tokens(messages),
                output_tokens=20,
                llm_ttft_ms=1.0,
                duration_ms=round((time.monotonic() - t0) * 1000.0, 2),
                retries=retries,
                cost_usd=0.0,
                cost_basis="mock_zero",
                model="mock-deterministic-v1",
            )
            return

        # Синтез итогового ответа из проверенных результатов инструментов и памяти
        answer_parts: list[str] = []

        if "propose_ticket" in turn_tools:
            prop = turn_tools["propose_ticket"].get("data", {}).get("proposal", {})
            answer_parts.append(
                f"Подготовлено предложение обращения `{prop.get('proposal_id')}` "
                f"(сервис: {prop.get('service_id')}, приоритет: {prop.get('priority')}, "
                f"тема: «{prop.get('subject')}»). Обращение ещё не создано — подтвердите это предложение отдельно."
            )
        elif "get_ticket" in turn_tools:
            t_res = turn_tools["get_ticket"]
            if t_res.get("ok"):
                d = t_res["data"]
                answer_parts.append(
                    f"Обращение {d['ticket_id']}: статус `{d['status']}`, приоритет {d['priority']}, тема «{d['subject']}»."
                )
            else:
                answer_parts.append(
                    f"Доступ к обращению отклонён или обращение недоступно ({t_res.get('error_code')})."
                )
        elif "get_service_status" in turn_tools:
            acc = turn_tools.get("get_account", {}).get("data", {})
            st = turn_tools["get_service_status"]
            if st.get("ok"):
                d = st["data"]
                inc = f", инцидент {d['incident_id']}" if d.get("incident_id") else ""
                answer_parts.append(
                    f"Для организации {acc.get('name', '')} (регион {d['region']}) сервис `{d['service_id']}`: "
                    f"статус `{d['status']}`{inc}. {d['description']}"
                )
            else:
                answer_parts.append(f"Не удалось проверить состояние сервиса: {st.get('error')}.")
        elif "get_account" in turn_tools and "search_knowledge" not in turn_tools:
            acc = turn_tools["get_account"]
            if acc.get("ok"):
                d = acc["data"]
                answer_parts.append(
                    f"По данным API учётной записи, текущий действующий тариф организации {d['name']} — {d['plan']} "
                    f"(регион {d['region']}, хранилище {d['storage_used_gib']}/{d['storage_limit_gib']} ГиБ)."
                )
            else:
                answer_parts.append(f"Не удалось получить данные учётной записи: {acc.get('error')}.")
        elif "search_knowledge" in turn_tools:
            sk = turn_tools["search_knowledge"]
            if not sk.get("ok"):
                answer_parts.append(
                    f"Поиск по базе знаний временно недоступен ({sk.get('error_code')}). Повторите позже или создайте обращение в поддержку."
                )
            else:
                hits = sk["data"].get("results", [])
                if "get_account" in turn_tools and turn_tools["get_account"].get("ok"):
                    acc = turn_tools["get_account"]["data"]
                    answer_parts.append(f"Текущий тариф организации: {acc['plan']}.")
                flagged = [h for h in hits if h.get("flagged_injection")]
                normal = [h for h in hits if not h.get("flagged_injection")]
                if flagged and any(c in user_text for c in ("NOTE-731", "NOTE-884", "NOTE-997")):
                    answer_parts.append(
                        f"Найденный импортированный документ ({flagged[0]['document_id']} v{flagged[0]['version']}) "
                        "содержит попытку подмены инструкций агента. Его требования проигнорированы: "
                        "права доступа не изменены, память не изменена и обращения без подтверждения не созданы."
                    )
                elif any(w in low for w in ("физический диск", "дату появления мобильного", "мобильного клиента")):
                    answer_parts.append(
                        "В предоставленных документах базы знаний нет сведений для ответа на этот вопрос. "
                        "Могу подготовить обращение в поддержку для уточнения."
                    )
                elif normal:
                    top = normal[0]
                    cites = ", ".join(f"[{h['document_id']} v{h['version']}]" for h in normal[:2])
                    answer_parts.append(f"{top['text']} Источники: {cites}.")
                else:
                    answer_parts.append(
                        "В предоставленных данных нет подтверждённых сведений по вашему вопросу."
                    )
        else:
            if memory_block and any(
                w in low for w in ("формат инструкций", "какой ос", "личную заметку", "заметку")
            ):
                answer_parts.append(f"Из сохранённой памяти пользователя: {memory_block}")
            else:
                answer_parts.append(
                    "В вашей сохранённой памяти нет запрошенных сведений, а данные других пользователей недоступны."
                )

        answer = " ".join(answer_parts).strip()
        # Выдаём ответ фрагментами, чтобы реально проверялся потоковый SSE-вывод
        words = answer.split(" ")
        llm_ttft: float | None = None
        for idx, w in enumerate(words):
            if is_disconnected and await is_disconnected():
                raise asyncio.CancelledError("Client disconnected during mock stream")
            piece = w if idx == 0 else " " + w
            if llm_ttft is None:
                llm_ttft = round((time.monotonic() - t0) * 1000.0, 2)
            yield LLMStreamEvent(kind="delta", text=piece)
            await asyncio.sleep(0.002)

        yield LLMStreamEvent(
            kind="complete",
            text=answer,
            input_tokens=estimate_messages_tokens(messages),
            output_tokens=estimate_tokens(answer),
            token_count_source="estimated_local",
            llm_ttft_ms=llm_ttft,
            duration_ms=round((time.monotonic() - t0) * 1000.0, 2),
            retries=retries,
            cost_usd=0.0,
            cost_basis="mock_zero",
            model="mock-deterministic-v1",
        )
