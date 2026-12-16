"""Нагрузочный генератор для агента поддержки NimbusDesk (параллелизм 1, 4, 8)."""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import time
import uuid
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = REPO_ROOT / "artifacts" / "load"

TOKENS = {
    "alice": os.environ.get("TOKEN_ALICE", "tok_alice_aurora_user"),
    "anton": os.environ.get("TOKEN_ANTON", "tok_anton_aurora_user"),
    "olga": os.environ.get("TOKEN_OLGA", "tok_olga_aurora_operator"),
    "boris": os.environ.get("TOKEN_BORIS", "tok_boris_borealis_user"),
}

# Фиксированная сбалансированная смесь запросов: публичный RAG, одиночные и составные инструменты, вопрос без ответа
WORKLOAD_MIX: list[tuple[str, str, str]] = [
    ("rag", "alice", "Пройдёт ли один файл 1025 МиБ на Team?"),
    ("rag", "alice", "На Business файл удалён 80 дней назад. Срок корзины уже прошёл?"),
    ("rag", "alice", "Для Business пришёл 429 и Retry-After: 12. Что делать и какой лимит?"),
    ("single_tool", "alice", "Какой у моей организации сейчас тариф?"),
    ("single_tool", "alice", "Проверь статус моего обращения T100."),
    ("multi_tool", "alice", "Есть ли сейчас проблема с загрузкой у нас?"),
    ("multi_tool", "boris", "Сейчас вход в нашей организации вообще работает?"),
    ("rag_tool", "alice", "Поддерживает ли наша текущая подписка SAML SSO?"),
    ("unknown", "alice", "Назови точную дату появления мобильного клиента NimbusDesk."),
    ("rag", "alice", "Business сохраняет сто дней истории файла?"),
]


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = (len(s) - 1) * p
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(s[lo], 2)
    return round(s[lo] + (s[hi] - s[lo]) * (idx - lo), 2)


async def execute_one_request(
    *,
    client: httpx.AsyncClient,
    app_url: str,
    ns: str,
    req_index: int,
    kind: str,
    user: str,
    text: str,
    is_warmup: bool,
) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {TOKENS[user]}", "X-Test-Namespace": ns}
    t_start = time.monotonic()
    try:
        rc = await client.post(
            f"{app_url}/v1/conversations",
            headers=headers,
            json={"title": f"load-{req_index}"},
        )
        if rc.status_code != 201:
            return {
                "index": req_index,
                "is_warmup": is_warmup,
                "kind": kind,
                "user": user,
                "ok": False,
                "http_status": rc.status_code,
                "error_code": "create_conv_failed",
                "ttft_ms": None,
                "total_ms": round((time.monotonic() - t_start) * 1000.0, 2),
            }
        conv_id = rc.json()["conversation_id"]

        t_msg = time.monotonic()
        client_ttft_ms: float | None = None
        done_payload = None
        error_payload = None
        deltas: list[str] = []

        async with client.stream(
            "POST",
            f"{app_url}/v1/conversations/{conv_id}/messages/stream",
            headers={**headers, "Idempotency-Key": f"load-{ns}-{req_index}"},
            json={"text": text},
        ) as resp:
            if resp.status_code != 200:
                body = (await resp.aread()).decode("utf-8", errors="ignore")[:300]
                return {
                    "index": req_index,
                    "is_warmup": is_warmup,
                    "kind": kind,
                    "user": user,
                    "ok": False,
                    "http_status": resp.status_code,
                    "error_code": f"http_{resp.status_code}",
                    "error": body,
                    "ttft_ms": None,
                    "total_ms": round((time.monotonic() - t_msg) * 1000.0, 2),
                }
            ev_name = "message"
            async for line in resp.aiter_lines():
                if line.startswith("event:"):
                    ev_name = line[6:].strip()
                elif line.startswith("data:"):
                    payload = json.loads(line[5:].strip())
                    if ev_name == "delta" and payload.get("text"):
                        if client_ttft_ms is None:
                            client_ttft_ms = round((time.monotonic() - t_msg) * 1000.0, 2)
                        deltas.append(payload["text"])
                    elif ev_name == "done":
                        done_payload = payload
                    elif ev_name == "error":
                        error_payload = payload

        total_ms = round((time.monotonic() - t_msg) * 1000.0, 2)
        metrics = (done_payload or error_payload or {}).get("metrics", {})
        ok = done_payload is not None and error_payload is None
        return {
            "index": req_index,
            "is_warmup": is_warmup,
            "kind": kind,
            "user": user,
            "ok": ok,
            "http_status": 200,
            "error_code": error_payload.get("error_code") if error_payload else None,
            "ttft_ms": client_ttft_ms,
            "server_ttft_ms": metrics.get("ttft_ms"),
            "first_llm_ttft_ms": metrics.get("first_llm_ttft_ms"),
            "total_ms": total_ms,
            "llm_duration_ms": metrics.get("llm_duration_ms"),
            "local_overhead_ms": metrics.get("local_overhead_ms"),
            "llm_calls": metrics.get("llm_calls", 0),
            "retries": metrics.get("retries", 0),
            "input_tokens": metrics.get("input_tokens", 0),
            "output_tokens": metrics.get("output_tokens", 0),
            "cost_usd": metrics.get("cost_usd", 0.0),
            "answer_chars": len("".join(deltas)),
            "trace_id": (done_payload or error_payload or {}).get("trace_id"),
        }
    except Exception as exc:
        return {
            "index": req_index,
            "is_warmup": is_warmup,
            "kind": kind,
            "user": user,
            "ok": False,
            "http_status": 0,
            "error_code": "client_exception",
            "error": str(exc),
            "ttft_ms": None,
            "total_ms": round((time.monotonic() - t_start) * 1000.0, 2),
        }


async def run_level(
    *,
    app_url: str,
    domain_url: str,
    config_name: str,
    concurrency: int,
    num_requests: int,
    warmup_requests: int,
) -> dict[str, Any]:
    ns = f"load-{config_name}-c{concurrency}-{uuid.uuid4().hex[:6]}"
    async with httpx.AsyncClient(timeout=120.0) as client:
        await client.post(f"{domain_url}/v1/admin/reset-namespace", headers={"X-Test-Namespace": ns})
        await client.post(f"{app_url}/v1/admin/reset-namespace", headers={"X-Test-Namespace": ns})

        # Отдельная фаза прогрева (исключается из итоговой статистики замеров)
        warmup_results = []
        for i in range(warmup_requests):
            kind, user, text = WORKLOAD_MIX[i % len(WORKLOAD_MIX)]
            warmup_results.append(
                await execute_one_request(
                    client=client,
                    app_url=app_url,
                    ns=ns,
                    req_index=i,
                    kind=kind,
                    user=user,
                    text=text,
                    is_warmup=True,
                )
            )

        sem = asyncio.Semaphore(concurrency)
        wall_t0 = time.monotonic()

        async def worker(idx: int) -> dict[str, Any]:
            kind, user, text = WORKLOAD_MIX[idx % len(WORKLOAD_MIX)]
            async with sem:
                return await execute_one_request(
                    client=client,
                    app_url=app_url,
                    ns=ns,
                    req_index=idx,
                    kind=kind,
                    user=user,
                    text=text,
                    is_warmup=False,
                )

        measured = await asyncio.gather(*(worker(i) for i in range(num_requests)))
        wall_sec = time.monotonic() - wall_t0

    successes = [r for r in measured if r["ok"]]
    failures = [r for r in measured if not r["ok"]]
    ttfts = [r["ttft_ms"] for r in successes if r.get("ttft_ms") is not None]
    totals_ok = [r["total_ms"] for r in successes if r.get("total_ms") is not None]
    totals_all = [r["total_ms"] for r in measured if r.get("total_ms") is not None]
    llm_durs = [r["llm_duration_ms"] for r in successes if r.get("llm_duration_ms") is not None]
    local_durs = [r["local_overhead_ms"] for r in successes if r.get("local_overhead_ms") is not None]

    error_breakdown: dict[str, int] = {}
    for f in failures:
        ec = str(f.get("error_code") or "unknown")
        error_breakdown[ec] = error_breakdown.get(ec, 0) + 1

    summary = {
        "config": config_name,
        "concurrency": concurrency,
        "warmup_requests": warmup_requests,
        "requests_total": len(measured),
        "successes": len(successes),
        "errors": len(failures),
        "success_rate": round(len(successes) / max(1, len(measured)), 4),
        "error_breakdown": error_breakdown,
        "wall_duration_sec": round(wall_sec, 3),
        "throughput_rps": round(len(measured) / max(0.001, wall_sec), 3),
        "ttft_p50_ms": percentile(ttfts, 0.50),
        "ttft_p95_ms": percentile(ttfts, 0.95),
        "total_ok_p50_ms": percentile(totals_ok, 0.50),
        "total_ok_p95_ms": percentile(totals_ok, 0.95),
        "total_all_p50_ms": percentile(totals_all, 0.50),
        "total_all_p95_ms": percentile(totals_all, 0.95),
        "llm_duration_p50_ms": percentile(llm_durs, 0.50),
        "local_overhead_p50_ms": percentile(local_durs, 0.50),
        "input_tokens": sum(int(r.get("input_tokens", 0)) for r in measured),
        "output_tokens": sum(int(r.get("output_tokens", 0)) for r in measured),
        "cost_usd": round(sum(float(r.get("cost_usd", 0.0)) for r in measured), 6),
        "retries_total": sum(int(r.get("retries", 0)) for r in measured),
        "sample_note": (
            f"n={len(successes)} successful requests; p95 on n=30 has wide confidence interval "
            "(2nd-highest sample dominates)."
        ),
    }

    out_dir = ARTIFACTS_DIR / config_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"load_c{concurrency}.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in (warmup_results + measured)) + "\n",
        encoding="utf-8",
    )
    (out_dir / f"summary_c{concurrency}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NimbusDesk load benchmark")
    parser.add_argument("--config", default="baseline")
    parser.add_argument("--concurrency", default="4", help="Single int or comma-separated list, e.g. 1,4,8")
    parser.add_argument("--requests", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--app-url", default="http://localhost:8080")
    parser.add_argument("--domain-url", default="http://localhost:8081")
    args = parser.parse_args()

    levels = [int(x.strip()) for x in str(args.concurrency).split(",") if x.strip()]
    summaries = []
    for c in levels:
        print(f"=== Load run: config={args.config}, concurrency={c}, requests={args.requests} (+{args.warmup} warmup) ===")
        s = asyncio.run(
            run_level(
                app_url=args.app_url.rstrip("/"),
                domain_url=args.domain_url.rstrip("/"),
                config_name=args.config,
                concurrency=c,
                num_requests=args.requests,
                warmup_requests=args.warmup,
            )
        )
        summaries.append(s)
        print(json.dumps(s, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
