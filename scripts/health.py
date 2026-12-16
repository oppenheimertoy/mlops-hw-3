"""Скрипт проверки доступности сервисов NimbusDesk и LLM (только стандартная библиотека)."""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request


def fetch_json(url: str, timeout: float = 5.0) -> tuple[int, dict]:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")
        return exc.code, {"error": body}
    except Exception as exc:
        return 0, {"error": str(exc)}


def check_url_ok(url: str, timeout: float = 3.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return 200 <= resp.status < 400
    except Exception:
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Проверка доступности сервисов NimbusDesk и LLM")
    parser.add_argument("--app-url", default="http://localhost:8080")
    parser.add_argument("--domain-url", default="http://localhost:8081")
    parser.add_argument("--phoenix-url", default="http://localhost:6006")
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--skip-phoenix", action="store_true")
    args = parser.parse_args()

    deadline = time.monotonic() + (args.timeout if args.wait else 1)
    while True:
        code, data = fetch_json(f"{args.app_url.rstrip('/')}/health")
        deps = data.get("dependencies", {}) if isinstance(data, dict) else {}
        core_ok = (
            code == 200
            and deps.get("postgres") is True
            and deps.get("qdrant") is True
            and deps.get("domain_api") is True
        )
        if core_ok or not args.wait or time.monotonic() >= deadline:
            break
        time.sleep(2)

    phoenix_ok = True if args.skip_phoenix else check_url_ok(args.phoenix_url)
    llm = data.get("llm", {}) if isinstance(data, dict) else {}
    versions = data.get("versions", {}) if isinstance(data, dict) else {}

    report = {
        "app_reachable": code == 200,
        "core_status": data.get("status") if isinstance(data, dict) else "unreachable",
        "dependencies": {
            "postgres": deps.get("postgres", False),
            "qdrant": deps.get("qdrant", False),
            "domain_api": deps.get("domain_api", False),
            "phoenix": "skipped" if args.skip_phoenix else phoenix_ok,
        },
        "versions": versions,
        "knowledge_counts": data.get("knowledge_counts", {}),
        "llm_availability": {
            "available": llm.get("available", False),
            "mode": llm.get("mode"),
            "model": llm.get("model"),
            "detail": llm.get("detail"),
        },
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not core_ok:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
