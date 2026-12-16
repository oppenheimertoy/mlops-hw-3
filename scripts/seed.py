"""Идемпотентная загрузка исходного состояния сервиса и базы знаний (только стандартная библиотека)."""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request


def post_json(url: str, headers: dict[str, str] | None = None) -> dict:
    req = urllib.request.Request(
        url,
        data=b"{}",
        method="POST",
        headers={"Content-Type": "application/json", **(headers or {})},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Идемпотентная загрузка исходных данных NimbusDesk")
    parser.add_argument("--app-url", default="http://localhost:8080")
    parser.add_argument("--domain-url", default="http://localhost:8081")
    parser.add_argument("--namespace", default="default")
    args = parser.parse_args()

    hdrs = {"X-Test-Namespace": args.namespace}
    domain_res = post_json(f"{args.domain_url.rstrip('/')}/v1/admin/seed", headers=hdrs)
    rag_res = post_json(f"{args.app_url.rstrip('/')}/v1/admin/seed-knowledge", headers=hdrs)

    print(
        json.dumps(
            {"domain_seed": domain_res, "knowledge_seed": rag_res},
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
