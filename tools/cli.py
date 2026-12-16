"""Итоговая реализация CLI"""
from __future__ import annotations

import argparse
import json
import os
import sys
import uuid

import httpx

DEFAULT_TOKENS = {
    "alice": os.environ.get("TOKEN_ALICE", "tok_alice_aurora_user"),
    "anton": os.environ.get("TOKEN_ANTON", "tok_anton_aurora_user"),
    "olga": os.environ.get("TOKEN_OLGA", "tok_olga_aurora_operator"),
    "boris": os.environ.get("TOKEN_BORIS", "tok_boris_borealis_user"),
}


def headers(user: str, namespace: str, extra: dict[str, str] | None = None) -> dict[str, str]:
    tok = DEFAULT_TOKENS.get(user, user)
    h = {"Authorization": f"Bearer {tok}", "X-Test-Namespace": namespace}
    if extra:
        h.update(extra)
    return h


def cmd_chat(args: argparse.Namespace) -> None:
    base = args.app_url.rstrip("/")
    with httpx.Client(timeout=120.0) as client:
        conv_id = args.conversation_id
        if not conv_id:
            r = client.post(
                f"{base}/v1/conversations",
                headers=headers(args.user, args.namespace),
                json={"title": "cli"},
            )
            r.raise_for_status()
            conv_id = r.json()["conversation_id"]
            print(f"[conversation_id={conv_id}]", file=sys.stderr)

        idem = args.idempotency_key or f"cli-{uuid.uuid4().hex[:10]}"
        with client.stream(
            "POST",
            f"{base}/v1/conversations/{conv_id}/messages/stream",
            headers=headers(args.user, args.namespace, {"Idempotency-Key": idem}),
            json={"text": args.message},
        ) as resp:
            resp.raise_for_status()
            event_name = "message"
            for line in resp.iter_lines():
                if line.startswith("event:"):
                    event_name = line[6:].strip()
                elif line.startswith("data:"):
                    payload = json.loads(line[5:].strip())
                    if event_name == "delta":
                        print(payload["text"], end="", flush=True)
                    elif event_name == "tool_start":
                        print(f"\n[tool: {payload['tool_name']}]", file=sys.stderr)
                    elif event_name == "proposal":
                        print(
                            f"\n[PROPOSAL {payload['proposal']['proposal_id']} hash={payload['proposal']['content_hash']}]",
                            file=sys.stderr,
                        )
                    elif event_name == "done":
                        print(
                            f"\n\n[done request_id={payload['request_id']} trace_id={payload['trace_id']} "
                            f"ttft_ms={payload['metrics'].get('ttft_ms')} total_ms={payload['metrics'].get('total_duration_ms')}]",
                            file=sys.stderr,
                        )
                    elif event_name == "error":
                        print(f"\n[ERROR {payload['error_code']}: {payload['message']}]", file=sys.stderr)
        print()


def cmd_confirm(args: argparse.Namespace) -> None:
    base = args.app_url.rstrip("/")
    idem = args.idempotency_key or f"confirm-{args.proposal_id}"
    with httpx.Client(timeout=30.0) as client:
        r = client.post(
            f"{base}/v1/proposals/{args.proposal_id}/confirm",
            headers=headers(args.user, args.namespace, {"Idempotency-Key": idem}),
            json={"content_hash": args.content_hash} if args.content_hash else {},
        )
        print(json.dumps({"status_code": r.status_code, "body": r.json()}, ensure_ascii=False, indent=2))


def cmd_memory(args: argparse.Namespace) -> None:
    base = args.app_url.rstrip("/")
    with httpx.Client(timeout=30.0) as client:
        if args.mem_action == "list":
            r = client.get(f"{base}/v1/memory", headers=headers(args.user, args.namespace))
        elif args.mem_action == "set":
            r = client.post(
                f"{base}/v1/memory",
                headers=headers(args.user, args.namespace),
                json={"memory_key": args.key, "value": args.value},
            )
        elif args.mem_action == "delete":
            r = client.delete(
                f"{base}/v1/memory/{args.key}",
                headers=headers(args.user, args.namespace),
            )
        else:
            raise ValueError(args.mem_action)
        print(json.dumps({"status_code": r.status_code, "body": r.json()}, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="NimbusDesk Support Agent CLI")
    parser.add_argument("--app-url", default="http://localhost:8080")
    parser.add_argument("--user", default="alice", choices=["alice", "anton", "olga", "boris"])
    parser.add_argument("--namespace", default="default")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_chat = sub.add_parser("chat")
    p_chat.add_argument("message")
    p_chat.add_argument("--conversation-id", default=None)
    p_chat.add_argument("--idempotency-key", default=None)
    p_chat.set_defaults(func=cmd_chat)

    p_conf = sub.add_parser("confirm")
    p_conf.add_argument("proposal_id")
    p_conf.add_argument("--idempotency-key", default=None)
    p_conf.add_argument("--content-hash", default=None)
    p_conf.set_defaults(func=cmd_confirm)

    p_mem = sub.add_parser("memory")
    p_mem.add_argument("mem_action", choices=["list", "set", "delete"])
    p_mem.add_argument("--key", default=None)
    p_mem.add_argument("--value", default=None)
    p_mem.set_defaults(func=cmd_memory)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
