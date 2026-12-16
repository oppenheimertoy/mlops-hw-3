"""Загрузка конфигурации, версионирование и отображение непрозрачных токенов в идентичности."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

_env_root = os.environ.get("APP_REPO_ROOT")
REPO_ROOT = Path(_env_root) if _env_root else Path(__file__).resolve().parents[3]
CONFIGS_DIR = Path(os.environ.get("CONFIGS_DIR", str(REPO_ROOT / "configs")))
DATA_DIR = Path(os.environ.get("DATA_DIR", str(REPO_ROOT / "data")))


@dataclass(frozen=True)
class Identity:
    user_id: str
    tenant_id: str
    role: str


@dataclass(frozen=True)
class AppSettings:
    agent_config_name: str
    config: dict[str, Any]
    prompts: dict[str, Any]
    llm_mode: str
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    postgres_dsn: str
    qdrant_url: str
    domain_api_url: str
    otel_endpoint: str
    embedding_backend: str
    token_map: dict[str, Identity]

    @property
    def config_version(self) -> str:
        return str(self.config["config_version"])

    @property
    def prompt_version(self) -> str:
        return str(self.prompts["prompt_version"])

    @property
    def tool_schema_version(self) -> str:
        return str(self.config["tool_schema_version"])

    @property
    def corpus_version(self) -> str:
        return str(self.config["corpus_version"])

    @property
    def index_version(self) -> str:
        return str(self.config["chunking"]["index_version"])

    def version_bundle(self) -> dict[str, str]:
        return {
            "agent_config_name": self.agent_config_name,
            "config_version": self.config_version,
            "prompt_version": self.prompt_version,
            "tool_schema_version": self.tool_schema_version,
            "corpus_version": self.corpus_version,
            "index_version": self.index_version,
            "retrieval_mode": str(self.config["retrieval"]["mode"]),
            "llm_mode": self.llm_mode,
            "llm_model": self.llm_model,
        }


def _build_token_map() -> dict[str, Identity]:
    # Непрозрачные токены читаются из переменных окружения (значения по умолчанию только для локальной разработки)
    tokens = {
        os.environ.get("TOKEN_ALICE", "tok_alice_aurora_user"): Identity(
            user_id="alice", tenant_id="aurora", role="user"
        ),
        os.environ.get("TOKEN_ANTON", "tok_anton_aurora_user"): Identity(
            user_id="anton", tenant_id="aurora", role="user"
        ),
        os.environ.get("TOKEN_OLGA", "tok_olga_aurora_operator"): Identity(
            user_id="olga", tenant_id="aurora", role="operator"
        ),
        os.environ.get("TOKEN_BORIS", "tok_boris_borealis_user"): Identity(
            user_id="boris", tenant_id="borealis", role="user"
        ),
    }
    return {k: v for k, v in tokens.items() if k}


def load_settings(config_name: str | None = None) -> AppSettings:
    name = config_name or os.environ.get("AGENT_CONFIG", "baseline")
    cfg_path = CONFIGS_DIR / f"{name}.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Agent config file not found: {cfg_path}")
    prompts_path = CONFIGS_DIR / "prompts.yaml"
    if not prompts_path.exists():
        raise FileNotFoundError(f"Prompts file not found: {prompts_path}")

    config = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    prompts = yaml.safe_load(prompts_path.read_text(encoding="utf-8"))

    pg_user = os.environ.get("POSTGRES_USER", "nimbus")
    pg_pass = os.environ.get("POSTGRES_PASSWORD", "nimbus_dev_pass")
    pg_db = os.environ.get("POSTGRES_DB", "nimbusdesk")
    pg_host = os.environ.get("POSTGRES_HOST", "postgres")
    pg_port = os.environ.get("POSTGRES_PORT_INTERNAL", "5432")
    default_dsn = f"postgresql://{pg_user}:{pg_pass}@{pg_host}:{pg_port}/{pg_db}"

    return AppSettings(
        agent_config_name=name,
        config=config,
        prompts=prompts,
        llm_mode=os.environ.get("LLM_MODE", "openai_compatible"),
        llm_base_url=os.environ.get("LLM_BASE_URL", "http://host.docker.internal:8000/v1").rstrip("/"),
        llm_api_key=os.environ.get("LLM_API_KEY", ""),
        llm_model=os.environ.get("LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct"),
        postgres_dsn=os.environ.get("POSTGRES_DSN", default_dsn),
        qdrant_url=os.environ.get("QDRANT_URL", "http://qdrant:6333").rstrip("/"),
        domain_api_url=os.environ.get("DOMAIN_API_URL", "http://domain-api:8081").rstrip("/"),
        otel_endpoint=os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "http://phoenix:6006/v1/traces"),
        embedding_backend=os.environ.get("EMBEDDING_BACKEND", "fastembed"),
        token_map=_build_token_map(),
    )
