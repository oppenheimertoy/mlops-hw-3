SHELL := /bin/bash
COMPOSE := docker compose -p nimbusdesk-hw3 -f docker-compose.yml
COMPOSE_TEST := docker compose -p nimbusdesk-hw3 -f docker-compose.yml -f docker-compose.test.yml
CONFIG ?= baseline
CONCURRENCY ?= 4
ATTEMPTS ?= 1
REQUESTS ?= 10
APP_URL ?= http://localhost:8080
DOMAIN_URL ?= http://localhost:8081
PHOENIX_URL ?= http://localhost:6006

.PHONY: up down clean health seed test eval load release-check switch-config

up:
	AGENT_CONFIG=$(CONFIG) $(COMPOSE) up -d --build postgres qdrant phoenix domain-api app
	@python3 scripts/health.py --wait --app-url $(APP_URL) --domain-url $(DOMAIN_URL) --phoenix-url $(PHOENIX_URL)

switch-config:
	AGENT_CONFIG=$(CONFIG) $(COMPOSE) up -d --no-deps --force-recreate app
	@python3 scripts/health.py --wait --app-url $(APP_URL) --domain-url $(DOMAIN_URL) --phoenix-url $(PHOENIX_URL)

health:
	@python3 scripts/health.py --app-url $(APP_URL) --domain-url $(DOMAIN_URL) --phoenix-url $(PHOENIX_URL)

seed:
	@python3 tools/validate_data.py
	@python3 scripts/seed.py --app-url $(APP_URL) --domain-url $(DOMAIN_URL)

test:
	$(COMPOSE_TEST) --profile test up -d --build postgres qdrant domain-api app-mock
	@python3 scripts/health.py --wait --app-url http://localhost:18080 --domain-url $(DOMAIN_URL) --skip-phoenix
	@python3 scripts/seed.py --app-url http://localhost:18080 --domain-url $(DOMAIN_URL)
	$(COMPOSE_TEST) exec -T app-mock pytest -v /app/tests

eval:
	AGENT_CONFIG=$(CONFIG) $(COMPOSE) up -d --no-deps --force-recreate app
	@python3 scripts/health.py --wait --app-url $(APP_URL) --domain-url $(DOMAIN_URL) --phoenix-url $(PHOENIX_URL)
	@python3 scripts/seed.py --app-url $(APP_URL) --domain-url $(DOMAIN_URL)
	$(COMPOSE) exec -T app python /app/eval/run_eval.py --config $(CONFIG) --attempts $(ATTEMPTS) --app-url http://127.0.0.1:8080 --domain-url http://domain-api:8081

load:
	AGENT_CONFIG=$(CONFIG) $(COMPOSE) up -d --no-deps --force-recreate app
	@python3 scripts/health.py --wait --app-url $(APP_URL) --domain-url $(DOMAIN_URL) --phoenix-url $(PHOENIX_URL)
	@python3 scripts/seed.py --app-url $(APP_URL) --domain-url $(DOMAIN_URL)
	$(COMPOSE) exec -T app python /app/eval/run_load.py --config $(CONFIG) --concurrency $(CONCURRENCY) --requests $(REQUESTS) --app-url http://127.0.0.1:8080 --domain-url http://domain-api:8081

release-check: test
	@echo "Pre-release offline checks passed."

down:
	$(COMPOSE_TEST) --profile test --profile vllm stop

clean:
	$(COMPOSE_TEST) --profile test --profile vllm down -v --remove-orphans
