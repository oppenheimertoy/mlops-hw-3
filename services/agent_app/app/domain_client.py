"""HTTP-клиент для автономного сервиса предметной области NimbusDesk."""
from __future__ import annotations

import asyncio
from typing import Any

import httpx

from .config import Identity


class DomainAPIError(RuntimeError):
    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


class DomainAPIClient:
    def __init__(
        self,
        *,
        base_url: str,
        timeout_sec: float = 5.0,
        max_read_retries: int = 2,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec
        self.max_read_retries = max_read_retries

    def _headers(self, identity: Identity, namespace: str, extra: dict[str, str] | None = None) -> dict[str, str]:
        h = {
            "X-Caller-User-Id": identity.user_id,
            "X-Caller-Tenant-Id": identity.tenant_id,
            "X-Caller-Role": identity.role,
            "X-Test-Namespace": namespace,
        }
        if extra:
            h.update(extra)
        return h

    async def check_health(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                r = await client.get(f"{self.base_url}/health")
                return r.status_code == 200
        except Exception:
            return False

    async def _get_with_retry(
        self,
        path: str,
        *,
        headers: dict[str, str],
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(self.max_read_retries + 1):
            try:
                async with httpx.AsyncClient(timeout=self.timeout_sec) as client:
                    resp = await client.get(f"{self.base_url}{path}", headers=headers, params=params)
                if resp.status_code == 200:
                    return resp.json()
                if resp.status_code in (400, 401, 403, 404, 422):
                    detail = resp.json().get("detail", resp.text) if resp.content else resp.text
                    code = "access_denied" if resp.status_code == 403 else "not_found" if resp.status_code == 404 else "invalid_request"
                    raise DomainAPIError(resp.status_code, code, str(detail))
                # Временная ошибка 5xx: выполняем повторную попытку
                last_exc = DomainAPIError(resp.status_code, "domain_api_5xx", resp.text)
            except DomainAPIError as exc:
                if exc.status_code < 500:
                    raise
                last_exc = exc
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = DomainAPIError(503, "domain_api_transport_error", str(exc))
            if attempt < self.max_read_retries:
                await asyncio.sleep(0.2 * (2**attempt))
        assert last_exc is not None
        raise last_exc

    async def get_account(self, *, identity: Identity, namespace: str) -> dict[str, Any]:
        return await self._get_with_retry(
            f"/v1/accounts/{identity.tenant_id}",
            headers=self._headers(identity, namespace),
        )

    async def get_service_status(
        self,
        *,
        identity: Identity,
        namespace: str,
        service_id: str,
        region: str,
    ) -> dict[str, Any]:
        return await self._get_with_retry(
            f"/v1/services/{service_id}/status",
            headers=self._headers(identity, namespace),
            params={"region": region},
        )

    async def get_ticket(
        self,
        *,
        identity: Identity,
        namespace: str,
        ticket_id: str,
    ) -> dict[str, Any]:
        return await self._get_with_retry(
            f"/v1/tickets/{ticket_id}",
            headers=self._headers(identity, namespace),
        )

    async def create_ticket(
        self,
        *,
        identity: Identity,
        namespace: str,
        idempotency_key: str,
        service_id: str,
        subject: str,
        description: str,
        priority: str,
    ) -> dict[str, Any]:
        headers = self._headers(
            identity,
            namespace,
            extra={"Idempotency-Key": idempotency_key},
        )
        payload = {
            "service_id": service_id,
            "subject": subject,
            "description": description,
            "priority": priority,
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout_sec) as client:
                resp = await client.post(
                    f"{self.base_url}/v1/tickets",
                    headers=headers,
                    json=payload,
                )
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise DomainAPIError(
                502,
                "lost_write_response",
                f"Write response lost or transport error (safe to retry with same Idempotency-Key): {exc}",
            ) from exc

        if resp.status_code in (200, 201):
            return resp.json()
        detail = resp.json().get("detail", resp.text) if resp.content else resp.text
        if resp.status_code == 409:
            raise DomainAPIError(409, "idempotency_key_conflict", str(detail))
        if resp.status_code < 500:
            raise DomainAPIError(resp.status_code, "invalid_request", str(detail))
        raise DomainAPIError(resp.status_code, "domain_api_5xx", str(detail))
