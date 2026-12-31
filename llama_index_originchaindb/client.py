"""Sync and async HTTP client for OriginChainDB v1 endpoints."""

from __future__ import annotations

import asyncio
import ipaddress
import json
import os
import time
import uuid
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal
from urllib.parse import quote, urlsplit

import httpx

URL_ENV = "OC_URL"
TOKEN_ENV = "OC_TOKEN"

DEFAULT_TIMEOUT_S = 60.0
DEFAULT_MAX_RETRIES = 2
RETRYABLE_STATUSES = frozenset({429, 502, 503, 504})
VectorMetric = Literal["cosine", "dot", "l2", "manhattan"]


class OriginChainDBError(Exception):
    """Error raised when an OriginChainDB request or configuration check fails."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: str | None = None,
        request_id: str | None = None,
        body: Any = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.request_id = request_id
        self.body = body


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _validate_url(url: str | None, *, allow_insecure_http: bool = False) -> str:
    if not isinstance(url, str) or not url:
        raise OriginChainDBError(
            f"Missing OriginChainDB database URL: pass url= or set {URL_ENV}."
        )
    if any(ord(ch) <= 32 or ord(ch) == 127 for ch in url):
        raise OriginChainDBError("OriginChainDB URL must not contain whitespace or control bytes.")
    if "?" in url or "#" in url:
        raise OriginChainDBError("OriginChainDB URL must not contain a query string or fragment.")
    parts = urlsplit(url)
    if "@" in parts.netloc:
        raise OriginChainDBError(
            f"OriginChainDB URL must not embed credentials; pass token= or set {TOKEN_ENV}."
        )
    scheme = parts.scheme.lower()
    host = parts.hostname
    if scheme not in {"https", "http"} or not host:
        raise OriginChainDBError("OriginChainDB URL must start with https:// (or loopback http://).")
    if scheme == "http" and not allow_insecure_http and not _is_loopback(host):
        raise OriginChainDBError(
            "OriginChainDB requires https:// for non-loopback hosts "
            "(pass allow_insecure_http=True only for local testing)."
        )
    return url.rstrip("/")


def _validate_token(token: str | None) -> str:
    if not isinstance(token, str) or not token:
        raise OriginChainDBError(
            f"Missing OriginChainDB access token: pass token= or set {TOKEN_ENV}."
        )
    if any(ord(ch) <= 32 or ord(ch) >= 127 for ch in token):
        raise OriginChainDBError(
            "OriginChainDB token must contain only visible ASCII characters without spaces."
        )
    return token


def _segment(value: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value in {".", ".."}
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in value)
    ):
        raise OriginChainDBError("Invalid OriginChainDB path segment name.")
    return quote(value, safe="")


def _parse_retry_after(response: httpx.Response, attempt: int) -> float:
    raw = response.headers.get("Retry-After")
    if raw is not None:
        try:
            return max(0.05, min(float(raw), 5.0))
        except ValueError:
            pass
    return min(0.1 * (2**attempt), 2.0)


def _raise_for_error(response: httpx.Response) -> None:
    if 200 <= response.status_code < 300:
        return
    request_id = response.headers.get("X-OC-Request-Id")
    body: Any = None
    code: str | None = None
    detail = f"OriginChainDB HTTP {response.status_code}"
    try:
        body = response.json()
        if isinstance(body, Mapping):
            code = (
                str(body["code"])
                if "code" in body
                else (str(body["error"]) if isinstance(body.get("error"), str) else None)
            )
            msg = body.get("message") or body.get("detail") or body.get("error")
            if isinstance(msg, str) and msg:
                detail = f"{detail}: {msg}"
            elif isinstance(msg, Mapping) and isinstance(msg.get("reason"), str):
                detail = f"{detail}: {msg['reason']}"
    except Exception:
        text = response.text.strip()
        body = text
        if text:
            detail = f"{detail}: {text[:300]}"
    raise OriginChainDBError(
        detail,
        status_code=response.status_code,
        code=code,
        request_id=request_id,
        body=body,
    )


class OriginChainDBClient:
    """Unified sync + async HTTP client for OriginChainDB.

    Connects to an OriginChainDB database via ``url`` (``OC_URL``) and ``token``
    (``OC_TOKEN``), authenticating with ``Authorization: Bearer <token>`` across
    HNSW vector search (``/vector/{collection}/*``), Elasticsearch-compatible
    BM25 search (``/es/{index}/*``), openCypher property graphs (``/cypher``),
    and SQL (``/sql``).
    """

    def __init__(
        self,
        url: str | None = None,
        token: str | None = None,
        *,
        api_key: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_S,
        max_retries: int = DEFAULT_MAX_RETRIES,
        allow_insecure_http: bool = False,
        es_prefix: str = "es",
        transport: httpx.BaseTransport | None = None,
        async_transport: httpx.AsyncBaseTransport | None = None,
        user_agent: str = "llama-index-originchaindb/0.1.0",
    ) -> None:
        resolved_url = url if url is not None else os.environ.get(URL_ENV)
        resolved_token = token if token is not None else (api_key or os.environ.get(TOKEN_ENV))
        self.url = _validate_url(resolved_url, allow_insecure_http=allow_insecure_http)
        self.token = _validate_token(resolved_token)
        self.api_key = api_key
        self.timeout = float(timeout)
        self.max_retries = max(0, int(max_retries))
        self.es_prefix = es_prefix.strip("/") or "es"
        self._transport = transport
        self._async_transport = async_transport
        self._headers: dict[str, str] = {
            "Authorization": f"Bearer {self.token}",
            "User-Agent": user_agent,
        }
        if api_key:
            self._headers["X-API-Key"] = api_key
        self._sync_client: httpx.Client | None = None
        self._async_client: httpx.AsyncClient | None = None

    @classmethod
    def from_env(cls, **kwargs: Any) -> OriginChainDBClient:
        """Construct an :class:`OriginChainDBClient` from ``OC_URL`` and ``OC_TOKEN``."""
        return cls(
            url=os.environ.get(URL_ENV),
            token=os.environ.get(TOKEN_ENV),
            **kwargs,
        )

    def _get_sync_client(self) -> httpx.Client:
        if self._sync_client is None or self._sync_client.is_closed:
            self._sync_client = httpx.Client(
                base_url=self.url,
                headers=self._headers,
                timeout=self.timeout,
                follow_redirects=False,
                transport=self._transport,
            )
        return self._sync_client

    def _get_async_client(self) -> httpx.AsyncClient:
        if self._async_client is None or self._async_client.is_closed:
            self._async_client = httpx.AsyncClient(
                base_url=self.url,
                headers=self._headers,
                timeout=self.timeout,
                follow_redirects=False,
                transport=self._async_transport,
            )
        return self._async_client

    def close(self) -> None:
        if self._sync_client is not None and not self._sync_client.is_closed:
            self._sync_client.close()

    async def aclose(self) -> None:
        if self._async_client is not None and not self._async_client.is_closed:
            await self._async_client.aclose()

    def _endpoint(self, path: str) -> str:
        return f"{self.url}/{path.lstrip('/')}"

    def request(
        self,
        method: str,
        path: str,
        *,
        json_body: Any = None,
        content: bytes | None = None,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        retry_safe: bool = False,
        allow_404: bool = False,
    ) -> httpx.Response:
        client = self._get_sync_client()
        req_headers = dict(headers) if headers else {}
        if (
            method.upper() in {"POST", "PUT", "PATCH", "DELETE"}
            and "Idempotency-Key" not in req_headers
        ):
            req_headers["Idempotency-Key"] = uuid.uuid4().hex
        attempts = self.max_retries + 1 if (retry_safe or method.upper() == "GET") else 1
        url = self._endpoint(path)

        for attempt in range(attempts):
            try:
                response = client.request(
                    method.upper(),
                    url,
                    json=json_body,
                    content=content,
                    params=params,
                    headers=req_headers,
                )
            except httpx.TransportError as exc:
                if attempt + 1 < attempts:
                    time.sleep(min(0.1 * (2**attempt), 2.0))
                    continue
                raise OriginChainDBError(f"OriginChainDB transport error: {exc}") from exc

            if allow_404 and response.status_code == 404:
                return response
            if response.status_code in RETRYABLE_STATUSES and attempt + 1 < attempts:
                time.sleep(_parse_retry_after(response, attempt))
                continue
            _raise_for_error(response)
            return response

        raise OriginChainDBError("OriginChainDB request exhausted retry budget.")

    async def arequest(
        self,
        method: str,
        path: str,
        *,
        json_body: Any = None,
        content: bytes | None = None,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        retry_safe: bool = False,
        allow_404: bool = False,
    ) -> httpx.Response:
        client = self._get_async_client()
        req_headers = dict(headers) if headers else {}
        if (
            method.upper() in {"POST", "PUT", "PATCH", "DELETE"}
            and "Idempotency-Key" not in req_headers
        ):
            req_headers["Idempotency-Key"] = uuid.uuid4().hex
        attempts = self.max_retries + 1 if (retry_safe or method.upper() == "GET") else 1
        url = self._endpoint(path)

        for attempt in range(attempts):
            try:
                response = await client.request(
                    method.upper(),
                    url,
                    json=json_body,
                    content=content,
                    params=params,
                    headers=req_headers,
                )
            except httpx.TransportError as exc:
                if attempt + 1 < attempts:
                    await asyncio.sleep(min(0.1 * (2**attempt), 2.0))
                    continue
                raise OriginChainDBError(f"OriginChainDB transport error: {exc}") from exc

            if allow_404 and response.status_code == 404:
                return response
            if response.status_code in RETRYABLE_STATUSES and attempt + 1 < attempts:
                await asyncio.sleep(_parse_retry_after(response, attempt))
                continue
            _raise_for_error(response)
            return response

        raise OriginChainDBError("OriginChainDB request exhausted retry budget.")

    # ── Schemas & Vectors ─────────────────────────────────────────────

    def list_schemas(self) -> list[str]:
        data = self.request("GET", "schemas", retry_safe=True).json()
        return [str(s) for s in data] if isinstance(data, list) else []

    async def alist_schemas(self) -> list[str]:
        resp = await self.arequest("GET", "schemas", retry_safe=True)
        data = resp.json()
        return [str(s) for s in data] if isinstance(data, list) else []

    def get_vector_ids(self, collection: str) -> list[str]:
        resp = self.request(
            "GET",
            f"vector/{_segment(collection)}/ids",
            retry_safe=True,
            allow_404=True,
        )
        if resp.status_code == 404:
            return []
        data = resp.json()
        if isinstance(data, list):
            return [str(i) for i in data]
        if isinstance(data, Mapping) and isinstance(data.get("ids"), list):
            return [str(i) for i in data["ids"]]
        return []

    async def aget_vector_ids(self, collection: str) -> list[str]:
        resp = await self.arequest(
            "GET",
            f"vector/{_segment(collection)}/ids",
            retry_safe=True,
            allow_404=True,
        )
        if resp.status_code == 404:
            return []
        data = resp.json()
        if isinstance(data, list):
            return [str(i) for i in data]
        if isinstance(data, Mapping) and isinstance(data.get("ids"), list):
            return [str(i) for i in data["ids"]]
        return []

    @staticmethod
    def _prepare_bulk_vectors(
        vectors: Iterable[Mapping[str, Any]],
        *,
        metric: VectorMetric = "cosine",
    ) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        expected_dim: int | None = None
        for entry in vectors:
            vec_id = str(entry["id"])
            emb = [float(x) for x in entry["embedding"]]
            if not emb:
                raise OriginChainDBError("Vector embedding must not be empty.")
            if expected_dim is None:
                expected_dim = len(emb)
            elif len(emb) != expected_dim:
                raise OriginChainDBError(
                    f"Vector dimension mismatch: expected {expected_dim}, got {len(emb)}."
                )
            item: dict[str, Any] = {"id": vec_id, "embedding": emb}
            if entry.get("metadata") is not None:
                item["metadata"] = dict(entry["metadata"])
            items.append(item)
        if not items or expected_dim is None:
            return []
        return [
            {
                "vectors": items[start : start + 1000],
                "dim": expected_dim,
                "metric": metric,
            }
            for start in range(0, len(items), 1000)
        ]

    def vector_put_bulk(
        self,
        collection: str,
        vectors: Iterable[Mapping[str, Any]],
        *,
        metric: VectorMetric = "cosine",
    ) -> int:
        batches = self._prepare_bulk_vectors(vectors, metric=metric)
        total = 0
        target = f"vector/{_segment(collection)}/put_bulk"
        for batch in batches:
            idem = uuid.uuid4().hex
            for attempt in range(self.max_retries + 1):
                try:
                    resp = self.request(
                        "POST",
                        target,
                        json_body=batch,
                        headers={"Idempotency-Key": idem},
                    )
                    payload = resp.json()
                    total += int(payload.get("inserted", len(batch["vectors"])))
                    break
                except OriginChainDBError as err:
                    nothing_written = err.status_code == 429 or (
                        err.status_code == 409 and err.code == "vector_collection_changed"
                    )
                    if nothing_written and attempt < self.max_retries:
                        time.sleep(0.1 * (attempt + 1))
                        continue
                    raise
        return total

    async def avector_put_bulk(
        self,
        collection: str,
        vectors: Iterable[Mapping[str, Any]],
        *,
        metric: VectorMetric = "cosine",
    ) -> int:
        batches = self._prepare_bulk_vectors(vectors, metric=metric)
        total = 0
        target = f"vector/{_segment(collection)}/put_bulk"
        for batch in batches:
            idem = uuid.uuid4().hex
            for attempt in range(self.max_retries + 1):
                try:
                    resp = await self.arequest(
                        "POST",
                        target,
                        json_body=batch,
                        headers={"Idempotency-Key": idem},
                    )
                    payload = resp.json()
                    total += int(payload.get("inserted", len(batch["vectors"])))
                    break
                except OriginChainDBError as err:
                    nothing_written = err.status_code == 429 or (
                        err.status_code == 409 and err.code == "vector_collection_changed"
                    )
                    if nothing_written and attempt < self.max_retries:
                        await asyncio.sleep(0.1 * (attempt + 1))
                        continue
                    raise
        return total

    def vector_topk(
        self,
        collection: str,
        query: Sequence[float],
        *,
        k: int = 10,
        metric: VectorMetric = "cosine",
        eq_filter: Mapping[str, Any] | None = None,
        filter_expr: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        vec = [float(x) for x in query]
        body: dict[str, Any] = {
            "query": vec,
            "k": int(k),
            "dim": len(vec),
            "metric": metric,
        }
        if filter_expr is not None:
            body["filter_expr"] = dict(filter_expr)
        elif eq_filter is not None:
            body["filter"] = dict(eq_filter)
        data = self.request(
            "POST",
            f"vector/{_segment(collection)}/topk",
            json_body=body,
            retry_safe=True,
        ).json()
        return [dict(item) for item in data] if isinstance(data, list) else []

    async def avector_topk(
        self,
        collection: str,
        query: Sequence[float],
        *,
        k: int = 10,
        metric: VectorMetric = "cosine",
        eq_filter: Mapping[str, Any] | None = None,
        filter_expr: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        vec = [float(x) for x in query]
        body: dict[str, Any] = {
            "query": vec,
            "k": int(k),
            "dim": len(vec),
            "metric": metric,
        }
        if filter_expr is not None:
            body["filter_expr"] = dict(filter_expr)
        elif eq_filter is not None:
            body["filter"] = dict(eq_filter)
        resp = await self.arequest(
            "POST",
            f"vector/{_segment(collection)}/topk",
            json_body=body,
            retry_safe=True,
        )
        data = resp.json()
        return [dict(item) for item in data] if isinstance(data, list) else []

    def vector_delete_bulk(self, collection: str, ids: Sequence[str]) -> dict[str, Any]:
        if not ids:
            return {"deleted_count": 0, "missing_count": 0}
        deleted_total = 0
        missing_total = 0
        target = f"vector/{_segment(collection)}/delete-bulk"
        id_list = [str(i) for i in ids]
        for start in range(0, len(id_list), 10_000):
            chunk = id_list[start : start + 10_000]
            payload = self.request("POST", target, json_body={"ids": chunk}).json()
            if isinstance(payload, Mapping):
                deleted_total += int(payload.get("deleted_count", 0))
                missing_total += int(payload.get("missing_count", 0))
        return {"deleted_count": deleted_total, "missing_count": missing_total}

    async def avector_delete_bulk(self, collection: str, ids: Sequence[str]) -> dict[str, Any]:
        if not ids:
            return {"deleted_count": 0, "missing_count": 0}
        deleted_total = 0
        missing_total = 0
        target = f"vector/{_segment(collection)}/delete-bulk"
        id_list = [str(i) for i in ids]
        for start in range(0, len(id_list), 10_000):
            chunk = id_list[start : start + 10_000]
            resp = await self.arequest("POST", target, json_body={"ids": chunk})
            payload = resp.json()
            if isinstance(payload, Mapping):
                deleted_total += int(payload.get("deleted_count", 0))
                missing_total += int(payload.get("missing_count", 0))
        return {"deleted_count": deleted_total, "missing_count": missing_total}

    # ── Elasticsearch-compatible BM25 (/es/{index}/*) ─────────────────

    def _es_path(self, index: str, suffix: str = "") -> str:
        base = f"{self.es_prefix}/{_segment(index)}"
        return f"{base}/{suffix.lstrip('/')}" if suffix else base

    @staticmethod
    def _encode_es_bulk_ndjson(docs: Iterable[tuple[str, Mapping[str, Any]]]) -> bytes:
        lines: list[str] = []
        for doc_id, source in docs:
            lines.append(json.dumps({"index": {"_id": str(doc_id)}}, separators=(",", ":")))
            lines.append(json.dumps(dict(source), ensure_ascii=False, separators=(",", ":")))
        if not lines:
            return b""
        return ("\n".join(lines) + "\n").encode("utf-8")

    def es_bulk_index(
        self,
        index: str,
        docs: Iterable[tuple[str, Mapping[str, Any]]],
    ) -> dict[str, Any]:
        payload = self._encode_es_bulk_ndjson(docs)
        if not payload:
            return {"errors": False, "items": []}
        return self.request(
            "POST",
            self._es_path(index, "_bulk"),
            content=payload,
            headers={"Content-Type": "application/x-ndjson"},
        ).json()

    async def aes_bulk_index(
        self,
        index: str,
        docs: Iterable[tuple[str, Mapping[str, Any]]],
    ) -> dict[str, Any]:
        payload = self._encode_es_bulk_ndjson(docs)
        if not payload:
            return {"errors": False, "items": []}
        resp = await self.arequest(
            "POST",
            self._es_path(index, "_bulk"),
            content=payload,
            headers={"Content-Type": "application/x-ndjson"},
        )
        return resp.json()

    def es_delete_docs(self, index: str, ids: Sequence[str]) -> dict[str, Any]:
        if not ids:
            return {"errors": False, "items": []}
        lines = [
            json.dumps({"delete": {"_id": str(doc_id)}}, separators=(",", ":"))
            for doc_id in ids
        ]
        payload = ("\n".join(lines) + "\n").encode("utf-8")
        return self.request(
            "POST",
            self._es_path(index, "_bulk"),
            content=payload,
            headers={"Content-Type": "application/x-ndjson"},
        ).json()

    async def aes_delete_docs(self, index: str, ids: Sequence[str]) -> dict[str, Any]:
        if not ids:
            return {"errors": False, "items": []}
        lines = [
            json.dumps({"delete": {"_id": str(doc_id)}}, separators=(",", ":"))
            for doc_id in ids
        ]
        payload = ("\n".join(lines) + "\n").encode("utf-8")
        resp = await self.arequest(
            "POST",
            self._es_path(index, "_bulk"),
            content=payload,
            headers={"Content-Type": "application/x-ndjson"},
        )
        return resp.json()

    def es_delete_index(self, index: str) -> None:
        self.request("DELETE", self._es_path(index), allow_404=True)

    async def aes_delete_index(self, index: str) -> None:
        await self.arequest("DELETE", self._es_path(index), allow_404=True)

    def es_search(self, index: str, body: Mapping[str, Any]) -> dict[str, Any]:
        resp = self.request(
            "POST",
            self._es_path(index, "_search"),
            json_body=dict(body),
            retry_safe=True,
            allow_404=True,
        )
        if resp.status_code == 404:
            return {"hits": {"total": {"value": 0}, "hits": []}}
        return resp.json()

    async def aes_search(self, index: str, body: Mapping[str, Any]) -> dict[str, Any]:
        resp = await self.arequest(
            "POST",
            self._es_path(index, "_search"),
            json_body=dict(body),
            retry_safe=True,
            allow_404=True,
        )
        if resp.status_code == 404:
            return {"hits": {"total": {"value": 0}, "hits": []}}
        return resp.json()

    # ── openCypher (/cypher) ──────────────────────────────────────────

    def cypher(
        self,
        query: str,
        params: Mapping[str, Any] | None = None,
        *,
        default_schema: str | None = None,
        read_only: bool | None = None,
        retry_safe: bool = False,
    ) -> dict[str, Any]:
        if not isinstance(query, str) or not query.strip():
            raise OriginChainDBError("Cypher query must be a non-empty string.")
        body: dict[str, Any] = {"cypher": query}
        if params is not None:
            body["params"] = dict(params)
        if default_schema is not None:
            body["default_schema"] = default_schema
        if read_only is not None:
            body["read_only"] = bool(read_only)
        return self.request("POST", "cypher", json_body=body, retry_safe=retry_safe).json()

    async def acypher(
        self,
        query: str,
        params: Mapping[str, Any] | None = None,
        *,
        default_schema: str | None = None,
        read_only: bool | None = None,
        retry_safe: bool = False,
    ) -> dict[str, Any]:
        if not isinstance(query, str) or not query.strip():
            raise OriginChainDBError("Cypher query must be a non-empty string.")
        body: dict[str, Any] = {"cypher": query}
        if params is not None:
            body["params"] = dict(params)
        if default_schema is not None:
            body["default_schema"] = default_schema
        if read_only is not None:
            body["read_only"] = bool(read_only)
        resp = await self.arequest("POST", "cypher", json_body=body, retry_safe=retry_safe)
        return resp.json()
