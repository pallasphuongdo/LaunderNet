"""Asynchronous Etherscan (API V2, free tier) client.

Responsibilities
----------------
* rate limiting (token bucket, default 2.8 req/s < free-tier 3 req/s)
* bounded concurrency (semaphore)
* retry with exponential backoff + jitter for HTTP 429/5xx, timeouts and
  Etherscan "Max rate limit reached" / "Query Timeout" answers
* strict response validation (never returns an unvalidated payload)
* persistent on-disk response cache keyed by request parameters (API key
  excluded), so that resumed or repeated crawls never repeat a request
* request statistics for the crawl report

Etherscan is the ONLY blockchain data source used by LaunderNet.
"""
from __future__ import annotations

import asyncio
import gzip
import hashlib
import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from ..utils.logging import get_logger

log = get_logger("etherscan")


class EtherscanError(RuntimeError):
    """A request that could not be answered (after retries)."""


class FatalAPIError(EtherscanError):
    """Non-retryable problem (invalid API key, unsupported endpoint, PRO-only endpoint)."""


class RetryableError(EtherscanError):
    """Transient problem; the request should be retried."""


class WindowTooLargeError(EtherscanError):
    """page * offset exceeded Etherscan's 10,000-record result window."""


class DailyBudgetExceeded(EtherscanError):
    """The configured daily request budget has been used up."""


EMPTY_MESSAGES = ("no transactions found", "no records found", "no token transfers found", "no internal transactions found")


def validate_payload(params: dict[str, Any], payload: Any) -> Any:
    """Validate a decoded Etherscan JSON payload and return its `result`.

    Raises RetryableError / FatalAPIError / WindowTooLargeError as appropriate.
    Valid empty answers ("No transactions found") return [] so that the caller
    can distinguish "verified empty" from "failed".
    """
    if not isinstance(payload, dict):
        raise RetryableError(f"Non-object JSON payload: {str(payload)[:120]}")

    module = params.get("module")
    # ---- JSON-RPC proxy module -------------------------------------------------
    if module == "proxy":
        if "error" in payload:
            err = payload["error"]
            msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
            if "rate limit" in msg.lower():
                raise RetryableError(msg)
            if "revert" in msg.lower():
                return None  # valid answer: the contract call reverted (e.g. a token without decimals())
            raise RetryableError(f"proxy error: {msg}")
        if payload.get("status") == "0":  # proxy rate-limit answers come in REST shape
            msg = f"{payload.get('message')} {payload.get('result')}"
            if "rate limit" in msg.lower() or "timeout" in msg.lower():
                raise RetryableError(msg)
            if "invalid api key" in msg.lower() or "missing/invalid api key" in msg.lower():
                raise FatalAPIError(msg)
            raise RetryableError(msg)
        if "result" not in payload:
            raise RetryableError("proxy payload without result")
        result = payload["result"]
        if isinstance(result, str) and "rate limit" in result.lower():
            raise RetryableError(result)
        return result

    # ---- REST style modules (account, block, contract, ...) ---------------------
    status = str(payload.get("status", ""))
    message = str(payload.get("message", ""))
    result = payload.get("result")
    if status == "1":
        if result is None:
            raise RetryableError("status=1 but result missing")
        return result
    if status == "0":
        text = f"{message} {result if isinstance(result, str) else ''}".lower()
        if any(m in text for m in EMPTY_MESSAGES) and (result in ([], None, "") or isinstance(result, list)):
            return []
        if "result window is too large" in text:
            raise WindowTooLargeError(text)
        if "rate limit" in text or "timeout" in text or "too many" in text or "busy" in text:
            raise RetryableError(text)
        if "invalid api key" in text or "missing/invalid api key" in text:
            raise FatalAPIError("Invalid or missing Etherscan API key")
        if "pro" in text and "endpoint" in text:
            raise FatalAPIError(f"PRO-only endpoint requested: {text}")
        if "deprecated" in text:
            raise FatalAPIError(text)
        raise RetryableError(f"NOTOK: {text}")
    raise RetryableError(f"Unexpected payload shape: {str(payload)[:200]}")


class RateLimiter:
    """Simple async token bucket: at most `rate` acquisitions per second."""

    def __init__(self, rate: float, clock=time.monotonic):
        self.interval = 1.0 / max(rate, 1e-6)
        self.clock = clock
        self._next = 0.0
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            now = self.clock()
            wait = self._next - now
            if wait > 0:
                await asyncio.sleep(wait)
                now = self.clock()
            self._next = max(now, self._next) + self.interval


class ResponseCache:
    """gzip-JSON files under data/cache/etherscan/<aa>/<sha256>.json.gz."""

    def __init__(self, root: Path | None):
        self.root = root
        if root:
            root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(params: dict[str, Any]) -> str:
        clean = {k: str(v) for k, v in params.items() if k.lower() != "apikey"}
        blob = json.dumps(clean, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()

    def _path(self, key: str) -> Path:
        assert self.root is not None
        return self.root / key[:2] / f"{key}.json.gz"

    def get(self, params: dict[str, Any]) -> Any | None:
        if not self.root:
            return None
        p = self._path(self.key(params))
        if not p.exists():
            return None
        try:
            with gzip.open(p, "rt", encoding="utf-8") as fh:
                return json.load(fh)["result"]
        except Exception:  # corrupt cache entry -> refetch
            p.unlink(missing_ok=True)
            return None

    def put(self, params: dict[str, Any], result: Any) -> None:
        if not self.root:
            return
        k = self.key(params)
        p = self._path(k)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        clean = {kk: vv for kk, vv in params.items() if kk.lower() != "apikey"}
        with gzip.open(tmp, "wt", encoding="utf-8") as fh:
            json.dump({"params": clean, "fetched_at": int(time.time()), "result": result}, fh)
        tmp.replace(p)


@dataclass
class ClientStats:
    requests_sent: int = 0
    cache_hits: int = 0
    retried_requests: int = 0
    retry_attempts: int = 0
    failed_requests: int = 0
    http_errors: int = 0
    failures: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "requests_sent": self.requests_sent,
            "cache_hits": self.cache_hits,
            "retried_requests": self.retried_requests,
            "retry_attempts": self.retry_attempts,
            "failed_requests": self.failed_requests,
            "http_errors": self.http_errors,
        }


class EtherscanClient:
    """Async client.  Use as `async with EtherscanClient(...) as c: await c.call({...})`."""

    def __init__(
        self,
        api_key: str | None,
        base_url: str = "https://api.etherscan.io/v2/api",
        chain_id: int = 1,
        requests_per_second: float = 2.8,
        max_concurrency: int = 3,
        timeout_seconds: float = 30.0,
        max_retries: int = 6,
        backoff_base_seconds: float = 1.0,
        backoff_max_seconds: float = 60.0,
        daily_request_budget: int = 100_000,
        cache_dir: Path | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep=asyncio.sleep,
    ):
        self.api_key = api_key or ""
        self.base_url = base_url
        self.chain_id = chain_id
        self.limiter = RateLimiter(requests_per_second)
        self.sem = asyncio.Semaphore(max(1, max_concurrency))
        self.timeout = timeout_seconds
        self.max_retries = max_retries
        self.backoff_base = backoff_base_seconds
        self.backoff_max = backoff_max_seconds
        self.budget = daily_request_budget
        self.cache = ResponseCache(cache_dir)
        self.transport = transport
        self.sleep = sleep
        self.stats = ClientStats()
        self._client: httpx.AsyncClient | None = None
        self.on_request = None  # optional callback(params, from_cache: bool)

    @classmethod
    def from_config(cls, cfg: dict[str, Any], api_key: str | None, cache_dir: Path | None, **kw) -> "EtherscanClient":
        e = cfg.get("etherscan", cfg)
        return cls(
            api_key=api_key,
            base_url=e.get("base_url", "https://api.etherscan.io/v2/api"),
            chain_id=int(e.get("chain_id", 1)),
            requests_per_second=float(e.get("requests_per_second", 2.8)),
            max_concurrency=int(e.get("max_concurrency", 3)),
            timeout_seconds=float(e.get("timeout_seconds", 30)),
            max_retries=int(e.get("max_retries", 6)),
            backoff_base_seconds=float(e.get("backoff_base_seconds", 1.0)),
            backoff_max_seconds=float(e.get("backoff_max_seconds", 60.0)),
            daily_request_budget=int(e.get("daily_request_budget", 100_000)),
            cache_dir=cache_dir,
            **kw,
        )

    async def __aenter__(self) -> "EtherscanClient":
        self._client = httpx.AsyncClient(timeout=self.timeout, transport=self.transport)
        return self

    async def __aexit__(self, *exc) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _full_params(self, params: dict[str, Any]) -> dict[str, Any]:
        full = {"chainid": self.chain_id, **params}
        return {k: v for k, v in full.items() if v is not None}

    async def call(self, params: dict[str, Any], use_cache: bool = True) -> Any:
        """Perform one validated API call (or serve it from the cache)."""
        full = self._full_params(params)
        if use_cache:
            cached = self.cache.get(full)
            if cached is not None:
                self.stats.cache_hits += 1
                if self.on_request:
                    self.on_request(full, True)
                return cached
        if not self.api_key:
            raise FatalAPIError("ETHERSCAN_API_KEY is not set (see .env.example)")
        if self.stats.requests_sent >= self.budget:
            raise DailyBudgetExceeded(f"daily request budget {self.budget} reached")

        attempt = 0
        retried = False
        last_err: Exception | None = None
        while attempt <= self.max_retries:
            try:
                async with self.sem:
                    await self.limiter.acquire()
                    self.stats.requests_sent += 1
                    assert self._client is not None, "use `async with EtherscanClient(...)`"
                    resp = await self._client.get(self.base_url, params={**full, "apikey": self.api_key})
                if resp.status_code == 429 or resp.status_code >= 500:
                    self.stats.http_errors += 1
                    raise RetryableError(f"HTTP {resp.status_code}")
                if resp.status_code != 200:
                    self.stats.http_errors += 1
                    raise FatalAPIError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                try:
                    payload = resp.json()
                except ValueError as exc:
                    raise RetryableError(f"invalid JSON: {exc}") from exc
                result = validate_payload(full, payload)
                if use_cache:
                    self.cache.put(full, result)
                if self.on_request:
                    self.on_request(full, False)
                return result
            except (RetryableError, httpx.TimeoutException, httpx.TransportError) as exc:
                last_err = exc
                attempt += 1
                self.stats.retry_attempts += 1
                if not retried:
                    self.stats.retried_requests += 1
                    retried = True
                if attempt > self.max_retries:
                    break
                delay = min(self.backoff_max, self.backoff_base * (2 ** (attempt - 1))) * (0.75 + 0.5 * random.random())
                log.debug("retry %d for %s in %.1fs (%s)", attempt, _short(full), delay, exc)
                await self.sleep(delay)
            except (FatalAPIError, WindowTooLargeError):
                self.stats.failed_requests += 1
                self.stats.failures.append({"params": _short(full), "error": "fatal"})
                raise
        self.stats.failed_requests += 1
        self.stats.failures.append({"params": _short(full), "error": str(last_err)})
        raise EtherscanError(f"request failed after {self.max_retries} retries: {last_err}")

    # ------------------------------------------------------------------ helpers
    async def account_list(self, action: str, address: str | None = None, txhash: str | None = None,
                           startblock: int | None = None, endblock: int | None = None,
                           page: int = 1, offset: int = 10000, sort: str = "asc") -> list[dict]:
        params: dict[str, Any] = {"module": "account", "action": action}
        if address:
            params.update({"address": address, "startblock": startblock, "endblock": endblock,
                           "page": page, "offset": offset, "sort": sort})
        if txhash:
            params["txhash"] = txhash
        res = await self.call(params)
        if not isinstance(res, list):
            raise EtherscanError(f"{action}: expected list, got {type(res).__name__}")
        return res

    async def block_by_time(self, timestamp: int, closest: str = "before") -> int:
        res = await self.call({"module": "block", "action": "getblocknobytime", "timestamp": int(timestamp), "closest": closest})
        return int(res)

    async def latest_block(self) -> int:
        res = await self.call({"module": "proxy", "action": "eth_blockNumber"}, use_cache=False)
        return int(res, 16)

    async def receipt(self, txhash: str) -> dict | None:
        return await self.call({"module": "proxy", "action": "eth_getTransactionReceipt", "txhash": txhash})

    async def get_code(self, address: str) -> str:
        return await self.call({"module": "proxy", "action": "eth_getCode", "address": address, "tag": "latest"})

    async def eth_call(self, to: str, data: str) -> str:
        return await self.call({"module": "proxy", "action": "eth_call", "to": to, "data": data, "tag": "latest"})

    async def source_code(self, address: str) -> list[dict]:
        return await self.call({"module": "contract", "action": "getsourcecode", "address": address})


def _short(params: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in params.items() if k in ("module", "action", "address", "txhash", "startblock", "endblock", "offset")}
