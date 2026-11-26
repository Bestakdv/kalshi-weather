"""Polite shared HTTP GET helper: timeouts, retries, per-host delay, UTF-8, optional cache."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import tempfile
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlparse

import requests

import kweather

_BACKOFF_BASE_S = 1.0
_RETRY_AFTER_CAP_S = 60.0
_BODY_SNIPPET_CHARS = 200


def default_user_agent() -> str:
    return f"kalshi-weather/{kweather.__version__}"


class HttpError(RuntimeError):
    """Raised for any failed fetch; the message always names the URL."""


class HttpClient:
    def __init__(
        self,
        user_agent: str,
        *,
        min_delay_s: float = 0.25,
        timeout_s: float = 20.0,
        max_retries: int = 3,
        cache_dir: Path | None = None,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._user_agent = user_agent
        self._min_delay_s = min_delay_s
        self._timeout_s = timeout_s
        self._max_retries = max_retries
        self._cache_dir = cache_dir
        self._session = session if session is not None else requests.Session()
        self._sleep = sleep
        self._clock = clock
        self._last_request: dict[str, float] = {}

    def get_bytes(self, url: str, params: Mapping[str, str | int | float] | None = None) -> bytes:
        full_url = _full_url(url, params)
        cache_path = self._cache_path(full_url)
        if cache_path is not None and cache_path.is_file():
            return cache_path.read_bytes()

        content = self._fetch(url, params, full_url)
        if cache_path is not None:
            self._write_cache(cache_path, content)
        return content

    def get_text(self, url: str, params: Mapping[str, str | int | float] | None = None) -> str:
        data = self.get_bytes(url, params)
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HttpError(
                f"Response from {_full_url(url, params)} is not valid UTF-8: {exc}"
            ) from exc

    def get_json(self, url: str, params: Mapping[str, str | int | float] | None = None) -> Any:
        text = self.get_text(url, params)
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise HttpError(
                f"Response from {_full_url(url, params)} is not valid JSON: {exc}"
            ) from exc

    def _fetch(
        self, url: str, params: Mapping[str, str | int | float] | None, full_url: str
    ) -> bytes:
        host = urlparse(url).netloc
        last_cause = "unknown"
        for attempt in range(self._max_retries + 1):
            self._wait_for_host(host)
            retry_after: float | None = None
            try:
                response = self._session.get(
                    url,
                    params=dict(params) if params else None,
                    headers={"User-Agent": self._user_agent},
                    timeout=self._timeout_s,
                )
            except (requests.Timeout, requests.ConnectionError) as exc:
                last_cause = f"{type(exc).__name__}: {exc}"
            else:
                status = response.status_code
                if status == 429 or status >= 500:
                    last_cause = f"HTTP {status}"
                    retry_after = _parse_retry_after(response.headers.get("Retry-After"))
                elif status >= 400:
                    snippet = response.content[:_BODY_SNIPPET_CHARS].decode("utf-8", "replace")
                    raise HttpError(f"HTTP {status} for {full_url}: {snippet}")
                else:
                    if not response.content:
                        raise HttpError(f"Empty response body from {full_url}")
                    return bytes(response.content)

            if attempt < self._max_retries:
                self._sleep(
                    retry_after if retry_after is not None else _BACKOFF_BASE_S * 2**attempt
                )
        raise HttpError(
            f"Giving up on {full_url} after {self._max_retries + 1} attempts: {last_cause}"
        )

    def _wait_for_host(self, host: str) -> None:
        last = self._last_request.get(host)
        if last is not None:
            remaining = self._min_delay_s - (self._clock() - last)
            if remaining > 0:
                self._sleep(remaining)
        self._last_request[host] = self._clock()

    def _cache_path(self, full_url: str) -> Path | None:
        if self._cache_dir is None:
            return None
        key = hashlib.sha256(full_url.encode("utf-8")).hexdigest()
        return self._cache_dir / f"{key}.bin"

    def _write_cache(self, path: Path, content: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(content)
            os.replace(tmp_name, path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)
            raise


def _full_url(url: str, params: Mapping[str, str | int | float] | None) -> str:
    if not params:
        return url
    query = urlencode(sorted((k, str(v)) for k, v in params.items()))
    sep = "&" if "?" in url else "?"
    return f"{url}{sep}{query}"


def _parse_retry_after(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        seconds = float(value.strip())
    except ValueError:
        return None
    if seconds < 0 or seconds != seconds:
        return None
    return min(seconds, _RETRY_AFTER_CAP_S)
