"""Minimal ntfy client: JSON publish, dry-run, safe truncation, no secret leakage."""

from __future__ import annotations

import json
import re
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, TextIO

import requests

MAX_MESSAGE_BYTES = 4096
MAX_TITLE_BYTES = 1024
MAX_TAGS_BYTES = 512
_TOPIC_RE = re.compile(r"^[-_A-Za-z0-9]{1,64}$")
_ELLIPSIS = "…"


@dataclass(frozen=True)
class SendResult:
    ok: bool
    status: int | None
    message_id: str | None
    error: str | None
    dry_run: bool


def _truncate(text: str, max_bytes: int) -> str:
    """Cut to at most max_bytes UTF-8 bytes on a character boundary, ending in an ellipsis."""
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    budget = max_bytes - len(_ELLIPSIS.encode("utf-8"))
    cut = raw[:budget].decode("utf-8", errors="ignore")
    return cut + _ELLIPSIS


class NtfyClient:
    def __init__(
        self,
        base_url: str = "https://ntfy.sh/",
        *,
        timeout_s: float = 10.0,
        retry_delay_s: float = 2.0,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
        out: TextIO | None = None,
    ) -> None:
        self._base_url = base_url
        self._timeout_s = timeout_s
        self._retry_delay_s = retry_delay_s
        self._session = session if session is not None else requests.Session()
        self._sleep = sleep
        self._out = out

    def send(
        self,
        topic: str | None,
        title: str,
        message: str,
        *,
        priority: int = 3,
        tags: Sequence[str] = (),
        click: str | None = None,
        dry_run: bool = False,
    ) -> SendResult:
        if topic is not None and not _TOPIC_RE.match(topic):
            raise ValueError("invalid ntfy topic (must match [-_A-Za-z0-9]{1,64})")
        if isinstance(priority, bool) or not isinstance(priority, int) or not 1 <= priority <= 5:
            raise ValueError("priority must be an int in 1..5")
        if click is not None and not click.startswith("https://"):
            raise ValueError("click must start with https://")
        tag_list = list(tags)
        if sum(len(t.encode("utf-8")) for t in tag_list) > MAX_TAGS_BYTES:
            raise ValueError(f"tags exceed {MAX_TAGS_BYTES} bytes")

        title = _truncate(title, MAX_TITLE_BYTES)
        message = _truncate(message, MAX_MESSAGE_BYTES)

        if dry_run or topic is None:
            self._print_dry_run(title, message, priority, tag_list, click)
            return SendResult(ok=True, status=None, message_id=None, error=None, dry_run=True)

        payload: dict[str, Any] = {
            "topic": topic,
            "title": title,
            "message": message,
            "priority": priority,
        }
        if tag_list:
            payload["tags"] = tag_list
        if click is not None:
            payload["click"] = click
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        return self._post_with_retry(body)

    def _print_dry_run(
        self, title: str, message: str, priority: int, tags: list[str], click: str | None
    ) -> None:
        out = self._out if self._out is not None else sys.stdout
        lines = [
            "--- ntfy (dry run, not sent) ---",
            f"title:    {title}",
            f"priority: {priority}",
            f"tags:     {', '.join(tags)}",
            f"click:    {click or ''}",
            "message:",
            message,
            "--------------------------------",
        ]
        out.write("\n".join(lines) + "\n")

    def _post_with_retry(self, body: bytes) -> SendResult:
        last = SendResult(ok=False, status=None, message_id=None, error="not sent", dry_run=False)
        for attempt in range(2):
            if attempt:
                self._sleep(self._retry_delay_s)
            try:
                resp = self._session.post(
                    self._base_url,
                    data=body,
                    headers={"Content-Type": "application/json; charset=utf-8"},
                    timeout=self._timeout_s,
                )
            except (requests.Timeout, requests.ConnectionError) as exc:
                # Message text can embed the URL; report only the exception type.
                last = SendResult(False, None, None, f"{type(exc).__name__}", False)
                continue
            except requests.RequestException as exc:
                return SendResult(False, None, None, f"{type(exc).__name__}", False)
            status = resp.status_code
            if 200 <= status < 300:
                return SendResult(True, status, self._parse_id(resp), None, False)
            last = SendResult(False, status, None, f"HTTP {status}", False)
            if status < 500:
                return last
        return last

    @staticmethod
    def _parse_id(resp: requests.Response) -> str | None:
        try:
            data = resp.json()
        except ValueError:
            return None
        if isinstance(data, dict):
            mid = data.get("id")
            if isinstance(mid, str):
                return mid
        return None
