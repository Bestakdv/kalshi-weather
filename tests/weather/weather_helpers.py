from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

from kweather.http import HttpClient

FIXTURES = Path(__file__).parent / "fixtures"


def load_json(name: str) -> Any:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def load_text(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


class FakeHttp:
    """Stands in for HttpClient: returns canned bodies and records each request."""

    def __init__(self, body: Any) -> None:
        self.body = body
        self.calls: list[tuple[str, dict[str, str | int | float]]] = []

    def _record(self, url: str, params: Mapping[str, str | int | float] | None) -> None:
        self.calls.append((url, dict(params or {})))

    def get_json(self, url: str, params: Mapping[str, str | int | float] | None = None) -> Any:
        self._record(url, params)
        return self.body

    def get_text(self, url: str, params: Mapping[str, str | int | float] | None = None) -> str:
        self._record(url, params)
        return cast(str, self.body)

    def as_client(self) -> HttpClient:
        return cast(HttpClient, self)
