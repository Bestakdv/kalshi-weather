"""Tests for kweather.http. No network: a fake session replays scripted responses."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import requests

from kweather.http import HttpClient, HttpError, default_user_agent

URL = "https://example.com/data"


class FakeResponse:
    def __init__(
        self, status_code: int = 200, content: bytes = b"ok", headers: dict[str, str] | None = None
    ) -> None:
        self.status_code = status_code
        self.content = content
        self.headers = headers or {}


class FakeSession:
    def __init__(self, script: list[FakeResponse | Exception]) -> None:
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"url": url, **kwargs})
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class FakeTime:
    """Fake clock; sleeping advances the clock unless auto_advance is False."""

    def __init__(self, auto_advance: bool = True) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []
        self.auto_advance = auto_advance

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        if self.auto_advance:
            self.now += seconds


def make(
    script: list[FakeResponse | Exception],
    *,
    ft: FakeTime | None = None,
    **kwargs: Any,
) -> tuple[HttpClient, FakeSession, FakeTime]:
    ft = ft or FakeTime()
    session = FakeSession(script)
    client = HttpClient(
        "test-agent",
        session=session,  # type: ignore[arg-type]
        sleep=ft.sleep,
        clock=ft.clock,
        **kwargs,
    )
    return client, session, ft


def test_default_user_agent() -> None:
    assert default_user_agent().startswith("kalshi-weather/")


def test_request_carries_user_agent_and_timeout() -> None:
    client, session, _ = make([FakeResponse()], timeout_s=7.5)
    client.get_bytes(URL, {"a": 1})
    call = session.calls[0]
    assert call["timeout"] == 7.5
    assert call["headers"]["User-Agent"] == "test-agent"


def test_429_then_200_sleeps_backoff() -> None:
    client, _, ft = make([FakeResponse(429), FakeResponse(200, b"body")])
    assert client.get_bytes(URL) == b"body"
    assert ft.sleeps == [1]


def test_retry_after_numeric_used() -> None:
    client, _, ft = make([FakeResponse(429, headers={"Retry-After": "3"}), FakeResponse()])
    client.get_bytes(URL)
    assert ft.sleeps == [3]


def test_retry_after_capped_at_60() -> None:
    client, _, ft = make([FakeResponse(429, headers={"Retry-After": "120"}), FakeResponse()])
    client.get_bytes(URL)
    assert ft.sleeps == [60]


def test_retry_after_non_numeric_falls_back_to_backoff() -> None:
    bad = FakeResponse(503, headers={"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"})
    client, _, ft = make([bad, FakeResponse()])
    client.get_bytes(URL)
    assert ft.sleeps == [1]


def test_5xx_then_success_backoff_1_2_4() -> None:
    script = [FakeResponse(500), FakeResponse(502), FakeResponse(503), FakeResponse(200, b"x")]
    client, session, ft = make(script)
    assert client.get_bytes(URL) == b"x"
    assert ft.sleeps == [1, 2, 4]
    assert len(session.calls) == 4


def test_retries_exhausted_raises_naming_url() -> None:
    client, session, _ = make([FakeResponse(503)] * 4, max_retries=3)
    with pytest.raises(HttpError, match=r"example\.com/data\?q=1") as exc:
        client.get_bytes(URL, {"q": 1})
    assert "503" in str(exc.value)
    assert len(session.calls) == 4


def test_timeout_then_success() -> None:
    client, _, ft = make([requests.Timeout("slow"), FakeResponse(200, b"ok")])
    assert client.get_bytes(URL) == b"ok"
    assert ft.sleeps == [1]


def test_connection_error_exhausted() -> None:
    client, session, _ = make([requests.ConnectionError("down")] * 4)
    with pytest.raises(HttpError, match="down") as exc:
        client.get_bytes(URL)
    assert URL in str(exc.value)
    assert len(session.calls) == 4


@pytest.mark.parametrize("status", [404, 400])
def test_other_4xx_fails_immediately(status: int) -> None:
    client, session, ft = make([FakeResponse(status, b"nope " * 100)])
    with pytest.raises(HttpError) as exc:
        client.get_bytes(URL)
    assert str(status) in str(exc.value)
    assert URL in str(exc.value)
    assert len(session.calls) == 1
    assert ft.sleeps == []


def test_4xx_body_truncated_to_200_chars() -> None:
    client, _, _ = make([FakeResponse(404, b"a" * 500)])
    with pytest.raises(HttpError) as exc:
        client.get_bytes(URL)
    assert "a" * 200 in str(exc.value)
    assert "a" * 201 not in str(exc.value)


def test_empty_body_raises() -> None:
    client, _, _ = make([FakeResponse(200, b"")])
    with pytest.raises(HttpError, match="Empty response body"):
        client.get_bytes(URL)


def test_invalid_utf8_raises() -> None:
    client, _, _ = make([FakeResponse(200, b"\xff\xfe\xfa")])
    with pytest.raises(HttpError, match="UTF-8"):
        client.get_text(URL)


def test_get_json_invalid_raises() -> None:
    client, _, _ = make([FakeResponse(200, b"not json")])
    with pytest.raises(HttpError, match="JSON"):
        client.get_json(URL)


def test_get_json_ok() -> None:
    client, _, _ = make([FakeResponse(200, '{"t": "65°"}'.encode())])
    assert client.get_json(URL) == {"t": "65°"}


def test_get_text_decodes_utf8_despite_content_type() -> None:
    resp = FakeResponse(200, "65° or above".encode(), {"Content-Type": "text/plain"})
    client, _, _ = make([resp])
    assert client.get_text(URL) == "65° or above"


def test_same_host_delay_applied() -> None:
    ft = FakeTime(auto_advance=False)
    client, _, _ = make([FakeResponse(), FakeResponse()], ft=ft, min_delay_s=0.25)
    client.get_bytes(URL)
    client.get_bytes(URL + "2")
    assert ft.sleeps == [pytest.approx(0.25)]


def test_no_delay_when_clock_advanced() -> None:
    ft = FakeTime(auto_advance=False)
    client, _, _ = make([FakeResponse(), FakeResponse()], ft=ft, min_delay_s=0.25)
    client.get_bytes(URL)
    ft.now += 0.3
    client.get_bytes(URL + "2")
    assert ft.sleeps == []


def test_different_hosts_do_not_wait() -> None:
    ft = FakeTime(auto_advance=False)
    client, _, _ = make([FakeResponse(), FakeResponse()], ft=ft, min_delay_s=0.25)
    client.get_bytes("https://a.example.com/x")
    client.get_bytes("https://b.example.com/x")
    assert ft.sleeps == []


def test_cache_hit_skips_network_and_ignores_param_order(tmp_path: Path) -> None:
    cache = tmp_path / "nested" / "cache"
    client, session, ft = make([FakeResponse(200, b"payload")], cache_dir=cache)
    assert client.get_bytes(URL, {"a": "1", "b": "2"}) == b"payload"
    files = list(cache.glob("*.bin"))
    assert len(files) == 1
    assert files[0].read_bytes() == b"payload"
    assert list(cache.glob("*.tmp")) == []
    ft.sleeps.clear()
    assert client.get_bytes(URL, {"b": "2", "a": "1"}) == b"payload"
    assert len(session.calls) == 1
    assert ft.sleeps == []


def test_failed_responses_not_cached(tmp_path: Path) -> None:
    script = [FakeResponse(404, b"x"), FakeResponse(200, b"")]
    client, _, _ = make(script, cache_dir=tmp_path)
    with pytest.raises(HttpError):
        client.get_bytes(URL)
    with pytest.raises(HttpError):
        client.get_bytes(URL)
    assert list(tmp_path.iterdir()) == []
