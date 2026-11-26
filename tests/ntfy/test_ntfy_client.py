from __future__ import annotations

import io
import json
import re
from pathlib import Path
from typing import Any

import pytest
import requests

from kweather.ntfy import NtfyClient, SendResult

TOPIC = "secret-topic-XyZ123"
ROOT = "https://ntfy.sh/"


class FakeResponse:
    def __init__(self, status: int, body: str = '{"id": "abc"}') -> None:
        self.status_code = status
        self.text = body
        self.content = body.encode()

    def json(self) -> Any:
        return json.loads(self.text)


class FakeSession:
    def __init__(self, *outcomes: FakeResponse | Exception) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def post(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"url": url, **kwargs})
        o = self.outcomes.pop(0)
        if isinstance(o, Exception):
            raise o
        return o

    def payload(self, i: int = 0) -> dict[str, Any]:
        result: dict[str, Any] = json.loads(self.calls[i]["data"].decode("utf-8"))
        return result


def make(*outcomes: FakeResponse | Exception) -> tuple[NtfyClient, FakeSession, list[float], Any]:
    sess = FakeSession(*outcomes)
    sleeps: list[float] = []
    out = io.StringIO()
    client = NtfyClient(
        session=sess,  # type: ignore[arg-type]
        sleep=sleeps.append,
        out=out,
        retry_delay_s=1.5,
    )
    return client, sess, sleeps, out


def assert_no_topic(*things: object) -> None:
    for t in things:
        assert TOPIC not in str(t)
        assert TOPIC not in repr(t)


def test_success_parses_id_and_posts_to_root() -> None:
    c, s, sleeps, _ = make(FakeResponse(200))
    r = c.send(TOPIC, "T", "M")
    assert r == SendResult(ok=True, status=200, message_id="abc", error=None, dry_run=False)
    assert s.calls[0]["url"] == ROOT
    assert s.payload()["topic"] == TOPIC
    assert sleeps == []


def test_custom_base_url_exact() -> None:
    sess = FakeSession(FakeResponse(200))
    c = NtfyClient("https://example.org/", session=sess)  # type: ignore[arg-type]
    c.send(TOPIC, "T", "M")
    assert sess.calls[0]["url"] == "https://example.org/"


def test_503_then_200_retries_once() -> None:
    c, s, sleeps, _ = make(FakeResponse(503, "x"), FakeResponse(200))
    r = c.send(TOPIC, "T", "M")
    assert r.ok and r.message_id == "abc"
    assert len(s.calls) == 2
    assert sleeps == [1.5]


def test_503_twice_fails_without_raising() -> None:
    c, s, sleeps, _ = make(FakeResponse(503, "x"), FakeResponse(503, "x"))
    r = c.send(TOPIC, "T", "M")
    assert not r.ok and r.error and r.status == 503
    assert len(s.calls) == 2 and sleeps == [1.5]
    assert_no_topic(r, r.error)


def test_timeout_twice_fails() -> None:
    c, s, sleeps, _ = make(requests.Timeout(TOPIC), requests.Timeout(TOPIC))
    r = c.send(TOPIC, "T", "M")
    assert not r.ok and r.error and r.status is None
    assert len(s.calls) == 2 and sleeps == [1.5]
    assert_no_topic(r, r.error)


def test_connection_error_then_ok() -> None:
    c, _, sleeps, _ = make(requests.ConnectionError(f"https://ntfy.sh/{TOPIC}"), FakeResponse(200))
    assert c.send(TOPIC, "T", "M").ok
    assert sleeps == [1.5]


@pytest.mark.parametrize("status", [400, 429, 404])
def test_4xx_no_retry(status: int) -> None:
    c, s, sleeps, _ = make(FakeResponse(status, f"bad {TOPIC}"))
    r = c.send(TOPIC, "T", "M")
    assert not r.ok and r.status == status and r.error
    assert len(s.calls) == 1 and sleeps == []
    assert_no_topic(r, r.error)


def test_long_ascii_message_truncated() -> None:
    c, s, _, _ = make(FakeResponse(200))
    c.send(TOPIC, "T", "a" * 5000)
    sent = s.payload()["message"]
    assert len(sent.encode("utf-8")) <= 4096
    assert sent.endswith("…")


def test_multibyte_message_truncated_on_char_boundary() -> None:
    c, s, _, _ = make(FakeResponse(200))
    c.send(TOPIC, "T", "°" * 3000)
    raw = s.calls[0]["data"]
    sent = json.loads(raw.decode("utf-8"))["message"]
    assert len(sent.encode("utf-8")) <= 4096
    assert sent.endswith("…")
    assert set(sent[:-1]) == {"°"}


def test_multibyte_odd_offset_truncated() -> None:
    c, s, _, _ = make(FakeResponse(200))
    c.send(TOPIC, "T", "a" + "°" * 3000)
    sent = s.payload()["message"]
    assert len(sent.encode("utf-8")) <= 4096
    assert sent.endswith("…")


def test_exact_limit_unchanged() -> None:
    c, s, _, _ = make(FakeResponse(200))
    msg = "b" * 4096
    c.send(TOPIC, "T", msg)
    assert s.payload()["message"] == msg


def test_title_truncated_at_1024() -> None:
    c, s, _, _ = make(FakeResponse(200))
    c.send(TOPIC, "°" * 1000, "M")
    t = s.payload()["title"]
    assert len(t.encode("utf-8")) <= 1024
    assert t.endswith("…")


def test_utf8_roundtrip_and_header() -> None:
    c, s, _, _ = make(FakeResponse(200))
    c.send(TOPIC, "High 75° · NYC", "Temp 75° · ok")
    p = s.payload()
    assert p["title"] == "High 75° · NYC"
    assert p["message"] == "Temp 75° · ok"
    assert "°".encode() in s.calls[0]["data"]
    assert s.calls[0]["headers"]["Content-Type"] == "application/json; charset=utf-8"


def test_optional_keys_omitted() -> None:
    c, s, _, _ = make(FakeResponse(200))
    c.send(TOPIC, "T", "M")
    p = s.payload()
    assert "tags" not in p and "click" not in p
    assert p["priority"] == 3


def test_optional_keys_included() -> None:
    c, s, _, _ = make(FakeResponse(200))
    c.send(TOPIC, "T", "M", priority=5, tags=["a", "b"], click="https://kalshi.com/x")
    p = s.payload()
    assert p["tags"] == ["a", "b"] and p["click"] == "https://kalshi.com/x" and p["priority"] == 5


def test_non_json_success_body() -> None:
    c, _, _, _ = make(FakeResponse(200, "not json"))
    r = c.send(TOPIC, "T", "M")
    assert r.ok and r.message_id is None


def test_json_without_id() -> None:
    c, _, _, _ = make(FakeResponse(200, "{}"))
    r = c.send(TOPIC, "T", "M")
    assert r.ok and r.message_id is None


def test_topic_none_is_dry_run() -> None:
    c, s, _, out = make()
    r = c.send(None, "My Title", "My message", tags=["x"], click="https://k.com/a")
    assert r == SendResult(ok=True, status=None, message_id=None, error=None, dry_run=True)
    assert s.calls == []
    text = out.getvalue()
    assert "My Title" in text and "My message" in text and "https://k.com/a" in text


def test_dry_run_hides_topic() -> None:
    c, s, _, out = make()
    r = c.send(TOPIC, "My Title", "My message", dry_run=True)
    assert r.dry_run and r.ok and s.calls == []
    assert TOPIC not in out.getvalue()
    assert "My Title" in out.getvalue()


def test_dry_run_default_stdout(capsys: pytest.CaptureFixture[str]) -> None:
    NtfyClient().send(None, "Hello", "World")
    assert "Hello" in capsys.readouterr().out


@pytest.mark.parametrize("topic", ["", "has space", "a/b", "x" * 65, "ünï"])
def test_bad_topic_rejected(topic: str) -> None:
    c, s, _, _ = make()
    with pytest.raises(ValueError) as ei:
        c.send(topic, "T", "M")
    if topic:
        assert topic not in str(ei.value)
    assert s.calls == []


@pytest.mark.parametrize("priority", [0, 6, True, "3", 3.0])
def test_bad_priority(priority: Any) -> None:
    c, s, _, _ = make()
    with pytest.raises(ValueError) as ei:
        c.send(TOPIC, "T", "M", priority=priority)
    assert_no_topic(ei.value)
    assert s.calls == []


def test_bad_click() -> None:
    c, _, _, _ = make()
    with pytest.raises(ValueError) as ei:
        c.send(TOPIC, "T", "M", click="http://x")
    assert_no_topic(ei.value)


def test_tags_too_large() -> None:
    c, _, _, _ = make()
    with pytest.raises(ValueError) as ei:
        c.send(TOPIC, "T", "M", tags=["t" * 200] * 3)
    assert_no_topic(ei.value)


def test_validation_applies_in_dry_run() -> None:
    c, _, _, _ = make()
    with pytest.raises(ValueError):
        c.send(None, "T", "M", priority=9)


def test_repr_of_client_has_no_topic() -> None:
    c, _, _, _ = make(FakeResponse(200))
    c.send(TOPIC, "T", "M")
    assert_no_topic(c)


def test_no_kweather_imports_outside_ntfy() -> None:
    root = Path(__file__).resolve().parents[2] / "src" / "kweather" / "ntfy"
    files = list(root.glob("*.py"))
    assert files
    pat = re.compile(r"^\s*(from|import)\s+kweather\b(?!\.ntfy)", re.M)
    for f in files:
        assert not pat.search(f.read_text(encoding="utf-8")), f
