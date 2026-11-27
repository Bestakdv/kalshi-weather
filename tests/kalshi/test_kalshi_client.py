import json
import re
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
import requests

from kweather.kalshi_client.client import (
    KalshiAPIError,
    KalshiClient,
    KalshiNotFound,
)

FIX = Path(__file__).parent / "fixtures"
PRIMARY = "https://primary.test/trade-api/v2"
FALLBACK = "https://fallback.test/trade-api/v2"
CUTOFF = datetime(2026, 9, 27, tzinfo=UTC)


def fx(name: str) -> bytes:
    return (FIX / name).read_bytes()


class Resp:
    def __init__(
        self,
        status: int = 200,
        content: bytes = b"{}",
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status
        self.content = content
        self.headers = headers or {}

    @property
    def text(self) -> str:  # decoding trap: the client must not use this
        return self.content.decode("latin-1")

    def json(self) -> Any:
        raise AssertionError("client must not use response.json()")


def ok(name: str) -> Resp:
    return Resp(200, fx(name), {"Content-Type": "text/plain"})


class FakeSession:
    def __init__(self, handler: Any) -> None:
        self.handler = handler
        self.calls: list[dict[str, Any]] = []

    def get(self, url: str, **kw: Any) -> Resp:
        self.calls.append({"url": url, **kw})
        r = self.handler(url, kw.get("params") or {})
        if isinstance(r, Exception):
            raise r
        assert isinstance(r, Resp)
        return r

    @property
    def urls(self) -> list[str]:
        return [c["url"] for c in self.calls]


class Clock:
    def __init__(self) -> None:
        self.t = 0.0
        self.sleeps: list[float] = []

    def now(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.t += s


def make(
    handler: Any, *, fallback: str | None = None, **kw: Any
) -> tuple[KalshiClient, FakeSession, Clock]:
    sess = FakeSession(handler)
    clk = Clock()
    c = KalshiClient(PRIMARY, fallback, session=sess, sleep=clk.sleep, clock=clk.now, **kw)
    return c, sess, clk


def seq(*items: Any) -> Any:
    it = iter(items)
    return lambda url, params: next(it)


# ---------- basics ----------


def test_get_series() -> None:
    c, sess, _ = make(lambda u, p: ok("series_kxhighny.json"))
    s = c.get_series("KXHIGHNY")
    assert s.fee_type == "quadratic"
    assert sess.urls == [f"{PRIMARY}/series/KXHIGHNY"]


def test_list_series_category_param() -> None:
    c, sess, _ = make(lambda u, p: ok("series_list.json"))
    out = c.list_series("Climate and Weather")
    assert len(out) >= 1
    assert sess.calls[0]["params"]["category"] == "Climate and Weather"
    c.list_series()
    assert "category" not in sess.calls[1]["params"]


def test_degree_sign_survives_misleading_header() -> None:
    body = json.dumps(json.loads(fx("market_live.json")), ensure_ascii=False)
    resp = Resp(200, body.encode("utf-8"), {"Content-Type": "text/plain"})
    c, _, _ = make(lambda u, p: resp)
    m = c.get_market("KXHIGHNY-26NOV27-B63.5")
    assert m.yes_sub_title == "63° to 64°"
    assert "Â" not in m.yes_sub_title


def test_get_orderbook_depth_param() -> None:
    c, sess, _ = make(lambda u, p: ok("orderbook.json"))
    book = c.get_orderbook("MKT1")
    assert book.ticker == "MKT1"
    assert sess.urls == [f"{PRIMARY}/markets/MKT1/orderbook"]
    assert "depth" not in sess.calls[0]["params"]
    c.get_orderbook("MKT1", depth=5)
    assert sess.calls[1]["params"]["depth"] == 5


# ---------- list_markets ----------


def _paged(url: str, params: dict[str, Any]) -> Resp:
    pages = {"": "markets_page1.json", "c1": "markets_page2.json", "c2": "markets_page3.json"}
    return ok(pages[params.get("cursor", "")])


def test_list_markets_three_pages_dedupes_and_sends_limit() -> None:
    c, sess, _ = make(_paged)
    out = c.list_markets(series_ticker="KXHIGHNY", status="open", event_ticker="E")
    assert [m.ticker for m in out] == ["A", "B", "C", "D"]
    assert len(sess.calls) == 3
    for call in sess.calls:
        assert call["params"]["limit"] == 1000
        assert call["params"]["series_ticker"] == "KXHIGHNY"
        assert call["params"]["status"] == "open"
        assert call["params"]["event_ticker"] == "E"
    assert "cursor" not in sess.calls[0]["params"]
    assert sess.calls[1]["params"]["cursor"] == "c1"


@pytest.mark.parametrize("cursor", ["", None, "__missing__"])
def test_list_markets_cursor_variants_stop(cursor: Any) -> None:
    page = json.loads(fx("markets_page.json"))
    if cursor == "__missing__":
        page.pop("cursor")
    else:
        page["cursor"] = cursor
    c, sess, _ = make(lambda u, p: Resp(200, json.dumps(page).encode()))
    out = c.list_markets()
    assert len(out) == 3
    assert len(sess.calls) == 1


def test_list_markets_does_not_loop_on_repeated_cursor() -> None:
    page = json.loads(fx("markets_page1.json"))
    page["cursor"] = "same"
    c, sess, _ = make(lambda u, p: Resp(200, json.dumps(page).encode()))
    c.list_markets()
    assert len(sess.calls) == 2


# ---------- get_market ----------


def test_get_market_live() -> None:
    c, sess, _ = make(lambda u, p: ok("market_live.json"))
    m = c.get_market("KXHIGHNY-26NOV27-B63.5")
    assert m.ticker == "KXHIGHNY-26NOV27-B63.5"
    assert sess.urls == [f"{PRIMARY}/markets/KXHIGHNY-26NOV27-B63.5"]


def test_get_market_404_falls_back_to_historical() -> None:
    def h(url: str, params: dict[str, Any]) -> Resp:
        if "/historical/" in url:
            return ok("market_historical.json")
        return Resp(404, b'{"error":{"code":"not_found"}}')

    c, sess, clk = make(h)
    m = c.get_market("KXHIGHNY-25JAN15-B31.5")
    assert m.result == "yes"
    assert sess.urls == [
        f"{PRIMARY}/markets/KXHIGHNY-25JAN15-B31.5",
        f"{PRIMARY}/historical/markets/KXHIGHNY-25JAN15-B31.5",
    ]
    assert clk.sleeps == [0.25]  # pacing only, no backoff


def test_get_market_404_both_raises_not_found() -> None:
    c, _, _ = make(lambda u, p: Resp(404, b"{}"))
    with pytest.raises(KalshiNotFound):
        c.get_market("NOPE")


# ---------- retries and errors ----------


def test_429_then_200_backoff() -> None:
    c, sess, clk = make(seq(Resp(429, b"slow"), ok("series_kxhighny.json")))
    assert c.get_series("KXHIGHNY").ticker == "KXHIGHNY"
    assert clk.sleeps == [1.0]
    assert len(sess.calls) == 2


def test_429_retry_after_honored_and_capped() -> None:
    c, _, clk = make(seq(Resp(429, b"", {"Retry-After": "7"}), ok("series_kxhighny.json")))
    c.get_series("KXHIGHNY")
    assert clk.sleeps == [7.0]
    c2, _, clk2 = make(seq(Resp(429, b"", {"Retry-After": "999"}), ok("series_kxhighny.json")))
    c2.get_series("KXHIGHNY")
    assert clk2.sleeps == [60.0]
    c3, _, clk3 = make(seq(Resp(429, b"", {"Retry-After": "soon"}), ok("series_kxhighny.json")))
    c3.get_series("KXHIGHNY")
    assert clk3.sleeps == [1.0]


def test_backoff_doubles() -> None:
    c, sess, clk = make(seq(Resp(500), Resp(502), Resp(503), ok("series_kxhighny.json")))
    c.get_series("KXHIGHNY")
    assert clk.sleeps == [1.0, 2.0, 4.0]
    assert len(sess.calls) == 4


def test_503_x4_primary_then_fallback_ok() -> None:
    def h(url: str, params: dict[str, Any]) -> Resp:
        if url.startswith(PRIMARY):
            return Resp(503, b"down")
        return ok("series_kxhighny.json")

    c, sess, _ = make(h, fallback=FALLBACK)
    assert c.get_series("KXHIGHNY").ticker == "KXHIGHNY"
    assert sess.urls[:4] == [f"{PRIMARY}/series/KXHIGHNY"] * 4
    assert sess.urls[4] == f"{FALLBACK}/series/KXHIGHNY"
    assert len(sess.calls) == 5


def test_everything_down_raises_naming_url() -> None:
    c, sess, _ = make(lambda u, p: Resp(503, b"down"), fallback=FALLBACK)
    with pytest.raises(KalshiAPIError) as ei:
        c.get_series("KXHIGHNY")
    assert FALLBACK in str(ei.value)
    assert ei.value.status == 503
    assert len(sess.calls) == 8


def test_no_fallback_configured_raises_after_retries() -> None:
    c, sess, _ = make(lambda u, p: Resp(500, b"x"))
    with pytest.raises(KalshiAPIError, match=re.escape(PRIMARY)):
        c.get_series("KXHIGHNY")
    assert len(sess.calls) == 4


def test_timeout_and_connection_error_retried_then_fallback() -> None:
    def h(url: str, params: dict[str, Any]) -> Any:
        if url.startswith(PRIMARY):
            return requests.Timeout("t") if len(sess.calls) % 2 else requests.ConnectionError("c")
        return ok("series_kxhighny.json")

    c, sess, _ = make(h, fallback=FALLBACK)
    assert c.get_series("KXHIGHNY").ticker == "KXHIGHNY"
    assert len(sess.calls) == 5


def test_timeout_everywhere_raises() -> None:
    c, _, _ = make(lambda u, p: requests.Timeout("t"))
    with pytest.raises(KalshiAPIError, match=re.escape(PRIMARY)) as ei:
        c.get_series("KXHIGHNY")
    assert ei.value.status is None


def test_400_raises_immediately_no_retry_no_fallback() -> None:
    c, sess, clk = make(lambda u, p: Resp(400, b'{"error":"bad"}'), fallback=FALLBACK)
    with pytest.raises(KalshiAPIError) as ei:
        c.get_series("KXHIGHNY")
    assert not isinstance(ei.value, KalshiNotFound)
    assert ei.value.status == 400
    assert PRIMARY in str(ei.value)
    assert "bad" in str(ei.value)
    assert len(sess.calls) == 1
    assert clk.sleeps == []


def test_404_is_not_found_subclass() -> None:
    c, sess, _ = make(lambda u, p: Resp(404, b"{}"), fallback=FALLBACK)
    with pytest.raises(KalshiNotFound):
        c.get_series("X")
    assert len(sess.calls) == 1


def test_empty_body_raises() -> None:
    c, _, _ = make(lambda u, p: Resp(200, b""))
    with pytest.raises(KalshiAPIError, match=re.escape(PRIMARY)):
        c.get_series("KXHIGHNY")


def test_invalid_json_raises() -> None:
    c, sess, _ = make(lambda u, p: Resp(200, b"<html>"), fallback=FALLBACK)
    with pytest.raises(KalshiAPIError, match="JSON"):
        c.get_series("KXHIGHNY")
    assert len(sess.calls) == 1


# ---------- pacing and headers ----------


def test_min_delay_between_calls() -> None:
    c, sess, clk = make(lambda u, p: ok("series_kxhighny.json"), min_delay_s=0.25)
    c.get_series("A")
    assert clk.sleeps == []
    c.get_series("B")
    assert clk.sleeps == [0.25]
    clk.t += 10
    c.get_series("C")
    assert clk.sleeps == [0.25]
    assert len(sess.calls) == 3


def test_min_delay_partial_wait() -> None:
    c, _, clk = make(lambda u, p: ok("series_kxhighny.json"), min_delay_s=0.25)
    c.get_series("A")
    clk.t += 0.1
    c.get_series("B")
    assert clk.sleeps == [pytest.approx(0.15)]


def test_no_auth_headers_sent() -> None:
    c, sess, _ = make(lambda u, p: ok("series_kxhighny.json"))
    c.get_series("A")
    assert sess.calls
    for call in sess.calls:
        names = {k.lower() for k in call.get("headers", {})}
        assert not any("auth" in n or "key" in n or "token" in n for n in names)
        assert call["headers"]["User-Agent"] == "kalshi-weather"


# ---------- candlesticks ----------


def candle_handler(url: str, params: dict[str, Any]) -> Resp:
    if url.endswith("/historical/cutoff"):
        return ok("cutoff.json")
    if "/historical/markets/" in url:
        return ok("candles_historical.json")
    return ok("candles_live.json")


def t(day: int, hour: int = 0, month: int = 1, year: int = 2025) -> datetime:
    return datetime(year, month, day, hour, tzinfo=UTC)


def test_candles_route_historical_before_cutoff() -> None:
    c, sess, _ = make(candle_handler)
    out = c.get_candlesticks("KXHIGHNY", "TK", t(16), t(15, 12), t(15, 18), 60)
    assert len(out) == 2
    assert out[1].price.close == Decimal("0.4800")
    assert sess.urls[-1] == f"{PRIMARY}/historical/markets/TK/candlesticks"
    params = sess.calls[-1]["params"]
    assert params["start_ts"] == int(t(15, 12).timestamp())
    assert params["end_ts"] == int(t(15, 18).timestamp())
    assert params["period_interval"] == 60


def test_candles_route_live_after_cutoff() -> None:
    c, sess, _ = make(candle_handler)
    close = datetime(2026, 11, 28, tzinfo=UTC)
    out = c.get_candlesticks("KXHIGHNY", "TK", close, t(26, 0, 11, 2026), t(26, 12, 11, 2026), 60)
    assert len(out) == 4
    assert sess.urls[-1] == f"{PRIMARY}/series/KXHIGHNY/markets/TK/candlesticks"


def test_candles_close_exactly_at_cutoff_is_live() -> None:
    c, sess, _ = make(candle_handler)
    c.get_candlesticks("S", "TK", CUTOFF, t(1, 0, 9, 2026), t(2, 0, 9, 2026), 60)
    assert "/historical/markets/" not in sess.urls[-1]


def test_candles_404_on_historical_falls_back_to_live() -> None:
    # Closed just before the cutoff but settled after it: still on the live path.
    def handler(url: str, params: dict[str, Any]) -> Resp:
        if url.endswith("/historical/cutoff"):
            return ok("cutoff.json")
        if "/historical/markets/" in url:
            return Resp(404, b'{"error": "not_found"}')
        return ok("candles_live.json")

    c, sess, _ = make(handler)
    close = CUTOFF - timedelta(hours=6)
    out = c.get_candlesticks("S", "TK", close, t(25, 0, 9, 2026), t(26, 0, 9, 2026), 60)
    assert len(out) == 4
    assert sess.urls[-2:] == [
        f"{PRIMARY}/historical/markets/TK/candlesticks",
        f"{PRIMARY}/series/S/markets/TK/candlesticks",
    ]


def test_candles_404_on_both_paths_raises() -> None:
    def handler(url: str, params: dict[str, Any]) -> Resp:
        if url.endswith("/historical/cutoff"):
            return ok("cutoff.json")
        return Resp(404, b'{"error": "not_found"}')

    c, _, _ = make(handler)
    with pytest.raises(KalshiNotFound):
        c.get_candlesticks("S", "TK", t(16), t(15, 12), t(15, 18), 60)


def test_live_and_historical_candles_same_shape() -> None:
    c, _, _ = make(candle_handler)
    hist = c.get_candlesticks("S", "TK", t(16), t(15, 12), t(15, 18), 60)
    close = CUTOFF + timedelta(days=5)
    live = c.get_candlesticks("S", "TK", close, t(1, 0, 11, 2026), t(2, 0, 11, 2026), 60)
    assert type(hist[0]) is type(live[0])
    assert set(vars(hist[0])) == set(vars(live[0]))


def test_cutoff_fetched_once_across_two_calls() -> None:
    c, sess, _ = make(candle_handler)
    for _ in range(2):
        c.get_candlesticks("S", "TK", t(16), t(15, 12), t(15, 18), 60)
    assert sum(u.endswith("/historical/cutoff") for u in sess.urls) == 1
    assert c.get_historical_cutoff().market_settled_ts == CUTOFF
    assert sum(u.endswith("/historical/cutoff") for u in sess.urls) == 1


def test_candles_naive_datetime_rejected() -> None:
    c, sess, _ = make(candle_handler)
    with pytest.raises(ValueError, match="aware"):
        c.get_candlesticks("S", "TK", t(16), datetime(2025, 1, 15, 12), t(15, 18), 60)
    with pytest.raises(ValueError, match="aware"):
        c.get_candlesticks("S", "TK", t(16), t(15, 12), datetime(2025, 1, 15, 18), 60)
    with pytest.raises(ValueError, match="aware"):
        c.get_candlesticks("S", "TK", datetime(2025, 1, 16), t(15, 12), t(15, 18), 60)
    assert sess.calls == []


def test_candles_start_not_before_end_rejected() -> None:
    c, _, _ = make(candle_handler)
    with pytest.raises(ValueError, match="start"):
        c.get_candlesticks("S", "TK", t(16), t(15, 18), t(15, 18), 60)
    with pytest.raises(ValueError, match="start"):
        c.get_candlesticks("S", "TK", t(16), t(15, 19), t(15, 18), 60)


def test_candles_bad_period_rejected() -> None:
    c, _, _ = make(candle_handler)
    with pytest.raises(ValueError, match="period_interval"):
        c.get_candlesticks("S", "TK", t(16), t(15, 12), t(15, 18), 5)


def test_candles_too_many_periods_rejected() -> None:
    c, _, _ = make(candle_handler)
    start = t(1)
    with pytest.raises(ValueError, match="5000"):
        c.get_candlesticks("S", "TK", t(16), start, start + timedelta(minutes=6000), 1)


def test_candles_exactly_5000_periods_allowed() -> None:
    c, sess, _ = make(candle_handler)
    start = t(1)
    c.get_candlesticks("S", "TK", t(16), start, start + timedelta(minutes=5000), 1)
    assert sess.calls[-1]["params"]["period_interval"] == 1
    with pytest.raises(ValueError, match="5000"):
        c.get_candlesticks("S", "TK", t(16), start, start + timedelta(minutes=5001), 1)


# ---------- cutoff / independence ----------


def test_get_historical_cutoff() -> None:
    c, sess, _ = make(lambda u, p: ok("cutoff.json"))
    assert c.get_historical_cutoff().market_settled_ts == CUTOFF
    assert sess.urls == [f"{PRIMARY}/historical/cutoff"]


def test_subpackage_imports_nothing_from_kweather_outside_itself() -> None:
    pkg = Path(__file__).resolve().parents[2] / "src" / "kweather" / "kalshi_client"
    files = list(pkg.glob("*.py"))
    assert files
    pat = re.compile(r"^\s*(?:from|import)\s+kweather(?!\.kalshi_client)\b", re.M)
    rel = re.compile(r"^\s*from\s+\.\.", re.M)  # relative import above the subpackage
    for f in files:
        src = f.read_text(encoding="utf-8")
        assert not pat.search(src), f"{f.name} imports kweather outside kalshi_client"
        assert not rel.search(src), f"{f.name} uses a parent-relative import"


def test_list_markets_min_close_ts_sent_as_int_seconds() -> None:
    c, sess, _ = make(lambda u, p: ok("markets_page.json"))
    c.list_markets(series_ticker="KXHIGHNY", min_close_ts=datetime(2026, 11, 19, 12, tzinfo=UTC))
    assert sess.calls[0]["params"]["min_close_ts"] == 1795089600


def test_list_markets_min_close_ts_omitted_by_default() -> None:
    c, sess, _ = make(lambda u, p: ok("markets_page.json"))
    c.list_markets()
    assert "min_close_ts" not in sess.calls[0]["params"]


def test_list_markets_min_close_ts_naive_datetime_rejected() -> None:
    c, sess, _ = make(lambda u, p: ok("markets_page.json"))
    with pytest.raises(ValueError, match="min_close_ts"):
        c.list_markets(min_close_ts=datetime(2026, 11, 19, 12))
    assert sess.calls == []


# ---------- list_historical_markets ----------


def _historical_paged(url: str, params: dict[str, Any]) -> Resp:
    assert url == f"{PRIMARY}/historical/markets"
    pages = {"": "historical_markets_page1.json", "c1": "historical_markets_page2.json"}
    return ok(pages[params.get("cursor", "")])


def test_list_historical_markets_follows_cursor_and_sends_series() -> None:
    c, sess, _ = make(_historical_paged)
    out = c.list_historical_markets("KXHIGHNY")
    assert len(out) == 12
    assert {m.event_ticker for m in out} == {"KXHIGHNY-26SEP26", "KXHIGHNY-25JAN15"}
    assert len(sess.calls) == 2
    for call in sess.calls:
        assert call["params"]["series_ticker"] == "KXHIGHNY"
        assert call["params"]["limit"] == 1000
    assert "cursor" not in sess.calls[0]["params"]
    assert sess.calls[1]["params"]["cursor"] == "c1"


def test_list_historical_markets_filters_min_close_ts_client_side() -> None:
    # The server ignores min_close_ts on /historical/markets, so the client filters.
    c, sess, _ = make(_historical_paged)
    out = c.list_historical_markets("KXHIGHNY", min_close_ts=datetime(2026, 1, 1, tzinfo=UTC))
    assert {m.event_ticker for m in out} == {"KXHIGHNY-26SEP26"}
    assert len(out) == 6
    assert "min_close_ts" not in sess.calls[0]["params"]


def test_list_historical_markets_dedupes_repeated_tickers() -> None:
    page = json.loads(fx("historical_markets_page2.json"))
    page["markets"] = page["markets"] + page["markets"][:2]
    c, _, _ = make(lambda u, p: Resp(200, json.dumps(page).encode()))
    assert len(c.list_historical_markets("KXHIGHNY")) == 6


def test_list_historical_markets_naive_min_close_ts_rejected() -> None:
    c, sess, _ = make(_historical_paged)
    with pytest.raises(ValueError, match="min_close_ts"):
        c.list_historical_markets("KXHIGHNY", min_close_ts=datetime(2026, 1, 1))
    assert sess.calls == []
