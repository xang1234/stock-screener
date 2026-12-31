"""A dead BaoStock server must not hold a CN fetch beyond its limit (#945).

The real BaoStock client talks to a local server that stops answering.
"""

from __future__ import annotations

import json
import signal
import socketserver
import threading
import time
import zlib
from contextlib import suppress

import pytest
import requests

import app.services.cn_market_data_service as cn_market_data_module
from app.services.cn_market_data_service import (
    CnDependencyError,
    CnMarketDataService,
    _call_with_timeout,
)

baostock = pytest.importorskip("baostock", reason="baostock is not installed")
from baostock.common import contants, context  # noqa: E402

pytestmark = pytest.mark.skipif(
    not hasattr(signal, "setitimer"), reason="SIGALRM timers are unavailable on this platform"
)

_LIMIT = 0.5
_BOUND = 3.0  # _LIMIT plus room for a busy machine
_GIVE_UP = 4.0

_LOGIN, _LOGOUT, _PRICES = "00", "02", "95"


def _reply(kind: str, *body: str, compress: bool = False) -> bytes:
    raw = "\1".join(body).encode()
    if compress:
        raw = zlib.compress(raw)
    return f"00.9.40\1{kind}\1{len(raw):010d}".encode() + raw + b"<![CDATA[]]>\n"


_REPLIES = {
    _LOGIN: _reply("01", "0", "success", "login", "anonymous"),
    _LOGOUT: _reply("03", "0", "success", "logout", "anonymous"),
    _PRICES: _reply(
        "96",
        *("0", "success", "query_history_k_data_plus", "anonymous", "1", "2000"),
        json.dumps({"record": [["2026-04-29", "10", "11", "9", "10.5", "1000", "10500"]]}),
        *("sh.600000", "date,open,high,low,close,volume,amount", "", "", "d", "3"),
        compress=True,
    ),
}


class _Connection(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        for line in self.rfile:
            kind = line.decode().split("\1")[1]
            if kind in self.server.answers:
                self.wfile.write(_REPLIES[kind])
            elif self.server.hangs_up:
                return
            else:
                self.server.stopped.wait()
                return


@pytest.fixture
def server(monkeypatch):
    """Answers the request kinds in ``answers``, then stalls or hangs up."""
    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), _Connection) as tcp:
        tcp.daemon_threads = True
        tcp.answers, tcp.hangs_up, tcp.stopped = set(), False, threading.Event()
        threading.Thread(target=tcp.serve_forever, args=(0.02,), daemon=True).start()
        monkeypatch.setattr(contants, "BAOSTOCK_SERVER_IP", "127.0.0.1")
        monkeypatch.setattr(contants, "BAOSTOCK_SERVER_PORT", tcp.server_address[1])
        monkeypatch.setattr(context, "default_socket", None, raising=False)
        yield tcp
        tcp.stopped.set()
        tcp.shutdown()


@pytest.fixture(autouse=True)
def _fail_instead_of_hanging():
    """SIGALRM belongs to the code under test, so a second signal ends a stuck fetch."""

    def give_up(signum, frame):
        connection = getattr(context, "default_socket", None)
        if connection is not None:
            connection.close()  # or the cleanup would block as well
        pytest.fail(f"still blocked after {_GIVE_UP}s")  # not an Exception, so nothing swallows it

    previous = signal.signal(signal.SIGUSR1, give_up)
    watchdog = threading.Timer(
        _GIVE_UP, signal.pthread_kill, (threading.main_thread().ident, signal.SIGUSR1)
    )
    watchdog.start()
    yield
    watchdog.cancel()
    watchdog.join()
    signal.signal(signal.SIGUSR1, previous)


class _EmptyAkshare:
    stock_zh_a_spot_em = staticmethod(lambda: None)
    stock_zh_a_hist = staticmethod(lambda **_kwargs: None)


@pytest.fixture
def service():
    service = CnMarketDataService(akshare_module=_EmptyAkshare(), baostock_module=baostock)
    service._timeout_seconds = service._listing_timeout_seconds = _LIMIT
    return service


def _prices(service: CnMarketDataService):
    return service.daily_ohlcv("600000", start="20260401", end="20260430")


_DEAD_SERVERS = pytest.mark.parametrize(
    ("answers", "hangs_up"),
    [
        pytest.param(set(), False, id="never-answers"),
        pytest.param(set(), True, id="hangs-up"),
        pytest.param({_LOGIN}, False, id="stalls-after-login"),
        pytest.param({_LOGIN}, True, id="hangs-up-after-login"),
    ],
)


@_DEAD_SERVERS
def test_price_fetch_times_out(server, service, answers, hangs_up):
    server.answers, server.hangs_up = answers, hangs_up
    started_at = time.monotonic()

    with pytest.raises(requests.exceptions.Timeout):
        _prices(service)

    assert time.monotonic() - started_at < _BOUND


@_DEAD_SERVERS
@pytest.mark.parametrize("fetch", ["statement", "listing"])
def test_statement_and_listing_report_a_timeout_not_missing_data(
    server, service, caplog, answers, hangs_up, fetch
):
    server.answers, server.hangs_up = answers, hangs_up
    started_at = time.monotonic()

    if fetch == "statement":
        assert service.statement_fundamentals("600000") == {}
    else:
        with suppress(CnDependencyError):
            service.listing_rows()

    assert time.monotonic() - started_at < _BOUND
    assert "timed out" in caplog.text


def test_next_symbol_logs_in_again_after_a_timeout(server, service):
    server.answers = {_LOGIN, _PRICES, _LOGOUT}

    with service.baostock_session():
        assert _prices(service)[0].close == 10.5
        server.answers = {_LOGIN}
        with pytest.raises(requests.exceptions.Timeout):
            _prices(service)
        server.answers = {_LOGIN, _PRICES, _LOGOUT}
        assert _prices(service)[0].close == 10.5


def test_dead_server_stops_costing_every_symbol_its_limit(server, service, monkeypatch):
    with service.baostock_session():
        for _ in range(3):
            with pytest.raises(requests.exceptions.Timeout):
                _prices(service)
            # BaoStock has no Beijing stocks, so this says nothing about the server.
            assert service.statement_fundamentals("920118") == {}

        started_at = time.monotonic()
        for _ in range(20):
            with pytest.raises(requests.exceptions.Timeout, match="skipped"):
                _prices(service)
            assert service.statement_fundamentals("600000") == {}
        assert time.monotonic() - started_at < _BOUND

        # The server is back and the cooldown is over.
        server.answers = {_LOGIN, _PRICES, _LOGOUT}
        now = time.monotonic()
        monkeypatch.setattr(cn_market_data_module.time, "monotonic", lambda: now + 301)
        for _ in range(2):
            assert _prices(service)[0].close == 10.5


def test_refused_connection_does_not_count_as_a_recovered_server(server, service, monkeypatch):
    """BaoStock reports a refused connection as a failed login, which reads as no data."""
    for _ in range(2):
        with pytest.raises(requests.exceptions.Timeout):
            _prices(service)
    with monkeypatch.context() as refused:
        refused.setattr(contants, "BAOSTOCK_SERVER_PORT", 1)
        assert _prices(service) == []
    with pytest.raises(requests.exceptions.Timeout):
        _prices(service)

    server.answers = {_LOGIN, _PRICES, _LOGOUT}
    with pytest.raises(requests.exceptions.Timeout, match="skipped"):
        _prices(service)


@pytest.mark.parametrize("shared_session", [True, False])
def test_stalled_logout_is_bounded_and_keeps_the_prices(
    server, service, monkeypatch, shared_session
):
    server.answers = {_LOGIN, _PRICES}
    service._timeout_seconds = _GIVE_UP
    monkeypatch.setattr(
        cn_market_data_module, "_BAOSTOCK_LOGOUT_TIMEOUT_SECONDS", _LIMIT, raising=False
    )
    started_at = time.monotonic()

    if shared_session:
        with service.baostock_session():
            rows = _prices(service)
    else:
        rows = _prices(service)

    assert rows[0].close == 10.5
    assert time.monotonic() - started_at < _BOUND


def test_nested_limit_cannot_outlast_the_outer_one():
    started_at = time.monotonic()

    with pytest.raises(requests.exceptions.Timeout):
        _call_with_timeout(
            lambda: _call_with_timeout(
                lambda: time.sleep(_GIVE_UP), timeout_seconds=_GIVE_UP, operation_name="inner"
            ),
            timeout_seconds=_LIMIT,
            operation_name="outer",
        )

    assert time.monotonic() - started_at < _BOUND


def test_alarm_after_the_fetch_has_failed_does_not_escape():
    """No caller's ``except Exception`` would stop an escaped alarm."""

    class SlowToReport(TimeoutError):
        def __str__(self) -> str:
            time.sleep(2 * _LIMIT)  # the alarm lands here, after the fetch has ended
            return "the provider's own timeout"

    def fetch():
        raise SlowToReport

    with pytest.raises(requests.exceptions.Timeout, match="the provider's own timeout"):
        _call_with_timeout(fetch, timeout_seconds=_LIMIT, operation_name="fetch")


@pytest.mark.parametrize("fetch", ["prices", "statement"])
def test_off_the_main_thread_baostock_is_skipped(server, service, caplog, fetch):
    """No timer can end a stuck read there, so the fetch must not start (#949)."""
    outcome = []

    def run():
        try:
            if fetch == "prices":
                _prices(service)
            else:
                outcome.append(service.statement_fundamentals("600000"))
        except requests.exceptions.Timeout as exc:
            outcome.append(exc)

    request_thread = threading.Thread(target=run, daemon=True)
    request_thread.start()
    request_thread.join(_BOUND)

    assert not request_thread.is_alive(), "the thread is stuck on BaoStock"
    if fetch == "prices":
        assert isinstance(outcome[0], requests.exceptions.Timeout)
    else:
        assert outcome == [{}]
    assert "main thread" in (caplog.text + str(outcome))


def _on_a_thread(run):
    request_thread = threading.Thread(target=run, daemon=True)
    request_thread.start()
    request_thread.join(_BOUND)
    assert not request_thread.is_alive()


def test_off_the_main_thread_failures_do_not_shut_akshare_off(server, service):
    """BaoStock cannot cover there, so later symbols must still try AKShare."""
    tried = []

    class FailingAkshare:
        def stock_zh_a_hist(self, *, symbol, **_kwargs):
            tried.append(symbol)
            raise requests.exceptions.ConnectionError("AKShare is down")

    service._akshare_module = FailingAkshare()
    codes = ["600000", "000001", "600519", "000002"]

    def run():
        for code in codes:
            with suppress(requests.exceptions.Timeout):
                service.daily_ohlcv(code, start="20260401", end="20260430")

    _on_a_thread(run)

    assert tried == codes


def test_skipping_baostock_off_the_main_thread_is_warned_once(
    server, service, caplog, monkeypatch
):
    monkeypatch.setattr(
        cn_market_data_module, "_baostock_thread_skip_warned", False, raising=False
    )

    def run():
        other = CnMarketDataService(akshare_module=_EmptyAkshare(), baostock_module=baostock)
        for one in (service, other):
            for _ in range(2):
                with suppress(requests.exceptions.Timeout):
                    _prices(one)

    _on_a_thread(run)

    warnings = [r.message for r in caplog.records if "solo or prefork" in r.message]
    assert len(warnings) == 1
    assert "main thread" in warnings[0]
