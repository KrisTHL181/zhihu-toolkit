"""Offline schedule and client integration tests."""

import os
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import click
import pytest
from click.testing import CliRunner
from curl_cffi import requests

from zhihu_cli.commands.config import register_config
from zhihu_cli.content.handlers import auth_refresh, auto_refresh
from zhihu_cli.content.handlers._session_core import _build_direct_session
from zhihu_cli.content.handlers.cache_manager import cache_manager as cache
from zhihu_cli.daemon.proxy import DaemonProxySession


@pytest.fixture
def calls(tmp_path, monkeypatch):
    for key, path in dict(
        cache_dir=tmp_path,
        config_file=tmp_path / "config.json",
        profiles_dir=tmp_path / "profiles",
        active_profile_file=tmp_path / "active",
    ).items():
        monkeypatch.setattr(cache, key, path)
    cache.profiles_dir.mkdir()
    cache.save_headers({"Cookie": "z_c0=old", "X-Test": "1"}, "work")
    cache.save_headers({"Cookie": "z_c0=other"}, "personal")
    calls = []

    def renew(headers):
        calls.append(headers["Cookie"])
        return {**headers, "Cookie": "z_c0=fresh"}

    monkeypatch.setattr(auth_refresh, "refresh_headers", renew)
    return calls


def age(days):
    t = time.time() - days * 86400
    os.utime(cache.profiles_dir / "work.json", (t, t))


def check():
    return auto_refresh.check_refresh("work", "z_c0=old")


def test_policy(calls):
    group = click.Group()
    register_config(group)

    def config(*args):
        return CliRunner().invoke(group, ["config", "auto-refresh", *args])

    cache.set_qps(3)
    assert "off" in config("show").output
    for value in ("0", "-1", "1.2", "invalid"):
        assert config("set", value).exit_code == 2
    for value in ("7", "server", "off", "2"):
        assert config("set", value).exit_code == 0
        assert str(cache.get_auto_refresh()) == value
        assert value in config("show").output
    assert config("clear").exit_code == 0
    assert cache.get_auto_refresh() == "off"
    assert cache.get_qps() == 3


def test_interval_and_profile(calls):
    age(100)
    assert check() is None
    cache.set_auto_refresh(7)
    age(6.99)
    assert check() is None
    assert not calls
    age(7)
    assert check() == "z_c0=fresh"
    assert cache.get_active_profile() == "personal"
    assert cache.load_headers() == {"Cookie": "z_c0=other"}
    assert cache.load_headers("work")["X-Test"] == "1"
    assert auto_refresh.check_refresh("work", "z_c0=fresh") is None
    assert calls == ["z_c0=old"]


def test_server(calls, monkeypatch):
    cache.set_auto_refresh("server")
    fetches = []

    def get(url, **kwargs):
        fetches.append(url)
        return SimpleNamespace(
            raise_for_status=lambda: None,
            content=b'<html><script id="js-clientConfig">{"refreshValidityPeriod":"12"}</script></html>',
        )

    monkeypatch.setattr(requests, "get", get)
    age(11)
    assert check() is None
    age(12)
    assert check() == "z_c0=fresh"
    assert len(fetches) == 1
    assert calls == ["z_c0=old"]


def test_server_failure(calls, monkeypatch, capsys):
    cache.set_auto_refresh("server")
    age(100)

    def unavailable():
        raise RuntimeError("secret")

    monkeypatch.setattr(auto_refresh, "_server_days", unavailable)
    assert check() is None
    assert check() is None
    err = capsys.readouterr().err
    assert err.count("Automatic refresh failed") == 1 and "secret" not in err
    assert not calls


def test_concurrent(calls):
    cache.set_auto_refresh(1)
    age(2)
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(lambda _: check(), range(4))) == ["z_c0=fresh"] * 4
    assert calls == ["z_c0=old"]


def test_manual_resets(calls):
    cache.set_auto_refresh(1)
    age(2)
    auto_refresh.refresh_now("work")
    assert check() == "z_c0=fresh"
    assert calls == ["z_c0=old"]


def test_direct(calls, monkeypatch):
    cache.set_auto_refresh(1)

    def send(session, *args, **kwargs):
        assert session.headers["Cookie"] == "z_c0=fresh"
        assert session.cookies.get("z_c0") == "fresh"
        result = requests.Response()
        result.status_code = 200
        return result

    monkeypatch.setattr(requests.Session, "request", send)
    with _build_direct_session("work") as sess:
        age(2)
        sess.get("https://www.zhihu.com/")
    assert calls == ["z_c0=old"]


def test_proxy(calls, monkeypatch):
    cache.set_auto_refresh(1)
    age(2)
    proxy = DaemonProxySession("work")
    proxy.headers = cache.load_headers("work")
    reloads = []
    monkeypatch.setattr(proxy, "_send_reload", lambda: reloads.append(proxy.cookies.get("z_c0")))
    monkeypatch.setattr(proxy, "_stream_direct", lambda *a, **k: None)
    proxy.request("GET", "https://www.zhihu.com/", stream=True)
    assert reloads == ["fresh"]
    assert calls == ["z_c0=old"]


def test_cached_interval_skips_lock(calls, monkeypatch):
    cache.set_auto_refresh("server")
    (cache.cache_dir / "refresh-period.json").write_text("30")
    age(29)
    monkeypatch.setattr(auto_refresh, "_lock", lambda _: pytest.fail("not due"))
    assert check() is None
    assert not calls


def test_server_cache_expires(calls, monkeypatch):
    cache.set_auto_refresh("server")
    cached = cache.cache_dir / "refresh-period.json"
    cached.write_text("60")
    t = time.time() - 86401
    os.utime(cached, (t, t))
    age(31)
    monkeypatch.setattr(auto_refresh, "_server_days", lambda: 30)
    assert check() == "z_c0=fresh"
    assert calls == ["z_c0=old"]


def test_failed_renewal_retries_after_hour(calls, monkeypatch, capsys):
    cache.set_auto_refresh(1)
    age(2)
    with monkeypatch.context() as patch:

        def fail(headers):
            raise RuntimeError("private")

        patch.setattr(auth_refresh, "refresh_headers", fail)
        assert check() is None
    assert "private" not in capsys.readouterr().err
    assert check() is None
    assert cache.load_headers("work")["Cookie"] == "z_c0=old"
    t = time.time() - 3601
    os.utime(cache.profiles_dir / "work.retry", (t, t))
    assert check() == "z_c0=fresh"
    assert calls == ["z_c0=old"]
