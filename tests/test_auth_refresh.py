"""Offline profile and HTTP checks for auth refresh."""

import json
from urllib.parse import parse_qs

import click
import pytest
from click.testing import CliRunner
from curl_cffi import requests

from zhihu_cli.commands import auth
from zhihu_cli.content.handlers import auth_refresh


@pytest.fixture
def cli(tmp_path, monkeypatch):
    cache = auth.cache_manager
    monkeypatch.setattr(cache, "profiles_dir", tmp_path)
    monkeypatch.setattr(cache, "active_profile_file", tmp_path / "active")
    for name in ("work", "personal"):
        cache.save_headers({"Cookie": f"z_c0={name}", "X-Test": "keep"}, name)
    reloads = []
    monkeypatch.setattr(auth, "reload_session", lambda: reloads.append(True))
    group = click.Group()
    auth.register_auth(group)
    return group, cache, reloads


@pytest.mark.parametrize(
    "args,target",
    [([], "personal"), (["-p", "work"], "work"), (["--profile", "work"], "work")],
)
def test_refresh(cli, monkeypatch, args, target):
    group, cache, reloads = cli

    def renew(headers):
        assert headers["Cookie"] == f"z_c0={target}"
        return {**headers, "Cookie": "z_c0=secret"}

    monkeypatch.setattr(auth_refresh, "refresh_headers", renew)
    result = CliRunner().invoke(group, ["auth", "refresh", *args])
    assert result.exit_code == 0, result.output
    assert "secret" not in result.output
    assert cache.get_active_profile() == "personal"
    assert cache.load_headers(target) == {"Cookie": "z_c0=secret", "X-Test": "keep"}
    other = "personal" if target == "work" else "work"
    assert cache.load_headers(other)["Cookie"] == f"z_c0={other}"
    assert bool(reloads) == (target == "personal")


@pytest.mark.parametrize("name", ["missing", "../work", "_logout", ""])
def test_invalid_profile(cli, name, monkeypatch):
    group, cache, reloads = cli
    monkeypatch.setattr(auth_refresh, "refresh_headers", lambda _: pytest.fail("unexpected refresh"))
    assert CliRunner().invoke(group, ["auth", "refresh", "-p", name]).exit_code == 1
    assert not reloads


def test_changed_profile(cli, monkeypatch):
    group, cache, reloads = cli

    def renew(headers):
        cache.save_headers({"Cookie": "z_c0=newer"})
        return {"Cookie": "z_c0=stale"}

    monkeypatch.setattr(auth_refresh, "refresh_headers", renew)
    result = CliRunner().invoke(group, ["auth", "refresh"])
    assert result.exit_code == 1
    assert cache.load_headers()["Cookie"] == "z_c0=newer"
    assert not reloads


def test_no_cookie():
    with pytest.raises(RuntimeError, match="No login cookie"):
        auth_refresh.refresh_headers({})


@pytest.mark.parametrize(
    "case",
    [
        "success",
        "expired",
        "missing",
        "redirect",
        "challenge",
        "unchanged",
        "early",
        "other",
        "network",
    ],
)
def test_http(cli, monkeypatch, case):
    group, cache, reloads = cli
    old = {"Cookie": "z_c0=old;keep=a=b; _xsrf=start", "User-Agent": "test-agent"}
    cache.save_headers(old, "work")
    calls = []
    me, token, login = auth_refresh.ME_URL, auth_refresh._TOKEN, auth_refresh._LOGIN

    def request(session, method, url, **kwargs):
        calls.append(url)
        assert kwargs["allow_redirects"] is False
        assert session.headers["User-Agent"] == "test-agent"
        assert method == ("GET" if url == me else "POST")
        assert session.cookies.get("z_c0") == (
            "new" if len(calls) == 4 or (case == "early" and url == login) else "old"
        )
        response = requests.Response()
        response.status_code = 200
        payload = {}
        if url == me:
            payload = {"id": "other" if case == "other" and len(calls) == 4 else "me"}
            if case == "expired":
                response.status_code = 401
        elif url == token:
            if case == "network":
                raise requests.exceptions.RequestException("secret")
            if case != "missing":
                payload = {"refresh_token": "secret+/="}
            session.cookies.set("_xsrf", "rotated", domain=".zhihu.com")
            if case == "early":
                session.cookies.set("z_c0", "new", domain=".zhihu.com")
        elif url == login:
            assert kwargs["headers"]["x-xsrftoken"] == "rotated"
            assert kwargs["headers"]["Content-Type"] == "application/x-www-form-urlencoded;charset=UTF-8"
            assert "x-zse-96" not in kwargs["headers"]
            assert "secret" not in kwargs["data"]
            fields = parse_qs(session.zse_cipher.decrypt(kwargs["data"]))
            assert fields["grant_type"] == ["refresh_token"]
            assert fields["refresh_token"] == ["secret+/="]
            if case == "redirect":
                response.status_code = 302
            if case == "challenge":
                payload = {"verification": {"message": "secret"}}
            if case not in ("early", "unchanged"):
                session.cookies.set("z_c0", "new", domain=".zhihu.com")
        else:
            pytest.fail("Unexpected request")
        response.content = json.dumps(payload).encode()
        return response

    monkeypatch.setattr(requests.Session, "request", request)
    result = CliRunner().invoke(group, ["auth", "refresh", "-p", "work"])
    if result.exception and not isinstance(result.exception, SystemExit):
        raise result.exception
    assert "secret" not in result.output
    if case == "success":
        assert result.exit_code == 0, result.output
        assert calls == [me, token, login, me]
        assert reloads == [True]
        saved = cache.load_headers("work")
        assert saved["User-Agent"] == "test-agent"
        assert set(saved["Cookie"].split("; ")) == {
            "z_c0=new",
            "keep=a=b",
            "_xsrf=rotated",
        }
    else:
        assert result.exit_code == 1
        assert cache.load_headers("work") == old
        assert not reloads
        assert len(calls) == {"expired": 1, "missing": 2, "network": 2, "other": 4}.get(case, 3)


@pytest.mark.parametrize(
    "raw,expected",
    [
        (json.dumps({"error": {"message": "请求参数有误"}}), "HTTP 400: 请求参数有误"),
        (
            '{"error":"invalid_grant", "error_description":"expired"}',
            "HTTP 400: expired",
        ),
        ('{"message":"bad token secret%2B%2F%3D"}', "HTTP 400: bad token [redacted]"),
        ('{"msg":"bad secret+/="}', "HTTP 400: bad [redacted]"),
        ("<html>secret</html>", "HTTP 400"),
    ],
)
def test_renewal_error(cli, monkeypatch, raw, expected):
    group, cache, reloads = cli
    before = cache.load_headers()

    def request(session, method, url, **kwargs):
        response = requests.Response()
        response.status_code = 400 if url == auth_refresh._LOGIN else 200
        response.content = (raw if response.status_code == 400 else '{"id":"me","refresh_token":"secret+/="}').encode()
        return response

    monkeypatch.setattr(requests.Session, "request", request)
    result = CliRunner().invoke(group, ["auth", "refresh"])
    assert result.exit_code == 1
    assert f"Login renewal failed ({expected})." in result.output
    assert "secret" not in result.output
    assert cache.load_headers() == before
    assert not reloads
