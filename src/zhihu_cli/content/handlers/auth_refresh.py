"""Refresh a single existing login through the Zhihu web API."""

from __future__ import annotations

import hashlib
import hmac
import re
import time
from urllib.parse import quote_plus, urlencode

from curl_cffi.requests import Session
from curl_cffi.requests.exceptions import CookieConflict, RequestException

from zhihu_cli.content.handlers._session_core import ZhihuSession
from zhihu_cli.content.handlers.auth_login import DESKTOP_USER_AGENT, HOME_URL, ME_URL
from zhihu_cli.content.handlers.challenges import registered
from zhihu_cli.content.handlers.cookie_utils import seed_cookie_jar
from zhihu_cli.content.handlers.risk_control import ZhihuGateError

_TOKEN = HOME_URL + "api/account/prod/token/refresh"
_LOGIN = HOME_URL + "api/v3/oauth/sign_in"
_WEB_CLIENT = "c3cef7c66a1843f8b3a9e6a1e3160e20"
_WEB_SOURCE = "com.zhihu.web"


def _login_body(session: ZhihuSession, token: str) -> str:
    """Encode the web client's refresh grant as an encrypted form."""
    timestamp = str(time.time_ns() // 1_000_000)
    grant = "refresh_token"
    message = (grant + _WEB_CLIENT + _WEB_SOURCE + timestamp).encode()
    signature = hmac.new(b"d1b964811afb40118a12068ff74a12f4", message, hashlib.sha1).hexdigest()
    fields = {
        "client_id": _WEB_CLIENT,
        "grant_type": grant,
        "timestamp": timestamp,
        "source": _WEB_SOURCE,
        "signature": signature,
        "refresh_token": token,
    }
    return session.zse_cipher.encrypt(urlencode(fields))


def _error_message(data: object, secrets: list[str]) -> str:
    """Report only the API's short message, never a raw body or redirect."""
    if not isinstance(data, dict):
        return ""
    error = data.get("error")
    nested = error if isinstance(error, dict) else {}
    candidates = (
        nested.get("message"),
        data.get("error_description"),
        data.get("message"),
        data.get("msg"),
        error,
    )
    message = next((v for v in candidates if isinstance(v, str) and v.strip()), "")
    for secret in secrets:
        if secret and len(secret) >= 4:
            message = message.replace(secret, "[redacted]").replace(quote_plus(secret), "[redacted]")
    message = re.sub(
        r"(?i)(?:https?://|bearer\s+|(?:cookie|token|password|signature)\s*[:=]).*",
        "[redacted]",
        message,
    )
    message = re.sub(r"[a-zA-Z0-9_+/=-]{32,}", "[redacted]", message)
    return " ".join("".join(ch if ch.isprintable() else " " for ch in message).split())[:200]


def _request(session: ZhihuSession, url: str, *, token: str | None = None) -> dict:
    stage = {ME_URL: "Account check", _TOKEN: "Token request", _LOGIN: "Login renewal"}[url]
    headers = {
        "Accept": "application/json",
        "Referer": HOME_URL,
        "Cache-Control": "no-cache",
    }
    if url != ME_URL:
        headers["Origin"] = HOME_URL.rstrip("/")
        xsrf = session.cookies.get("_xsrf")
        if xsrf:
            headers["x-xsrftoken"] = xsrf
    body = _login_body(session, token) if token else None
    secrets = [
        token or "",
        body or "",
        *(c.value for c in session.cookies.jar if c.value),
    ]
    if body is not None:
        headers.update(
            {
                "Content-Type": "application/x-www-form-urlencoded;charset=UTF-8",
                "x-zse-83": "3_3.0",
            }
        )
    try:
        # Web login uses the encrypted-body transport, not the ordinary
        # API middleware. Keep the same cookie jar for Set-Cookie updates.
        if body is not None:
            headers["x-requested-with"] = "fetch"
            response = Session.request(
                session, "POST", url, headers=headers, data=body, timeout=15, allow_redirects=False
            )
        else:
            response = session.request(
                "GET" if url == ME_URL else "POST", url, headers=headers, timeout=15, allow_redirects=False
            )
    except ZhihuGateError as exc:
        if exc.gate != "risk_control":
            raise RuntimeError(f"{stage} blocked. Check your login.") from None
        status, data = 403, {"message": exc.detail}
    except RequestException:
        raise RuntimeError(f"{stage} failed. Check the connection and login status.") from None
    else:
        status = response.status_code
        try:
            data = response.json()
        except ValueError:
            data = None
    if status != 200 or not isinstance(data, dict) or data.get("error") or data.get("verification"):
        secrets.extend(c.value for c in session.cookies.jar if c.value)
        message = _error_message(data, secrets)
        detail = f": {message}" if message else ""
        raise RuntimeError(f"{stage} failed (HTTP {status}{detail}).")
    return data


def _identity(session: ZhihuSession) -> str:
    user_id = _request(session, ME_URL).get("id")
    if not isinstance(user_id, str) or not user_id:
        raise RuntimeError("Cannot verify the account. Use 'zhihu auth login' if the session expired.")
    return user_id


def _cookies(session: ZhihuSession) -> dict[str, str]:
    values = {}
    for item in session.cookies.jar:
        if item.is_expired() or item.path != "/" or item.domain.lstrip(".") not in {"zhihu.com", "www.zhihu.com"}:
            continue
        if item.name in values and values[item.name] != item.value:
            raise RuntimeError("Conflicting cookies returned. Profile left unchanged.")
        values[item.name] = item.value
    return values


def refresh_headers(headers: dict[str, str]) -> dict[str, str]:
    """Return verified headers without using the active daemon or storing the refresh token."""
    key = next((k for k in headers if k.lower() == "cookie"), "Cookie")
    cookie_header = "; ".join(part.strip() for part in headers.get(key, "").split(";"))
    with ZhihuSession(
        impersonate="chrome",
        headers={"User-Agent": headers.get("User-Agent") or DESKTOP_USER_AGENT},
    ) as session:
        # Never replay a refresh grant or trigger interactive challenge handling.
        session.disabled_challenges = {challenge.name for challenge in registered()}
        seed_cookie_jar(session.cookies.jar, cookie_header)
        original = _cookies(session).get("z_c0")
        if not original:
            raise RuntimeError("No login cookie in this profile. Use 'zhihu auth login' first.")
        try:
            before = _identity(session)
            token = _request(session, _TOKEN).get("refresh_token")
            if not isinstance(token, str) or not token:
                raise RuntimeError("Missing refresh token. Check your login.")
            prior = _cookies(session).get("z_c0")
            _request(session, _LOGIN, token=token)
            renewed = _cookies(session).get("z_c0")
            if not renewed or renewed in (original, prior):
                raise RuntimeError("No new login cookie received. Profile left unchanged.")
            if _identity(session) != before:
                raise RuntimeError("Account changed during refresh. Profile left unchanged.")
            updated = _cookies(session)
            if updated.get("z_c0") != renewed:
                raise RuntimeError("Login cookie changed during verification. Profile left unchanged.")
        except CookieConflict:
            raise RuntimeError("Conflicting session cookies. Profile left unchanged.") from None
    return {
        **headers,
        key: "; ".join(f"{name}={value}" for name, value in updated.items()),
    }
