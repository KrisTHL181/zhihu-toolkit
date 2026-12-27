"""Check renewal on the client before sending a profile's next request."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from zhihu_cli.content.handlers.cache_manager import cache_manager

_DAY = 86400
_RETRY = 3600


def _cached_days() -> int | None:
    path = cache_manager.cache_dir / "refresh-period.json"
    try:
        if 0 <= time.time() - path.stat().st_mtime < _DAY:
            days = json.loads(path.read_text())
            if type(days) is int and days > 0:
                return days
    except (FileNotFoundError, ValueError):
        pass
    return None


def _server_days() -> int:
    """Read the public client config without sending account cookies."""
    from curl_cffi import requests
    from lxml import html

    response = requests.get("https://www.zhihu.com/signin", impersonate="chrome", timeout=10, allow_redirects=False)
    response.raise_for_status()
    node = html.fromstring(response.content).find(".//script[@id='js-clientConfig']")
    if node is None or not node.text:
        raise ValueError("Missing Zhihu client configuration")
    value = str(json.loads(node.text).get("refreshValidityPeriod"))
    if not value.isascii() or not value.isdecimal() or int(value) <= 0:
        raise ValueError("Invalid server refresh period")
    days = int(value)
    cache_manager._atomic_write(cache_manager.cache_dir / "refresh-period.json", json.dumps(days))
    return days


def _lock(profile: str):
    from filelock import FileLock

    return FileLock(cache_manager.profiles_dir / f".{profile}.refresh.lock", timeout=75)


def _renew(profile: str, original: dict[str, str]) -> dict[str, str]:
    from zhihu_cli.content.handlers.auth_refresh import refresh_headers

    updated = refresh_headers(original)
    cache_manager.replace_profile_headers(profile, original, updated)
    return updated


def refresh_now(profile: str) -> None:
    """Manual renewal ignores scheduling but shares the automatic refresh lock."""
    with _lock(profile):
        _renew(profile, cache_manager.load_headers(profile))


def _eligible(path: Path, retry: Path, policy: str | int) -> bool:
    now = time.time()
    saved = path.stat().st_mtime
    if now - saved < _DAY:
        return False
    minimum = (_cached_days() or 1) if policy == "server" else int(policy)
    if now - saved < minimum * _DAY:
        return False
    try:
        failed = retry.stat().st_mtime
    except FileNotFoundError:
        return True
    return not (saved <= failed <= now < failed + _RETRY)


def _scheduled(profile: str, path: Path, retry: Path) -> dict[str, str]:
    # Recheck after waiting for other clients, including manual refreshes.
    with _lock(profile):
        headers = cache_manager.load_headers(profile)
        policy = cache_manager.get_auto_refresh()
        if policy == "off" or not _eligible(path, retry, policy) or "z_c0=" not in headers.get("Cookie", ""):
            return headers
        try:
            if policy == "server":
                days = _cached_days() or _server_days()
                if time.time() - path.stat().st_mtime < days * _DAY:
                    return headers
            return _renew(profile, headers)
        except Exception:
            # Keep credentials and never log response bodies or transport exceptions.
            retry.touch()
            print(
                f"Automatic refresh failed for '{profile}'. Retrying in an hour. Check the login and refresh policy.",
                file=sys.stderr,
            )
            return headers


def check_refresh(profile: str | None, cookie: str) -> str | None:
    """Return a replacement cookie, including renewals made by another process."""
    if not profile or profile.startswith("_") or not cookie or Path(profile).name != profile:
        return None
    try:
        policy = cache_manager.get_auto_refresh()
        if policy == "off":
            return None
        path = cache_manager.profiles_dir / f"{profile}.json"
        retry = path.with_suffix(".retry")
        if _eligible(path, retry, policy):
            headers = _scheduled(profile, path, retry)
        else:
            headers = cache_manager.load_headers(profile)
        latest = headers.get("Cookie")
        return latest if latest and latest != cookie else None
    except (OSError, ValueError):
        # A transient cache failure must not prevent an ordinary request.
        return None
