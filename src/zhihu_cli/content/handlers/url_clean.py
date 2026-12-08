"""Strip share-tracking query parameters from Zhihu URLs.

Links copied out of the Zhihu app carry attribution parameters such as
``share_code`` and ``utm_psn``.  They say nothing about which content is
requested, so sending them to Zhihu only leaks where a link was copied from.
This module removes them while leaving the rest of the query string
byte-for-byte intact.

It is deliberately stdlib-only: :mod:`zhihu_cli.daemon.proxy` imports it, and
that module must stay free of curl_cffi and lxml so the daemon path does not
pay for the heavy session import.
"""

from __future__ import annotations

from urllib.parse import urlsplit, urlunsplit

#: Query parameters the Zhihu app appends to shared links.
SHARE_TRACKING_PARAMS = frozenset({"share_code", "utm_psn"})


def strip_share_tracking(url: str) -> str:
    """Remove share-tracking parameters from a Zhihu URL.

    Only Zhihu hosts are touched: any other host, and any URL without a query
    string, is returned unchanged.  Remaining parameters keep their exact raw
    encoding — the query is split and rejoined as text rather than parsed and
    re-encoded, so ``%20`` never turns into ``+`` and parameter order is
    preserved.

    :param url: The URL to clean.
    :returns: The URL without :data:`SHARE_TRACKING_PARAMS`, or *url* unchanged
        when there is nothing to strip.
    """
    try:
        parts = urlsplit(url)
        hostname = parts.hostname or ""
    except ValueError:
        # A malformed URL is not ours to reject here; let the HTTP layer
        # report it exactly as it did before this helper existed.
        return url
    if not (hostname == "zhihu.com" or hostname.endswith(".zhihu.com")):
        return url
    if not parts.query:
        return url

    kept: list[str] = []
    dropped = False
    for segment in parts.query.split("&"):
        key = segment.split("=", 1)[0]
        if key in SHARE_TRACKING_PARAMS:
            dropped = True
        else:
            kept.append(segment)

    if not dropped:
        return url

    return urlunsplit(parts._replace(query="&".join(kept)))
