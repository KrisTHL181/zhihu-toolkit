"""Tests for the share-tracking URL cleaner."""

from __future__ import annotations

import json

from zhihu_cli.content.handlers.cache_manager import cache_manager
from zhihu_cli.content.handlers.url_clean import strip_share_tracking


def test_strips_share_code_and_utm_psn() -> None:
    """The app's two share parameters are removed from a question link."""
    url = "https://www.zhihu.com/question/2005989142379663699?share_code=hpXv7jG6zeII&utm_psn=2113694364673365481"

    assert strip_share_tracking(url) == "https://www.zhihu.com/question/2005989142379663699"


def test_strips_on_other_zhihu_hosts() -> None:
    """Column and bare-host URLs are cleaned too."""
    assert strip_share_tracking("https://zhuanlan.zhihu.com/p/123?share_code=abc") == "https://zhuanlan.zhihu.com/p/123"
    assert strip_share_tracking("https://zhihu.com/?utm_psn=1") == "https://zhihu.com/"


def test_non_zhihu_host_untouched() -> None:
    """A look-alike or unrelated host keeps its query string."""
    url = "https://example.com/?share_code=abc&utm_psn=1"

    assert strip_share_tracking(url) is url


def test_preserves_remaining_params_and_raw_encoding() -> None:
    """Untouched params keep their order, raw encoding, and the fragment."""
    url = "https://www.zhihu.com/search?q=a%20b&share_code=x&type=content#top"

    assert strip_share_tracking(url) == "https://www.zhihu.com/search?q=a%20b&type=content#top"


def test_preserves_duplicate_params() -> None:
    """Repeated non-tracking keys survive in order."""
    url = "https://www.zhihu.com/x?tag=a&utm_psn=1&tag=b"

    assert strip_share_tracking(url) == "https://www.zhihu.com/x?tag=a&tag=b"


def test_no_tracking_params_returns_input() -> None:
    """A URL with nothing to drop is returned unchanged — same object."""
    url = "https://www.zhihu.com/question/1?foo=1"

    assert strip_share_tracking(url) is url


def test_only_utm_psn() -> None:
    """Either share parameter alone is enough to trigger stripping."""
    assert (
        strip_share_tracking("https://www.zhihu.com/answer/2?utm_psn=2113694364673365481")
        == "https://www.zhihu.com/answer/2"
    )


def test_blank_values_are_still_stripped() -> None:
    """An empty tracking value is removed while the other param remains."""
    assert strip_share_tracking("https://www.zhihu.com/x?share_code=&foo=1") == "https://www.zhihu.com/x?foo=1"


def test_malformed_url_is_returned_unchanged() -> None:
    """A URL urlsplit cannot parse is left to the HTTP layer, not raised here."""
    url = "https://[::1?share_code=x"

    assert strip_share_tracking(url) is url


def test_cache_setting_defaults_true_and_round_trips() -> None:
    """The config getter defaults to on and persists both values."""
    existed = cache_manager.config_file.exists()
    original = cache_manager.get_config()
    try:
        without_key = {k: v for k, v in original.items() if k != "strip_share_tracking"}
        cache_manager._atomic_write(cache_manager.config_file, json.dumps(without_key, indent=2))

        assert cache_manager.get_strip_share_tracking() is True

        cache_manager.set_strip_share_tracking(False)
        assert cache_manager.get_strip_share_tracking() is False

        cache_manager.set_strip_share_tracking(True)
        assert cache_manager.get_strip_share_tracking() is True
    finally:
        if existed:
            cache_manager._atomic_write(cache_manager.config_file, json.dumps(original, indent=2))
        else:
            cache_manager.config_file.unlink(missing_ok=True)
