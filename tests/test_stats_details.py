import json
from datetime import date

import click
from click.testing import CliRunner

from zhihu_cli.commands.stats import register_stats
from zhihu_cli.content.handlers import stats
from zhihu_cli.creator_tools import stats_content_metrics as metrics
from zhihu_cli.creator_tools.parse_content_datas import _extract_daily_item


def test_details(monkeypatch):
    cli = click.Group()
    register_stats(cli)
    calls = []

    def fetch(item_id, kind, *, start=None, end=None, aggregated=False):
        assert (item_id, kind) == ("456", "answer")
        if start is None:
            assert end is None and aggregated
            calls.append("lifetime")
            return {"like": 42, "share": 12, "pv": 345, "show": 678}
        assert (date.fromisoformat(end) - date.fromisoformat(start)).days == 6
        calls.append(aggregated)
        if aggregated:
            return {"like": 29, "rec_click_rate": 0.099, "avg_read_duration": 25.63}
        return [dict.fromkeys(stats.CHANGE_KEYS, n) for n in (2, 3)]

    monkeypatch.setattr(stats, "fetch_creator_content_metrics", fetch)
    monkeypatch.setattr(stats, "_stats_for_answer", lambda *_: {})
    args = ["stats", "https://www.zhihu.com/question/123/answer/456", "--json"]
    runner = CliRunner()
    assert json.loads(runner.invoke(cli, args).output) == {}
    assert calls == []
    result = runner.invoke(cli, [*args, "--with-details"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert {k: payload[k] for k in ("like_count", "share_count", "pv", "show")} == {
        "like_count": 42,
        "share_count": 12,
        "pv": 345,
        "show": 678,
    }
    details = payload["details"]
    assert calls == [True, False, "lifetime"]
    assert json.loads(runner.invoke(cli, [*args, "--days", "7"]).output) == payload
    help_text = runner.invoke(cli, ["stats", "--help"]).output
    assert "--with-details" in help_text
    assert all(f"--with-{key}" not in help_text for key in ("pv", "show", "like", "share"))
    assert details["like"] == 29
    assert details["rec_click_rate"] == 0.099
    assert details["avg_read_duration"] == 25.63
    assert all(details[k] == 5 for k in stats.CHANGE_KEYS)


def test_missing_and_zero(monkeypatch):
    monkeypatch.setattr(metrics, "_load_asset_titles", dict)
    rows = [
        {"date": "2027-01-01", "pv": 1},
        _extract_daily_item(
            {"p_date": "2027-01-02", "rec_click_rate": 0.123, "avg_read_duration": None, "desc_like_num": 0}
        ),
    ]
    assert stats.sum_changes(rows, "desc_like_num") is None
    assert stats.sum_changes(rows[1:], "desc_like_num") == 0
    daily = metrics._compute_daily_stats(rows, set())
    assert "rec_click_rate" not in daily["daily_aggregate"]
    aggr = metrics._compute_aggr_stats([{"totals": r} for r in rows])
    for report in (daily, aggr):
        values = report["per_metric"]
        assert values["rec_click_rate"]["mean"] == 0.123
        assert values["rec_click_rate"]["sum"] is None
        assert values["desc_like_num"]["count"] == 1
        assert "avg_read_duration" not in values


def test_daily_changes_available_without_aggregate_counts():
    report = metrics._compute_aggr_stats(
        [
            {
                "type": "answer",
                "totals": {"pv": 12, "incr_like_num": None},
                "today": {"incr_like_num": 3, "avg_read_duration": 15.5},
            }
        ]
    )
    assert "incr_like_num" not in report["per_metric"]
    assert report["daily_comparison"]["today"]["incr_like_num"]["sum"] == 3
    assert report["daily_comparison"]["today"]["avg_read_duration"]["sum"] is None


def test_thanks_and_likes_are_independent(monkeypatch):
    counts = stats._extract_stats({"voteup_count": 1650, "thanks_count": 0, "like_count": 29})
    assert counts["thanks_count"] == 0
    assert counts["like_count"] == 29
    assert stats._extract_stats({"thanks_count": 170})["like_count"] is None
    assert stats._extract_stats({"like_count": 29})["thanks_count"] is None
    monkeypatch.setattr(stats, "_stats_for_answer", lambda *_: counts)
    monkeypatch.setattr(stats, "_fetch_creator_aggr", lambda *_: {"like": 0})
    result = stats.get_item_stats("https://www.zhihu.com/question/123/answer/456", with_like=True)
    assert (result["voteup_count"], result["thanks_count"], result["like_count"]) == (1650, 0, 0)
