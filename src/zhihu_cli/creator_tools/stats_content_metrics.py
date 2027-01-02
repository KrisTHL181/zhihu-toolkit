"""Compute and display comprehensive statistics from content_metrics/*.json files.

Handles both daily-list and aggregated formats, mirroring the detection logic
in :mod:`plot_content_metrics`. Both views are shown by default; ``only``
selects daily, aggregated, or both.

Invoked via ``zhihu tools creator stats``.
"""

from __future__ import annotations

import json
import statistics
import unicodedata
from collections import defaultdict

from zhihu_cli.content.assets import load_assets
from zhihu_cli.content.handlers.stats import CHANGE_KEYS, READING_KEYS, sum_changes
from zhihu_cli.creator_tools._format import fmt_num
from zhihu_cli.creator_tools._io import load_json
from zhihu_cli.output import (
    blank,
    divider,
    echo,
    f_bold,
    f_dim,
    f_label,
    f_meta,
    f_num,
    f_title,
    heading,
    info,
    print_json,
    print_table,
    section,
    warning,
)
from zhihu_cli.paths import zhihu_home

DATA_DIR = zhihu_home()
METRICS_DIR = DATA_DIR / "exports" / "content_metrics"
ASSETS_FILE = DATA_DIR / "exports" / "all_assets_list.json"


def _load_asset_titles() -> dict[tuple[str, str], str]:
    """Load a ``(type, id) → title`` map from the scraped asset list.

    The metrics filenames only carry the content ID, so titles are looked up
    in ``exports/all_assets_list.json`` (written by ``zhihu scrape``).

    :returns: Mapping of ``(content type, content id)`` to its title; empty
        when the asset list is missing or unreadable.
    """
    try:
        assets = load_assets(ASSETS_FILE)
    except (json.JSONDecodeError, OSError, ValueError):
        return {}
    titles: dict[tuple[str, str], str] = {}
    for asset in assets:
        title = asset.get("title")
        if not title:
            continue
        titles[(asset["type"], asset["id"])] = str(title)
    return titles


def _metrics_stem(file_stem: str) -> str:
    """Strip the metrics filename prefix and ``.json`` suffix.

    Daily files are named ``metrics_full_<type>_<id>.json`` and aggregated
    files ``metrics_aggr_<type>_<id>.json``; both prefixes are accepted so
    pre-existing files keep working.

    :param file_stem: Metrics filename, with or without its ``.json`` suffix.
    :returns: The ``<type>_<id>`` portion of the filename.
    """
    return file_stem.removeprefix("metrics_full_").removeprefix("metrics_aggr_").removesuffix(".json")


def _title_for_file(file_stem: str, titles: dict[tuple[str, str], str]) -> str:
    """Resolve the title for a metrics filename.

    :param file_stem: Metrics filename, with or without its ``.json`` suffix.
    :param titles: Mapping returned by :func:`_load_asset_titles`.
    :returns: The content title, or an empty string when it is unknown.
    """
    content_type, _, content_id = _metrics_stem(file_stem).partition("_")
    return titles.get((content_type, content_id), "")


# ── metric definitions (mirrors plot_content_metrics.py) ────────────────────

METRIC_KEYS = ["pv", "show", "upvote", "like", "collect", "comment", "share"]

METRIC_LABELS: dict[str, str] = {
    "pv": "PV",
    "show": "Show",
    "upvote": "Upvote",
    "like": "Like",
    "collect": "Collect",
    "comment": "Comment",
    "share": "Share",
}

EXTRA_METRIC_KEYS = [
    *READING_KEYS,
    *CHANGE_KEYS,
    "play",
    "new_follow_uv",
    "follower_conversion_rate",
    "pageshow_uv",
    "positive_interact_rate",
    "re_pin",
    "finish_read_percent",
    "positive_interact_percent",
    "follower_translate",
]

EXTRA_METRIC_LABELS: dict[str, str] = {
    "rec_click_rate": "Rec CTR (ratio)",
    "avg_read_duration": "Avg read (s)",
    "incr_upvote_num": "Upvotes added",
    "desc_upvote_num": "Upvotes removed",
    "incr_like_num": "Likes added",
    "desc_like_num": "Likes removed",
    "play": "Play",
    "new_follow_uv": "New Follow UV",
    "follower_conversion_rate": "Follow Conv Rate",
    "pageshow_uv": "Page Show UV",
    "positive_interact_rate": "Pos. Interact Rate",
    "re_pin": "Re-Pin",
    "finish_read_percent": "Finish Read %",
    "positive_interact_percent": "Pos. Interact %",
    "follower_translate": "Follow Translate",
}

ALL_METRIC_KEYS = METRIC_KEYS + EXTRA_METRIC_KEYS

# Fields that can be rebuilt by summing a content's daily records. Ratios are
# excluded (positive_interact_rate is rebuilt separately as a PV-weighted
# average), and so are UV/advanced metrics: new_follow_uv and
# pageshow_uv are never additive, while the daily endpoint does not return
# advanced data at all. new_follow_uv / follower_conversion_rate are also
# always 0 in practice, so there is nothing to rebuild.
SYNTH_ADDITIVE_KEYS = ["pv", "show", "play", "upvote", "like", "collect", "comment", "share", "re_pin"]

# ── format detection (same logic as plot_content_metrics.py) ────────────────


def _is_aggr_format(data: object) -> bool:
    """Return True if the loaded JSON is in --aggr format (dict with 'totals' key)."""
    return isinstance(data, dict) and "totals" in data


def _is_daily_list(data: object) -> bool:
    """Return True if the loaded JSON is a list of daily records (each with a 'date' field)."""
    return isinstance(data, list) and len(data) > 0 and isinstance(data[0], dict) and "date" in data[0]


# ── stats helpers ───────────────────────────────────────────────────────────


def _compute_stats(values: list[float]) -> dict:
    """Compute descriptive statistics for a list of numeric values.

    :param values: List of numeric values (must be non-empty).
    :returns: Dict with count, sum, mean, median, std, min, max, q1, q3.
    """
    n = len(values)
    sorted_vals = sorted(values)
    return {
        "count": n,
        "sum": sum(values),
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "std": statistics.stdev(values) if n >= 2 else 0.0,
        "min": sorted_vals[0],
        "max": sorted_vals[-1],
        "q1": sorted_vals[n // 4] if n >= 4 else sorted_vals[0],
        "q3": sorted_vals[3 * n // 4] if n >= 4 else sorted_vals[-1],
    }


def _is_integer_metric(key: str) -> bool:
    """Return True if the metric is naturally an integer (count-based).

    :param key: Metric key name.
    """
    return key not in (
        *READING_KEYS,
        "positive_interact_rate",
        "finish_read_percent",
        "positive_interact_percent",
        "follower_conversion_rate",
    )


def _clip_title(title: str, max_width: int = 60) -> str:
    """Shorten a title to at most ``max_width`` terminal columns.

    East-Asian wide characters count as two columns, so CJK titles are
    clipped before they wrap the ranking lines.

    :param title: The original title.
    :param max_width: Maximum display width, including the trailing ellipsis.
    :returns: The title, truncated with ``…`` when it is too long.
    """
    width = 0
    for idx, char in enumerate(title):
        width += 2 if unicodedata.east_asian_width(char) in ("W", "F") else 1
        if width > max_width - 1:
            return title[:idx] + "…"
    return title


# ── daily-format stats ─────────────────────────────────────────────────────


def _metric_stats(key: str, values: list[float]) -> dict:
    stats = _compute_stats(values)
    if key in READING_KEYS:
        stats["sum"] = None
    return stats


def _compute_daily_stats(daily_records: list[dict], daily_source_files: set[str]) -> dict:
    """Compute comprehensive statistics from daily-format records.

    :param daily_records: Flat list of individual daily metric dicts.
    :param daily_source_files: Set of source file names.
    :returns: Nested dict with all computed statistics.
    """
    # ── determine which metric keys are actually present ─────────────────
    present_metrics = [k for k in ALL_METRIC_KEYS if any(r.get(k) is not None for r in daily_records)]

    # ── overview ────────────────────────────────────────────────────────
    dates = sorted({r["date"] for r in daily_records if r.get("date")})
    types = sorted({r.get("type", "?") for r in daily_records})

    # Group records by type for per-type breakdown
    type_records: dict[str, list[dict]] = defaultdict(list)
    for r in daily_records:
        type_records[r.get("type", "?")].append(r)

    # ── per-metric stats (across ALL individual daily records) ───────────
    per_metric: dict[str, dict] = {}
    for key in present_metrics:
        values = [float(r[key]) for r in daily_records if r.get(key) is not None]
        per_metric[key] = _metric_stats(key, values)

    # ── daily aggregate stats (sum per day → stats on those daily totals)
    additive = [k for k in present_metrics if k not in READING_KEYS]
    daily_agg: dict[str, list[float]] = defaultdict(list)
    date_values: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for r in daily_records:
        d = r["date"]
        for key in additive:
            if r.get(key) is not None:
                date_values[d][key] += float(r[key])

    for d in dates:
        for key in additive:
            if key in date_values[d]:
                daily_agg[key].append(date_values[d][key])

    daily_stats: dict[str, dict] = {}
    for key in additive:
        vals = daily_agg[key]
        if not vals:
            continue
        nonzero = [v for v in vals if v > 0]
        daily_stats[key] = {
            **_compute_stats(vals),
            "nonzero_days": len(nonzero),
        }

    # ── per-type breakdown ───────────────────────────────────────────────
    type_stats: dict[str, dict] = {}
    for ctype, recs in type_records.items():
        type_metric_stats: dict[str, dict] = {}
        for key in present_metrics:
            values = [float(r[key]) for r in recs if r.get(key) is not None]
            if values:
                type_metric_stats[key] = _metric_stats(key, values)
        type_stats[ctype] = {
            "record_count": len(recs),
            "metrics": type_metric_stats,
        }

    # ── top content (re-read files for per-file totals) ──────────────────
    file_sums: list[dict] = []
    for fp_stem in sorted(daily_source_files):
        fp = METRICS_DIR / fp_stem
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if not isinstance(data, list):
            continue
        item_sum: dict[str, float] = {}
        item_type = "?"
        for r in data:
            item_type = r.get("type", item_type)
            for key in additive:
                if key not in CHANGE_KEYS:
                    item_sum[key] = item_sum.get(key, 0) + float(r.get(key, 0) or 0)
        for key in CHANGE_KEYS:
            if (total := sum_changes(data, key)) is not None:
                item_sum[key] = total
        item_sum["_type"] = item_type
        item_sum["_file"] = fp_stem
        item_sum["_records"] = len(data)
        file_sums.append(item_sum)

    # top/bottom N per metric
    top_n = 10
    titles = _load_asset_titles()
    top_content: dict[str, list[dict]] = {}
    for key in additive:
        sorted_items = sorted(file_sums, key=lambda x: x.get(key, 0), reverse=True)
        top_content[key] = [
            {
                "file": it["_file"],
                "title": _title_for_file(it["_file"], titles),
                "type": it["_type"],
                "value": it.get(key, 0),
                "records": it["_records"],
            }
            for it in sorted_items[:top_n]
            if it.get(key, 0) > 0
        ]

    # ── assemble result ──────────────────────────────────────────────────
    return {
        "format": "daily",
        "file_count": len(daily_source_files),
        "record_count": len(daily_records),
        "date_range": {"start": dates[0] if dates else None, "end": dates[-1] if dates else None},
        "content_types": {t: len(type_records[t]) for t in types},
        "per_metric": per_metric,
        "daily_aggregate": daily_stats,
        "per_type": type_stats,
        "top_content": top_content,
    }


# ── aggr-format stats ──────────────────────────────────────────────────────


def _compute_aggr_stats(aggr_files: list[dict]) -> dict:
    """Compute statistics from aggregated-format files.

    :param aggr_files: List of parsed --aggr JSON dicts.
    :returns: Nested dict with all computed statistics.
    """
    present_metrics = [k for k in ALL_METRIC_KEYS if any(af.get("totals", {}).get(k) is not None for af in aggr_files)]

    # ── per-metric stats from totals ─────────────────────────────────────
    metric_values: dict[str, list[float]] = defaultdict(list)
    type_values: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    yesterday_vals: dict[str, list[float]] = defaultdict(list)
    today_vals: dict[str, list[float]] = defaultdict(list)
    has_daily_detail = False
    type_counts: dict[str, int] = defaultdict(int)

    for af in aggr_files:
        totals = af.get("totals", {})
        ctype = totals.get("type") or af.get("type") or _infer_type_from_name(af.get("name", ""))

        type_counts[ctype] += 1
        for key in present_metrics:
            if totals.get(key) is None:
                continue
            val = float(totals[key])
            metric_values[key].append(val)
            type_values[ctype][key].append(val)

        # yesterday / today
        for tag, collector in [("yesterday", yesterday_vals), ("today", today_vals)]:
            day = af.get(tag)
            if day and isinstance(day, dict):
                has_daily_detail = True
                for key in ALL_METRIC_KEYS:
                    if day.get(key) is not None:
                        collector[key].append(float(day[key]))

    # ── per-metric stats ─────────────────────────────────────────────────
    per_metric = {}
    for key in present_metrics:
        vals = metric_values[key]
        if vals:
            per_metric[key] = _metric_stats(key, vals)

    # ── per-type breakdown ───────────────────────────────────────────────
    type_stats = {}
    for ctype, tm in type_values.items():
        type_metric_stats = {}
        for key in present_metrics:
            vals = tm[key]
            if vals:
                type_metric_stats[key] = _metric_stats(key, vals)
        type_stats[ctype] = {
            "item_count": type_counts[ctype],
            "metrics": type_metric_stats,
        }

    # ── yesterday / today summary ────────────────────────────────────────
    daily_comparison = {}
    if has_daily_detail:
        for tag, collector in [("yesterday", yesterday_vals), ("today", today_vals)]:
            daily_comparison[tag] = {}
            for key, vals in collector.items():
                if vals:
                    daily_comparison[tag][key] = {
                        "sum": None if key in READING_KEYS else sum(vals),
                        "mean": statistics.mean(vals) if vals else 0,
                    }

    return {
        "format": "aggr",
        "file_count": len(aggr_files),
        "content_types": dict(type_counts),
        "per_metric": per_metric,
        "per_type": type_stats,
        "daily_comparison": daily_comparison,
    }


def _infer_type_from_name(name: str) -> str:
    """Infer content type from file stem fragment.

    :param name: Fragment like ``answer_123456789`` or ``pin_987654321``.
    """
    for ct in ("answer", "article", "pin"):
        if ct in name:
            return ct
    return "?"


# ── display helpers ────────────────────────────────────────────────────────


def _display_daily_stats(stats: dict, merged: bool = False) -> None:
    """Print a styled terminal report for daily-format statistics.

    :param stats: Result dict from :func:`_compute_daily_stats`.
    :param merged: If True, another section follows this report, so use the
        plain report title instead of the ``(Daily)`` variant.
    """
    heading("Content Metrics Statistics" if merged else "Content Metrics Statistics (Daily)")

    # ── overview ─────────────────────────────────────────────────────────
    section("Overview")
    echo(f"  {f_label('Files:')}    {f_num(stats['file_count'])}")
    rec_count = f"{stats['record_count']:,}"
    echo(f"  {f_label('Records:')}  {f_num(rec_count)}")
    dr = stats["date_range"]
    echo(f"  {f_label('Period:')}   {f_num(dr['start'])} {f_dim('→')} {f_num(dr['end'])}")
    echo(f"  {f_label('Types:')}    {', '.join(f'{t}={f_num(n)}' for t, n in stats['content_types'].items())}")

    # ── per-metric summary table ─────────────────────────────────────────
    section("Per-Metric Summary (individual daily records)")
    per_metric = stats["per_metric"]
    columns = ["Metric", "Count", "Sum", "Mean", "Median", "Std", "Q1", "Q3", "Min", "Max"]
    rows: list[list[str]] = []
    for key in METRIC_KEYS:
        if key not in per_metric:
            continue
        s = per_metric[key]
        is_int = _is_integer_metric(key)
        rows.append(
            [
                METRIC_LABELS[key],
                fmt_num(s["count"]),
                "—" if s["sum"] is None else fmt_num(s["sum"], is_int),
                fmt_num(s["mean"], is_int),
                fmt_num(s["median"], is_int),
                fmt_num(s["std"], is_int),
                fmt_num(s["q1"], is_int),
                fmt_num(s["q3"], is_int),
                fmt_num(s["min"], is_int),
                fmt_num(s["max"], is_int),
            ]
        )
    print_table(title=None, columns=columns, rows=rows)

    # ── extra metrics ────────────────────────────────────────────────────
    extra_present = [k for k in EXTRA_METRIC_KEYS if k in per_metric]
    if extra_present:
        section("Extended Metrics")
        ext_columns = ["Metric", "Count", "Sum", "Mean", "Median", "Std", "Q1", "Q3", "Min", "Max"]
        ext_rows: list[list[str]] = []
        for key in extra_present:
            s = per_metric[key]
            is_int = _is_integer_metric(key)
            ext_rows.append(
                [
                    EXTRA_METRIC_LABELS.get(key, key),
                    fmt_num(s["count"]),
                    "—" if s["sum"] is None else fmt_num(s["sum"], is_int),
                    fmt_num(s["mean"], is_int),
                    fmt_num(s["median"], is_int),
                    fmt_num(s["std"], is_int),
                    fmt_num(s["q1"], is_int),
                    fmt_num(s["q3"], is_int),
                    fmt_num(s["min"], is_int),
                    fmt_num(s["max"], is_int),
                ]
            )
        print_table(title=None, columns=ext_columns, rows=ext_rows)

    # ── daily aggregate stats ────────────────────────────────────────────
    section("Daily Aggregate Stats (summed across all content per day)")
    daily_stats = stats["daily_aggregate"]
    da_columns = [
        "Metric",
        "Days",
        "NonZero",
        "Daily Mean",
        "Daily Median",
        "Daily Std",
        "Daily Q1",
        "Daily Q3",
        "Best Day",
        "Worst Day",
    ]
    da_rows: list[list[str]] = []
    for key in METRIC_KEYS:
        if key not in daily_stats:
            continue
        s = daily_stats[key]
        is_int = _is_integer_metric(key)
        da_rows.append(
            [
                METRIC_LABELS[key],
                fmt_num(s["count"]),
                fmt_num(s["nonzero_days"]),
                fmt_num(s["mean"], is_int),
                fmt_num(s["median"], is_int),
                fmt_num(s["std"], is_int),
                fmt_num(s["q1"], is_int),
                fmt_num(s["q3"], is_int),
                fmt_num(s["max"], is_int),
                fmt_num(s["min"], is_int),
            ]
        )
    print_table(title=None, columns=da_columns, rows=da_rows)

    # ── per-type breakdown ───────────────────────────────────────────────
    section("Per-Type Breakdown (total sum per content type)")
    type_stats = stats["per_type"]
    pt_columns = ["Metric"] + [f"{t}\n({type_stats[t]['record_count']} recs)" for t in sorted(type_stats)]
    # Build rows per metric
    all_types = sorted(type_stats.keys())
    first_metrics = next(iter(type_stats.values()))["metrics"]
    pt_rows: list[list[str]] = []
    for key in METRIC_KEYS:
        if key not in first_metrics:
            continue
        is_int = _is_integer_metric(key)
        row = [METRIC_LABELS[key]]
        for t in all_types:
            ms = type_stats[t]["metrics"].get(key, {})
            row.append(fmt_num(ms.get("sum", 0), is_int))
        pt_rows.append(row)
    print_table(title=None, columns=pt_columns, rows=pt_rows)

    # ── top content ──────────────────────────────────────────────────────
    section("Top Content by Metric")
    top_content = stats["top_content"]
    for key in METRIC_KEYS:
        if key not in top_content or not top_content[key]:
            continue
        items = top_content[key]
        echo(f"\n  {f_bold(METRIC_LABELS[key])}:")
        for i, item in enumerate(items[:5]):
            short_name = _metrics_stem(item["file"])
            title = _clip_title(item.get("title") or "")
            label = f_title(title) if title else f_meta(short_name)
            item_type = item["type"]
            item_recs = item["records"]
            val_str = fmt_num(item["value"], _is_integer_metric(key))
            echo(f"    {f_dim(f'{i + 1}.')} {f_num(val_str)}  {label}  {f_meta(f'({item_type}, {item_recs} days)')}")

    blank()
    divider()
    record_count = stats["record_count"]
    echo(f"  {f_label('Data source:')} {f_num(stats['file_count'])} files, {f_num(f'{record_count:,}')} daily records")


def _display_aggr_stats(stats: dict, synthesized: bool = False, merged: bool = False) -> None:
    """Print a styled terminal report for aggregated-format statistics.

    :param stats: Result dict from :func:`_compute_aggr_stats`.
    :param synthesized: If True, the data was synthesized from daily files.
    :param merged: If True, append a "Lifetime Totals" section to an existing
        report instead of printing a standalone report.
    """
    if merged:
        section("Lifetime Totals (Aggregated)")
    else:
        heading("Content Metrics Statistics (Aggregated)")

    note_shown = False
    if synthesized:
        info("Derived from daily time-series files (additive metrics; positive_interact_rate is PV-weighted).")
        note_shown = True
        omitted = stats.get("scan_summary", {}).get("omitted_fields", [])
        if omitted:
            info(f"Not derivable from daily files, omitted: {', '.join(omitted)}")
    elif not merged:
        warning("Data was fetched with --aggr (lifetime totals, no daily time-series).")
        info("For richer daily statistics, re-fetch without --aggr:  zhihu tools creator metrics")
        note_shown = True
    if not merged or note_shown:
        blank()

    # ── overview ─────────────────────────────────────────────────────────
    if not merged:
        section("Overview")
        echo(f"  {f_label('Files:')}  {f_num(stats['file_count'])}")
        echo(f"  {f_label('Types:')}  {', '.join(f'{t}={f_num(n)}' for t, n in stats['content_types'].items())}")

    # ── per-metric summary ───────────────────────────────────────────────
    section("Per-Metric Summary (lifetime totals per content item)")
    per_metric = stats["per_metric"]
    columns = ["Metric", "Items", "Sum", "Mean", "Median", "Std", "Q1", "Q3", "Min", "Max"]
    rows: list[list[str]] = []
    for key in METRIC_KEYS:
        if key not in per_metric:
            continue
        s = per_metric[key]
        is_int = _is_integer_metric(key)
        rows.append(
            [
                METRIC_LABELS[key],
                fmt_num(s["count"]),
                "—" if s["sum"] is None else fmt_num(s["sum"], is_int),
                fmt_num(s["mean"], is_int),
                fmt_num(s["median"], is_int),
                fmt_num(s["std"], is_int),
                fmt_num(s["q1"], is_int),
                fmt_num(s["q3"], is_int),
                fmt_num(s["min"], is_int),
                fmt_num(s["max"], is_int),
            ]
        )
    print_table(title=None, columns=columns, rows=rows)

    # ── extra metrics ────────────────────────────────────────────────────
    extra_present = [k for k in EXTRA_METRIC_KEYS if k in per_metric]
    if extra_present:
        section("Extended Metrics")
        ext_columns = ["Metric", "Items", "Sum", "Mean", "Median", "Std", "Q1", "Q3", "Min", "Max"]
        ext_rows: list[list[str]] = []
        for key in extra_present:
            s = per_metric[key]
            is_int = _is_integer_metric(key)
            ext_rows.append(
                [
                    EXTRA_METRIC_LABELS.get(key, key),
                    fmt_num(s["count"]),
                    "—" if s["sum"] is None else fmt_num(s["sum"], is_int),
                    fmt_num(s["mean"], is_int),
                    fmt_num(s["median"], is_int),
                    fmt_num(s["std"], is_int),
                    fmt_num(s["q1"], is_int),
                    fmt_num(s["q3"], is_int),
                    fmt_num(s["min"], is_int),
                    fmt_num(s["max"], is_int),
                ]
            )
        print_table(title=None, columns=ext_columns, rows=ext_rows)

    # ── per-type breakdown ───────────────────────────────────────────────
    type_stats = stats["per_type"]
    if len(type_stats) > 1:
        section("Per-Type Breakdown (total sum per content type)")
        all_types = sorted(type_stats.keys())
        first_metrics = next(iter(type_stats.values()))["metrics"]
        pt_columns = ["Metric"] + [f"{t}\n({type_stats[t]['item_count']} items)" for t in all_types]
        pt_rows: list[list[str]] = []
        for key in METRIC_KEYS:
            if key not in first_metrics:
                continue
            is_int = _is_integer_metric(key)
            row = [METRIC_LABELS[key]]
            for t in all_types:
                ms = type_stats[t]["metrics"].get(key, {})
                row.append(fmt_num(ms.get("sum", 0), is_int))
            pt_rows.append(row)
        print_table(title=None, columns=pt_columns, rows=pt_rows)

    # ── yesterday / today comparison ─────────────────────────────────────
    daily_comparison = stats.get("daily_comparison", {})
    if daily_comparison:
        section("Yesterday / Today Comparison")
        yt_columns = ["Metric", "Yesterday Sum", "Yesterday Mean", "Today Sum", "Today Mean"]
        yt_rows: list[list[str]] = []
        for key in (*METRIC_KEYS, *READING_KEYS, *CHANGE_KEYS):
            y = daily_comparison.get("yesterday", {}).get(key, {})
            t = daily_comparison.get("today", {}).get(key, {})
            if not y and not t:
                continue
            is_int = _is_integer_metric(key)
            yt_rows.append(
                [
                    METRIC_LABELS.get(key) or EXTRA_METRIC_LABELS[key],
                    fmt_num(y["sum"], is_int) if y.get("sum") is not None else "—",
                    fmt_num(y["mean"], is_int) if y.get("mean") is not None else "—",
                    fmt_num(t["sum"], is_int) if t.get("sum") is not None else "—",
                    fmt_num(t["mean"], is_int) if t.get("mean") is not None else "—",
                ]
            )
        if yt_rows:
            print_table(title=None, columns=yt_columns, rows=yt_rows)

    blank()
    divider()
    echo(f"  {f_label('Data source:')} {f_num(stats['file_count'])} aggregated files")


# ── main entry point ───────────────────────────────────────────────────────


def _synthesize_aggr_totals(daily_source_files: set[str]) -> tuple[dict | None, list[str]]:
    """Rebuild aggregated-format totals from daily time-series files.

    Only additive counters are summed. ``positive_interact_rate`` is rebuilt
    as the PV-weighted average Zhihu itself uses; rate/UV/advanced fields that
    cannot be derived from daily records are omitted rather than reported as
    sums.

    :param daily_source_files: Filenames of daily-format metrics files.
    :returns: ``(stats, omitted_fields)``, where ``stats`` is None when no
        file could be read.
    """
    synth_aggr: list[dict] = []
    for fp_stem in sorted(daily_source_files):
        fp = METRICS_DIR / fp_stem
        try:
            raw = json.loads(fp.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if not isinstance(raw, list) or not raw:
            continue
        ctype = raw[0].get("type", "?")
        totals: dict[str, float] = dict.fromkeys(SYNTH_ADDITIVE_KEYS, 0.0)
        rate_num = 0.0
        pv_total = 0.0
        for rec in raw:
            pv = float(rec.get("pv", 0) or 0)
            pv_total += pv
            rate_num += float(rec.get("positive_interact_rate", 0) or 0) * pv
            for k in SYNTH_ADDITIVE_KEYS:
                totals[k] += float(rec.get(k, 0) or 0)
        totals["positive_interact_rate"] = rate_num / pv_total if pv_total else 0.0
        for key in CHANGE_KEYS:
            if (total := sum_changes(raw, key)) is not None:
                totals[key] = total
        synth_aggr.append(
            {
                "name": _metrics_stem(fp_stem),
                "type": ctype,
                "totals": totals,
            }
        )
    if not synth_aggr:
        return None, []
    omitted = [k for k in ALL_METRIC_KEYS if not any(k in af["totals"] for af in synth_aggr)]
    return _compute_aggr_stats(synth_aggr), omitted


def compute_and_display_stats(output_json: bool = False, only: str = "both") -> None:
    """Scan all content_metrics JSON files, compute statistics, and display them.

    Daily time-series and aggregated lifetime totals can be shown together or
    independently. Both views are produced by default: the daily report is
    followed by a "Lifetime Totals" section, which prefers aggregated-format
    files and falls back to synthesizing totals from the daily files.

    :param output_json: If True, output a ``{"daily": ..., "aggr": ...}`` JSON
        object instead of styled terminal output.
    :param only: Which view to produce — ``"daily"``, ``"aggr"`` or ``"both"``
        (the default).
    :raises: ValueError if ``only`` is not one of the accepted values.
    """
    if only not in ("daily", "aggr", "both"):
        raise ValueError(f"only must be 'daily', 'aggr' or 'both', got {only!r}")
    if not METRICS_DIR.exists():
        if output_json:
            print_json({"error": "metrics directory not found", "path": str(METRICS_DIR)})
        else:
            warning(f"Metrics directory not found: {METRICS_DIR}")
            info("Run first: zhihu tools creator metrics")
        return

    json_files = sorted(METRICS_DIR.glob("*.json"))
    if not json_files:
        if output_json:
            print_json({"error": "no JSON files found", "path": str(METRICS_DIR)})
        else:
            warning(f"No JSON files found in: {METRICS_DIR}")
            info("Run first: zhihu tools creator metrics")
        return

    # ── load and categorise all files ────────────────────────────────────
    aggr_files: list[dict] = []
    daily_records: list[dict] = []
    daily_source_files: set[str] = set()
    unknown_files: list[str] = []

    for fp in json_files:
        try:
            data = load_json(fp)
        except (json.JSONDecodeError, OSError) as exc:
            if not output_json:
                warning(f"Failed to read {fp.name}: {exc}")
            continue

        if _is_aggr_format(data):
            aggr_files.append({"name": _metrics_stem(fp.stem), **data})
        elif _is_daily_list(data):
            daily_source_files.add(fp.name)
            for record in data:
                if record.get("date"):
                    daily_records.append(record)
        else:
            unknown_files.append(fp.name)

    # ── determine primary data source ────────────────────────────────────
    if not daily_records and not aggr_files:
        if output_json:
            print_json({"error": "no valid data found", "unknown_files": unknown_files})
        else:
            warning("No valid daily or aggregated data found.")
            info("Run first: zhihu tools creator metrics")
        return

    want_daily = only in ("daily", "both")
    want_aggr = only in ("aggr", "both")

    daily_stats = _compute_daily_stats(daily_records, daily_source_files) if want_daily and daily_records else None

    aggr_stats: dict | None = None
    aggr_synthesized = False
    aggr_omitted: list[str] = []
    if want_aggr:
        if aggr_files:
            aggr_stats = _compute_aggr_stats(aggr_files)
        elif daily_source_files:
            aggr_stats, aggr_omitted = _synthesize_aggr_totals(daily_source_files)
            aggr_synthesized = aggr_stats is not None

    if only == "daily" and daily_stats is None:
        if output_json:
            print_json({"error": "no daily data found", "unknown_files": unknown_files})
        else:
            warning("No daily time-series files found.")
            info("Run first: zhihu tools creator metrics")
        return
    if only == "aggr" and aggr_stats is None:
        if output_json:
            print_json({"error": "no data to aggregate", "unknown_files": unknown_files})
        else:
            warning("No data available for aggregation.")
        return

    # ── scan summaries ───────────────────────────────────────────────────
    base_scan = {
        "total_files": len(json_files),
        "daily_files": len(daily_source_files),
        "daily_records": len(daily_records),
        "aggr_files": len(aggr_files),
        "unknown_files": len(unknown_files),
    }
    if unknown_files:
        base_scan["unknown_file_names"] = unknown_files[:20]
    if daily_stats is not None:
        daily_stats["scan_summary"] = {**base_scan, "mode": "daily"}
    if aggr_stats is not None:
        aggr_stats["scan_summary"] = {
            **base_scan,
            "mode": "aggr",
            "note": (
                "Synthesized from daily files (additive metrics + PV-weighted positive_interact_rate)."
                if aggr_synthesized
                else "Used pre-existing aggr-format files on disk."
            ),
        }
        if aggr_omitted:
            aggr_stats["scan_summary"]["omitted_fields"] = aggr_omitted

    # ── JSON output ──────────────────────────────────────────────────────
    if output_json:
        if only == "both":
            print_json({"daily": daily_stats, "aggr": aggr_stats})
        elif only == "daily":
            print_json({"daily": daily_stats})
        else:
            print_json({"aggr": aggr_stats})
        return

    # ── status line ──────────────────────────────────────────────────────
    info(
        f"Scanned {len(json_files)} files → "
        f"{len(daily_source_files)} daily ({len(daily_records):,} records), "
        f"{len(aggr_files)} aggregated"
    )
    if unknown_files:
        warning(f"Skipped {len(unknown_files)} unknown-format files")

    # ── dispatch to display ──────────────────────────────────────────────
    if daily_stats is not None:
        _display_daily_stats(daily_stats, merged=only == "both" and aggr_stats is not None)
        if aggr_stats is not None:
            _display_aggr_stats(aggr_stats, synthesized=aggr_synthesized, merged=only == "both")
    elif aggr_stats is not None:
        if only == "both":
            warning("Daily time-series files not found; showing aggregated data only.")
            info("Run: zhihu tools creator metrics")
        _display_aggr_stats(aggr_stats, synthesized=aggr_synthesized)
