import click

from zhihu_cli.content.handlers.stats import get_item_stats
from zhihu_cli.output import (
    blank,
    echo,
    error,
    f_bold,
    f_dim,
    f_label,
    f_num,
    f_url,
    print_json,
)


def register_stats(main_group):
    @main_group.command("stats")
    @click.argument("url")
    @click.option("--json", "output_json", is_flag=True, default=False, help="Output as JSON")
    @click.option(
        "--with-details",
        is_flag=True,
        help="Include lifetime shares, views, impressions, likes and period analytics (author only).",
    )
    @click.option(
        "--days",
        type=click.IntRange(min=1),
        help="Include details for the last N days (default 7, including today in Beijing).",
    )
    def stats(
        url: str,
        output_json: bool,
        with_details: bool,
        days: int | None,
    ) -> None:
        """Show engagement summary (赞同/收藏/评论/感谢/喜欢) for a Zhihu post.

        URL can be an article, answer, or pin (想法).

        --days implies --with-details and only changes the period analytics.
        """
        try:
            result = get_item_stats(
                url,
                with_details=with_details or days is not None,
                days=days or 7,
            )
        except ValueError as e:
            error(f"{e}")
            raise SystemExit(1)

        if output_json:
            print_json(result)
            return

        echo(f"  {f_bold(result['title'])}")
        echo(f"  {f_url(result['url'])}")
        blank()
        if "details" in result:
            echo("  累计数据")
        echo(f"  {f_label('赞同 (voteup):')}  {f_num(result['voteup_count'])}")
        echo(f"  {f_label('收藏 (favorite):')} {f_num(result['favlists_count'])}")
        echo(f"  {f_label('评论 (comment):')}  {f_num(result['comment_count'])}")
        for key, label in (("thanks_count", "感谢 (thanks)"), ("like_count", "喜欢 (like)")):
            value = result[key]
            echo(f"  {f_label(label)}  {f_num(value) if value is not None else f_dim('暂无数据')}")
        if "details" in result:
            for key, label in (("pv", "阅读 (pv)"), ("show", "曝光 (show)"), ("share_count", "分享 (share)")):
                value = result[key]
                echo(f"  {f_label(label)}  {f_num(value) if value is not None else f_dim('暂无数据')}")

            details = result["details"]
            echo(f"  创作者数据  {details['start']} ~ {details['end']} (北京时间)")
            for key, label, spec in (
                ("rec_click_rate", "推荐页点击率", ".2%"),
                ("avg_read_duration", "平均阅读时长（秒）", ".2f"),
                ("like", "区间喜欢 (like)", ",d"),
                ("incr_upvote_num", "新增赞同", ",d"),
                ("desc_upvote_num", "减少赞同", ",d"),
                ("incr_like_num", "新增喜欢", ",d"),
                ("desc_like_num", "减少喜欢", ",d"),
            ):
                value = details[key]
                echo(f"  {f_label(label)}  {format(value, spec) if value is not None else f_dim('暂无数据')}")
