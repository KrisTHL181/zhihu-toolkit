"""Offline tests for ``browse --images`` and the shared image helpers."""

from __future__ import annotations

import base64
import io
import json

import click
import pytest
from click.testing import CliRunner
from PIL import Image

from zhihu_cli.commands import browse as browse_module
from zhihu_cli.content.handlers import images

ANSWER_URL = "https://www.zhihu.com/question/1/answer/2"

#: A one-pixel PNG, enough for hooks that only transport the bytes.
_PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


def _image_bytes(
    size: tuple[int, int],
    mode: str = "RGB",
    color: float | tuple[float, ...] | str | None = (255, 0, 0),
) -> bytes:
    """Encode a generated Pillow image as PNG bytes.

    :param size: Image dimensions.
    :param mode: Pillow mode.
    :param color: Fill color, matching the mode's bands.
    :returns: PNG bytes.
    """
    buffer = io.BytesIO()
    Image.new(mode, size, color).save(buffer, format="PNG")
    return buffer.getvalue()


# ── extract_markdown_image_urls ────────────────────────────────────────────


def test_extract_markdown_image_urls_order_dedupe_and_alt() -> None:
    """Markdown and HTML refs keep document order, alt text, and unique URLs."""
    markdown = "\n".join(
        [
            "![first](https://pic1.zhimg.com/a.jpg)",
            '<img src="https://pic2.zhimg.com/b.png" alt="bee">',
            "![again](https://pic1.zhimg.com/a.jpg)",
            "![other](https://pic3.zhimg.com/c.gif)",
        ]
    )

    assert images.extract_markdown_image_urls(markdown) == [
        ("https://pic1.zhimg.com/a.jpg", "first"),
        ("https://pic2.zhimg.com/b.png", "bee"),
        ("https://pic3.zhimg.com/c.gif", "other"),
    ]


def test_extract_markdown_image_urls_rejects_non_zhihu_hosts() -> None:
    """Only Zhihu hosts survive, so the authenticated session cannot be aimed elsewhere."""
    markdown = "\n".join(
        [
            "![evil](https://evil.example/x.png)",
            "![lookalike](https://zhimg.com.evil.example/y.png)",
            "![bare](https://zhimg.com/z.png)",
            "![relative](/assets/local.png)",
            "![data](data:image/png;base64,AAAA)",
        ]
    )

    assert images.extract_markdown_image_urls(markdown) == [("https://zhimg.com/z.png", "bare")]


# ── transcode_for_llm ──────────────────────────────────────────────────────


def test_transcode_for_llm_shrinks_large_image() -> None:
    """A photo is scaled to ``max_side`` and re-encoded as JPEG."""
    attachment = images.ImageAttachment(
        url="https://pic1.zhimg.com/big.png",
        data=_image_bytes((3000, 1000)),
        mime="image/png",
    )

    result = images.transcode_for_llm(attachment, max_side=200)

    assert result is not None
    assert result.mime == "image/jpeg"
    with Image.open(io.BytesIO(result.data)) as decoded:
        assert max(decoded.size) == 200


def test_transcode_for_llm_keeps_alpha_as_png() -> None:
    """An image with transparency stays PNG."""
    attachment = images.ImageAttachment(
        url="https://pic1.zhimg.com/alpha.png",
        data=_image_bytes((100, 100), "RGBA", (255, 0, 0, 128)),
        mime="image/png",
    )

    result = images.transcode_for_llm(attachment, min_side=64)

    assert result is not None
    assert result.mime == "image/png"


def test_transcode_for_llm_rejects_tiny_image() -> None:
    """An icon below ``min_side`` is dropped when a minimum is set."""
    attachment = images.ImageAttachment(
        url="https://pic1.zhimg.com/tiny.png",
        data=_image_bytes((10, 10)),
        mime="image/png",
    )

    assert images.transcode_for_llm(attachment, min_side=64) is None


def test_transcode_for_llm_rejects_undecodable_bytes() -> None:
    """An anti-hotlink HTML page behind an image URL decodes to None."""
    attachment = images.ImageAttachment(
        url="https://pic1.zhimg.com/nope.jpg",
        data=b"<html>not an image</html>",
        mime="image/jpeg",
    )

    assert images.transcode_for_llm(attachment) is None


# ── collect_markdown_images ────────────────────────────────────────────────


def test_collect_markdown_images_caps_and_counts_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    """The cap, download failures, and alt text are all reflected in the result."""
    payload = _image_bytes((100, 100))

    def fake_fetch(url: str, **_kwargs: object) -> images.ImageAttachment | None:
        if "bad" in url:
            return None
        return images.ImageAttachment(url=url, data=payload, mime="image/png")

    monkeypatch.setattr(images, "fetch_image", fake_fetch)
    markdown = "\n".join(
        [
            "![one](https://pic1.zhimg.com/1.png)",
            "![bad](https://pic1.zhimg.com/bad.png)",
            "![two](https://pic1.zhimg.com/2.png)",
            "![three](https://pic1.zhimg.com/3.png)",
            "![four](https://pic1.zhimg.com/4.png)",
        ]
    )

    kept, skipped = images.collect_markdown_images(markdown, max_images=3)

    assert [image.alt for image in kept] == ["one", "two", "three"]
    assert [image.url for image in kept] == [
        "https://pic1.zhimg.com/1.png",
        "https://pic1.zhimg.com/2.png",
        "https://pic1.zhimg.com/3.png",
    ]
    # The failed download and the reference past the cap.
    assert skipped == [
        {"url": "https://pic1.zhimg.com/bad.png", "alt": "bad", "reason": "download_failed"},
        {"url": "https://pic1.zhimg.com/4.png", "alt": "four", "reason": "max_images"},
    ]


# ── CLI integration ────────────────────────────────────────────────────────


@pytest.fixture
def browse_cli() -> click.Group:
    """A root group carrying only the browse commands.

    :returns: the root group.
    """

    @click.group()
    def cli() -> None:
        """Test root."""

    browse_module.register_browse(cli)
    return cli


def _patch_scrape(monkeypatch: pytest.MonkeyPatch, markdown: str) -> None:
    """Replace the answer scraper with a canned page.

    :param monkeypatch: pytest's monkeypatch fixture.
    :param markdown: the Markdown body to return.
    """
    monkeypatch.setattr(
        browse_module,
        "scrape_answer_page",
        lambda url: ({"title": "T", "author": "A"}, markdown),
    )


@pytest.mark.parametrize("flags", [["--images"], []])
def test_browse_answer_images_implies_json(
    flags: list[str],
    monkeypatch: pytest.MonkeyPatch,
    browse_cli: click.Group,
) -> None:
    """``--images`` emits JSON carrying the base64 payload and skipped count."""
    _patch_scrape(monkeypatch, "![pic](https://pic1.zhimg.com/p.png)")
    seen: dict[str, object] = {}

    if not flags:
        monkeypatch.setenv("ZHIHU_MCP_IMAGES", "1")

    def fake_collect(markdown: str, *, max_images: int) -> tuple[list[images.ImageAttachment], list[dict[str, str]]]:
        seen["markdown"] = markdown
        seen["max_images"] = max_images
        return [
            images.ImageAttachment(
                url="https://pic1.zhimg.com/p.png",
                data=_PNG_BYTES,
                mime="image/png",
                alt="pic",
            )
        ], [{"url": IMAGE_URL, "alt": "diagram", "reason": "max_images"}]

    monkeypatch.setattr(browse_module, "collect_markdown_images", fake_collect)

    result = CliRunner().invoke(browse_cli, ["browse", "answer", ANSWER_URL, *flags, "--max-images", "2"])

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["images"] == [
        {
            "mime_type": "image/png",
            "data": base64.b64encode(_PNG_BYTES).decode("ascii"),
            "alt": "pic",
            "url": "https://pic1.zhimg.com/p.png",
        }
    ]
    assert payload["images_skipped"] == 1
    assert payload["images_skipped_details"] == [{"url": IMAGE_URL, "alt": "diagram", "reason": "max_images"}]
    assert payload["content_md"] == "![pic](https://pic1.zhimg.com/p.png)"
    assert seen == {"markdown": "![pic](https://pic1.zhimg.com/p.png)", "max_images": 2}


def test_browse_answer_json_without_images_is_unchanged(
    monkeypatch: pytest.MonkeyPatch,
    browse_cli: click.Group,
) -> None:
    """``--json`` alone keeps the old payload shape, with no image key."""
    _patch_scrape(monkeypatch, "![pic](https://pic1.zhimg.com/p.png)")

    def fail_collect(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("collect_markdown_images must not run without --images")

    monkeypatch.setattr(browse_module, "collect_markdown_images", fail_collect)

    result = CliRunner().invoke(browse_cli, ["browse", "answer", ANSWER_URL, "--json"])

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert "images" not in payload
    assert "images_skipped" not in payload
    assert payload["metadata"] == {"title": "T", "author": "A"}


# ── browse image ───────────────────────────────────────────────────────────

IMAGE_URL = "https://pic1.zhimg.com/p.png"


def test_browse_image_emits_json_payload(monkeypatch: pytest.MonkeyPatch, browse_cli: click.Group) -> None:
    """The single-image command prints one images entry and forwards --max-side."""
    seen: dict[str, object] = {}

    def fake_fetch(url: str, **_kwargs: object) -> images.ImageAttachment:
        seen["fetch_url"] = url
        return images.ImageAttachment(url=url, data=_PNG_BYTES, mime="image/png")

    def fake_transcode(image: images.ImageAttachment, **kwargs: object) -> images.ImageAttachment:
        seen["max_side"] = kwargs.get("max_side")
        return images.ImageAttachment(url=image.url, data=_PNG_BYTES, mime="image/png", alt="pic")

    monkeypatch.setattr(browse_module, "fetch_image", fake_fetch)
    monkeypatch.setattr(browse_module, "transcode_for_llm", fake_transcode)

    result = CliRunner().invoke(browse_cli, ["browse", "image", IMAGE_URL, "--max-side", "200"])

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload == {
        "url": IMAGE_URL,
        "images": [
            {
                "mime_type": "image/png",
                "data": base64.b64encode(_PNG_BYTES).decode("ascii"),
                "alt": "pic",
                "url": IMAGE_URL,
            }
        ],
    }
    assert seen == {"fetch_url": IMAGE_URL, "max_side": 200}


def test_browse_image_rejects_non_zhihu_url(monkeypatch: pytest.MonkeyPatch, browse_cli: click.Group) -> None:
    """A foreign host is refused before any download is attempted."""
    calls: list[str] = []

    def fail_fetch(url: str, **_kwargs: object) -> object:
        calls.append(url)
        raise AssertionError("fetch_image must not run for a non-Zhihu URL")

    monkeypatch.setattr(browse_module, "fetch_image", fail_fetch)

    result = CliRunner().invoke(browse_cli, ["browse", "image", "https://evil.example/p.png"])

    assert result.exit_code != 0
    assert "https://evil.example/p.png" in result.output
    assert "only Zhihu-hosted images" in result.output
    assert calls == []


def test_browse_image_reports_failed_download(monkeypatch: pytest.MonkeyPatch, browse_cli: click.Group) -> None:
    """A download that yields nothing exits non-zero with a clear message."""
    monkeypatch.setattr(browse_module, "fetch_image", lambda url, **_kwargs: None)

    result = CliRunner().invoke(browse_cli, ["browse", "image", IMAGE_URL])

    assert result.exit_code != 0
    assert f"Could not download image: {IMAGE_URL}" in result.output


def test_browse_image_reports_undecodable_image(monkeypatch: pytest.MonkeyPatch, browse_cli: click.Group) -> None:
    """Bytes that transcode to None exit non-zero with a clear message."""
    monkeypatch.setattr(
        browse_module,
        "fetch_image",
        lambda url, **_kwargs: images.ImageAttachment(url=url, data=_PNG_BYTES, mime="image/png"),
    )
    monkeypatch.setattr(browse_module, "transcode_for_llm", lambda image, **_kwargs: None)

    result = CliRunner().invoke(browse_cli, ["browse", "image", IMAGE_URL])

    assert result.exit_code != 0
    assert f"Not a decodable image: {IMAGE_URL}" in result.output


# ── MCP result hook ────────────────────────────────────────────────────────


def test_image_hook_enriches_result() -> None:
    """The hook strips base64 from the value and returns real image content."""
    pytest.importorskip("click2mcp")
    from click2mcp import EnrichedResult
    from mcp.types import ImageContent

    from zhihu_cli.mcp import server

    data = base64.b64encode(_PNG_BYTES).decode("ascii")
    payload = {
        "metadata": {"title": "T"},
        "images": [
            {
                "mime_type": "image/png",
                "data": data,
                "alt": "pic",
                "url": "https://pic1.zhimg.com/p.png",
            }
        ],
        "images_skipped": 2,
    }

    result = server._image_hook(["browse", "answer", "--", ANSWER_URL], payload)

    assert isinstance(result, EnrichedResult)
    assert result.value == {"metadata": {"title": "T"}, "images_skipped": 2}
    assert len(result.content) == 1
    block = result.content[0]
    assert isinstance(block, ImageContent)
    assert block.type == "image"
    assert block.data == data
    assert block.mime_type == "image/png"


def test_image_hook_enriches_browse_image_result() -> None:
    """``browse image`` output becomes image blocks, mirroring the --images path."""
    pytest.importorskip("click2mcp")
    from click2mcp import EnrichedResult
    from mcp.types import ImageContent

    from zhihu_cli.mcp import server

    data = base64.b64encode(_PNG_BYTES).decode("ascii")
    payload = {
        "images": [
            {
                "mime_type": "image/png",
                "data": data,
                "alt": "",
                "url": IMAGE_URL,
            }
        ]
    }

    result = server._image_hook(["browse", "image", IMAGE_URL], payload)

    assert isinstance(result, EnrichedResult)
    assert result.value == {}
    assert len(result.content) == 1
    block = result.content[0]
    assert isinstance(block, ImageContent)
    assert block.type == "image"
    assert block.data == data
    assert block.mime_type == "image/png"


def test_image_hook_leaves_plain_payload_alone() -> None:
    """A payload without images passes through untouched."""
    pytest.importorskip("click2mcp")

    from zhihu_cli.mcp import server

    payload = {"metadata": {"title": "T"}, "content_md": "hello"}

    assert server._image_hook(["browse", "answer", "--json"], payload) is payload
    assert server._image_hook(["browse", "answer", "--images"], payload) is payload


def test_mcp_browse_default_and_opt_out(monkeypatch: pytest.MonkeyPatch, browse_cli: click.Group) -> None:
    """Run generated MCP arguments through Click and inspect the actual content blocks."""
    import subprocess

    pytest.importorskip("click2mcp")
    from click2mcp.generator import generate_tools

    from zhihu_cli.mcp import server

    _patch_scrape(monkeypatch, f"![pic]({IMAGE_URL})")
    downloads = []

    def collect(markdown, *, max_images):
        downloads.append(max_images)
        return [images.ImageAttachment(url=IMAGE_URL, data=_PNG_BYTES, mime="image/png")], []

    monkeypatch.setattr(browse_module, "collect_markdown_images", collect)

    def invoke(tokens):
        run = CliRunner().invoke(browse_cli, tokens, env=server._bridge._env)
        assert run.exit_code == 0, run.output
        return subprocess.CompletedProcess(tokens, 0, run.output, "")

    tools = generate_tools(cli=browse_cli, invoke=invoke, app="zhihu", result_hook=server._image_hook)
    answer = next(tool.fn for tool in tools if tool.name.endswith("browse_answer"))
    result = answer(url=ANSWER_URL)
    assert [block.type for block in result.content] == ["text", "image"]
    assert base64.b64decode(result.content[1].data) == _PNG_BYTES
    assert "images" not in json.loads(result.content[0].text)
    assert "images_skipped_details" not in json.loads(result.content[0].text)
    assert "images" not in answer(url=ANSWER_URL, images=False, json=True)
    assert downloads == [4]
