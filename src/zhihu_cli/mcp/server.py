"""MCP server bridging the ``zhihu`` CLI to AI agents.

The implementation lives in :mod:`click2mcp`: it walks the Click tree, synthesizes
the typed tool schemas, encodes argv, and provides the ``--groups`` launcher and
the ``zhihu_help`` / ``zhihu_run`` escape hatches. This module only configures it
for zhihu and names the commands that can never work over MCP — the full-screen
TUIs under ``chat`` and ``interact``, and the endless streams such as ``chat bot``
and ``tools loop``; see :data:`zhihu_cli.mcp.generate.EXCLUDED_PATHS`.

Commands run as subprocesses, which keeps the heavy imports (``curl_cffi``,
``lxml``) and any crash outside this process. Nothing here bounds how long a
command may run: how long to wait is the MCP client's decision, and this server
never kills a call of its own accord. The one case it must refuse rather than run
is a command that can never finish at all — a full-screen terminal UI would hang
until the client abandoned the call — so ``zhihu_run`` rejects an excluded path
*before* spawning anything.

Run over stdio, then register it with an MCP client::

    claude mcp add zhihu -- zhihu-mcp

The full tool list costs a large amount of context, so ``--groups`` narrows the
typed tools to the command subtrees named::

    zhihu-mcp --groups browse,search,tools.creator

The two escape hatches are left unfiltered on purpose — they exist to reach what
the typed tools do not cover, and each costs a single tool's worth of schema.
"""

from __future__ import annotations

import sys
from typing import Any

# ── instructions and escape-hatch descriptions ─────────────────────────────

_INSTRUCTIONS = """\
Wraps the `zhihu` CLI (Zhihu scraping, publishing, and analysis) as one typed tool
per command: `zhihu_search_question`, `zhihu_browse_following_users`,
`zhihu_publish_article`, and so on. A tool's name is its command path with `_` for
every space and hyphen, so `zhihu browse following users` is
`zhihu_browse_following_users`.

Prefer the typed tools. Each one names its own arguments, types, and allowed
values, and its description ends with the exact command line it maps to. Most read
commands take a `json` argument — set it to `true` for parseable output instead of
styled text.

The `browse` content commands (`question`, `answer`, `article`, `pin`, `zvideo`)
return up to four images as MCP image blocks alongside JSON by default.
Use images: false (or --no-images in zhihu_run) for text only.
When images are skipped, `images_skipped_details` lists their URLs, alt text
and reasons in document order. To inspect a specific URL, call `browse_image`
(or `zhihu_run('browse image <url>')`).

Two escape hatches remain:
- `zhihu_help(path)` prints the CLI's own `--help` for any command path, for
  detail the typed schema does not carry.
- `zhihu_run(args)` runs an arbitrary command line, for anything the typed tools do
  not cover.

How long a command may run is the client's decision, not this server's: a call
returns when the command finishes. Some commands can never finish over MCP — the
full-screen TUIs (`chat interactive`, `interact comment interactive`) and the endless
streams (`chat bot`, `listen messages`, `listen notifications`, `tools loop`). Those
are refused before they run, so do not retry them; ask the user to run one in their
own terminal instead.
"""

_HELP_DESCRIPTION = """\
Show the zhihu CLI command tree or a command's options.

Call with no argument to list the top-level command groups, then drill in.

:param path: space-separated command path, e.g. ``"search"`` or
    ``"search question"``. Empty for the top level.
:returns: the CLI's help text.
:raises ToolError: if the command exits non-zero. Only ``ToolError`` carries
    its message to the client: the SDK turns any other exception into a generic
    ``UnexpectedToolError`` and discards the text.
"""

_RUN_DESCRIPTION = """\
Run a zhihu CLI command and return its output.

Always add ``--json`` when the subcommand supports it — most read commands
do, and the output is then directly parseable. Example:
``zhihu_run('search question "rust 异步" --json')``.

Commands that print styled text instead of JSON (publish, config)
are still usable; their output is returned as-is.

:param args: the command line to run, without the leading ``zhihu``. Quote
    arguments that contain spaces.
:returns: the command's stdout.
:raises ToolError: if no command is given, if the command is one that can never
    finish over MCP (a full-screen terminal UI or an endless stream), or if it
    exits non-zero. Only ``ToolError`` carries its message to the client, where
    any other exception is reported as a bare ``UnexpectedToolError``.
"""

# ── image result hook ───────────────────────────────────────────────────────


def _image_hook(tokens: list[str], output: Any) -> Any:
    """Turn a browse command's ``images`` array into MCP image content blocks.

    The CLI emits base64 image payloads inside its JSON so that a plain
    ``--json`` consumer can still use them; an MCP client, however, wants real
    image content blocks, and the base64 payload must not also sit in the text
    result.  The hook therefore strips ``images`` from the value and returns an
    :class:`click2mcp.EnrichedResult` carrying the blocks.  ``images_skipped``
    stays in the value so the model can see that some pictures were dropped.

    The single-image ``browse image <url>`` command is handled the same way:
    it always emits a JSON ``images`` array, so both ``zhihu_run`` and the typed
    ``browse_image`` tool produce real image blocks.

    :param tokens: The command line that produced *output*.
    :param output: The command's shaped output.
    :returns: *output* unchanged unless it is a dict from an image-producing
        run, otherwise the enriched or cleaned value.
    """
    if not isinstance(output, dict) or not any(
        group == "browse" and command in {"question", "answer", "article", "pin", "zvideo", "image"}
        for group, command in zip(tokens, tokens[1:])
    ):
        return output
    images = output.get("images")
    if not images:
        return output
    cleaned = {key: value for key, value in output.items() if key != "images"}
    if EnrichedResult is None:
        return cleaned
    blocks = tuple(
        ImageContent(type="image", data=item["data"], mime_type=item["mime_type"])
        for item in images
        if isinstance(item, dict) and item.get("data") and item.get("mime_type")
    )
    return EnrichedResult(value=cleaned, content=blocks)


# ── server ─────────────────────────────────────────────────────────────────

try:
    from click2mcp import ClickMCP
    from mcp.types import ImageContent

    from zhihu_cli.mcp.generate import EXCLUDED_PATHS, _load_cli
except ImportError as _exc:  # only reachable without the optional ``[mcp]`` extra
    _MCP_IMPORT_ERROR: ImportError | None = _exc
    _bridge = None
    mcp = None
    EnrichedResult = None
    ImageContent = None
else:
    _MCP_IMPORT_ERROR = None
    try:
        from click2mcp import EnrichedResult
    except ImportError:  # older click2mcp, before result_hook
        EnrichedResult = None

    _bridge = ClickMCP(
        app="zhihu",
        cli=_load_cli,
        module="zhihu_cli.main",
        instructions=_INSTRUCTIONS,
        # Only CLI children inherit this default. A dual Click flag with
        # default=None lets click2mcp encode explicit false as --no-images.
        env={"ZHIHU_MCP_IMAGES": "1"} if EnrichedResult is not None else {},
        exclude=EXCLUDED_PATHS,
        # zhihu's only non-eager root option is --qps; exposing it on all 191
        # tools would bloat every schema. zhihu_run can still pass it.
        inherit_group_options=False,
        escape_hatches=True,
        help_description=_HELP_DESCRIPTION,
        run_description=_RUN_DESCRIPTION,
        result_hook=_image_hook if EnrichedResult is not None else None,
    )
    mcp = _bridge.server


def main() -> None:
    """Serve MCP over stdio, optionally restricted to selected command groups."""
    if _MCP_IMPORT_ERROR is not None:
        sys.exit("zhihu-mcp needs the optional MCP dependency.\nInstall it with: pip install 'zhihu-toolkit[mcp]'")
    _bridge.run()


if __name__ == "__main__":
    main()
