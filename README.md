<div align="center">

# 🧢 zhihu-cli

**The terminal is your new Zhihu HQ.**

*A feature-complete, automation-ready Zhihu CLI & Developer Toolkit.*

```
browse · download · search · publish · analyze — all from the command line.
```

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![GitHub Repo stars](https://img.shields.io/github/stars/KrisTHL181/zhihu-toolkit?style=flat)](https://github.com/KrisTHL181/zhihu-toolkit/stargazers)

</div>

---

**zhihu-cli** turns your terminal into a full-featured Zhihu client. Authenticate once, then browse, search, download, publish, and analyze — without ever opening a browser.

> ⚠️ This is an **unofficial** CLI for Zhihu. Use at your own risk. Not affiliated with Zhihu Inc.

👉 Looking for the DSH plugin? → **[`dsh-plugin/`](dsh-plugin/)**

---

<p align="center">
  <img src="https://raw.githubusercontent.com/KrisTHL181/zhihu-toolkit/main/docs/images/hot.png" alt="zhihu browse hot — the real-time hot list rendered in the terminal" width="880">
</p>

## 🚀 Quick Start

> **Requirement:** Python 3.10 or newer. Check your version with `python --version` before installing.

```bash
# Install
pip install zhihu-toolkit
```

### 1. Authenticate

```bash
zhihu auth paste          # paste a cURL from browser DevTools
zhihu auth login          # scan a QR code with the Zhihu App
zhihu auth refresh        # renew the active login via HTTP
zhihu auth refresh -p work  # renew only work, keeping the current profile selected
zhihu auth import         # import the session from a local browser (needs: pip install 'zhihu-toolkit[browser]')
```

`zhihu auth refresh [--profile NAME]` uses the HTTP API and requires a valid login. It saves a changed login cookie only after checking the account identity. For an expired login run `zhihu auth login -p NAME`.

Automatic renewal is off by default. The global policy applies separately to each profile.

```bash
zhihu config auto-refresh set 7       # every 7 days
zhihu config auto-refresh set server  # follow Zhihu's refreshValidityPeriod (days)
zhihu config auto-refresh set off     # disable
zhihu config auto-refresh show
zhihu config auto-refresh clear       # restore off
```

The first request after the interval triggers renewal. The clock starts when the profile file was last saved, including a manual refresh. No background process runs while idle. Server mode reads the public login page and caches the period for 24 hours. If lookup or renewal fails, the request proceeds with existing credentials and automatic retries wait one hour. Manual refresh remains available.

### 2. Verify

```bash
zhihu auth status         # check login status and active profile
```

---

## ✨ What You Can Do

### 📖 Read & Browse

Browse Zhihu's feeds, hot lists, questions, articles, pins, and comments — all rendered in your terminal with a Rich-powered pager. Explore the real-time trending list with excerpts, scroll through your personalized recommend feed, or dive into a question and its full answer thread without clicking a single link. Zhihu Daily (知乎日报) has its own group: `zhihu daily latest`, `zhihu daily before <date>`, and `zhihu daily story <id> --save`.

<p align="center">
  <img src="https://raw.githubusercontent.com/KrisTHL181/zhihu-toolkit/main/docs/images/read.png" alt="zhihu browse answer — an answer rendered as Markdown in the terminal" width="880">
</p>

### 💾 Download for Offline

Save any Zhihu content (articles, answers, questions, pins, videos, collections) as clean Markdown with YAML frontmatter. Download individual pieces or batch-process from a manifest. Everything lands in `~/.zhihu-cli/downloads/`, organized by type, ready for your note-taking system or offline reading. Re-running a download is incremental by default: items whose file already exists and whose listing timestamp has not advanced are skipped, with state kept in `.zhihu-download.json` in the output directory. Use `--force` to re-download everything, `--since YYYY-MM-DD` to bound the listing walk for `download user`, and `-j/--concurrency` (default 4) to fetch items in parallel.

<p align="center">
  <img src="https://raw.githubusercontent.com/KrisTHL181/zhihu-toolkit/main/docs/images/download.png" alt="zhihu download user — incremental batch download progress" width="880">
</p>

### 🔍 Search

Search questions, articles, users, and topics across Zhihu. Fine-tune result depth and quantity — all from the command line.

### ✍️ Publish & Edit

Write answers and articles in Markdown, publish them to Zhihu with one command. Need to update? Modify existing answers and articles from your local files. Markdown-to-HTML conversion happens automatically via Zhihu's own rendering pipeline.

### 💬 Interact

Vote, thank, follow, block, and comment — full social interaction without the browser. Manage collections: create, populate, and organize them. Send and receive direct messages, and stream real-time notifications and chat via MQTT.

<p align="center">
  <img src="https://raw.githubusercontent.com/KrisTHL181/zhihu-toolkit/main/docs/images/comment-tui.gif" alt="zhihu interact comment interactive — a keyboard-driven comment browser" width="880">
</p>

### 🕸️ Scrape & Export

Batch-export your creations, activity history, answers, and articles as structured JSON. Scrape exports are plain asset lists, so you can feed them straight into the `download batch-*` commands or your own data pipeline.

### 📊 Analyze

**Creator analytics** — pull your Zhihu income data and visualize it: monthly summaries, trend charts (with EMA), advanced indicators (Bollinger Bands, MACD), derivative analysis (velocity/acceleration/jerk), weekday breakdowns, and per-content daily metrics. Charts are saved as PNGs.

**NLP tools** — run word frequency analysis, generate word clouds, and perform K-means clustering on your downloaded content. All operate across your full Markdown library.

### 🔐 Multi-Account

Save multiple profiles from different accounts, switch between them with a single command. Each profile keeps its own auth credentials and cookies.

---

## 🏗️ Architecture

```
src/zhihu_cli/
├── main.py                  # Click CLI — command group hub
├── api.py                   # supported Python API (the downstream contract)
├── errors.py                # public exception hierarchy
├── output.py                # styled terminal output (Rich)
├── content/
│   ├── handlers/            # one file per Zhihu domain
│   └── utils/               # HTML↔Markdown, ZSE v4 signing
├── creator_tools/           # income analytics + plotting
└── nlp_tools/               # word count, wordcloud, clustering
```

| Layer | What It Does |
|---|---|
| **🔐 Auth** | Browser Cookie + User-Agent headers from cURL paste or QR code login, cached per-profile |
| **✍️ Signing** | Every Zhihu request gets auto-signed with `x-zse-93` / `x-zse-96` headers via ZSE v4 cipher |
| **🌐 Requests** | `curl_cffi` impersonates Chrome's TLS fingerprint to avoid detection |
| **📄 Extraction** | Prefers direct API calls; falls back to HTML page scraping with `js-initialData` parsing |
| **📝 Markdown** | HTML → LaTeX preprocessing → recursive traversal → clean Markdown. Reverse for publishing |
| **🐍 Library** | `zhihu_cli.api` — lazy imports, normalized errors, per-thread profile pinning |

---

## 🐍 Use as a Library

`zhihu_cli.api` is the supported Python surface. Everything under `content/`, `commands/`, and the other subpackages is internal and may move between releases.

```python
from zhihu_cli import ZhihuError, fetch_hot_list, rate_limit, scrape_article, use_profile

with use_profile("alt"), rate_limit(2):
    for item in fetch_hot_list(limit=10):
        print(item["title"])

metadata, markdown = scrape_article("https://zhuanlan.zhihu.com/p/123456")
```

The library API is **read-only**: fetch, stream, scrape, comments, profiles, feeds, notifications, drafts, and collections. Publishing, interaction, media download, and the TUI stay CLI-only.

- Calls block; `stream_*` returns a lazy iterable and issues its requests while you iterate.
- Every failure raises a subclass of `zhihu_cli.ZhihuError` (`AuthError`, `NotFoundError`, `RateLimitError`, `ZhihuHTTPError`), with the original exception as `__cause__`.
- `use_profile(name)` pins an account per thread without rewriting the global active profile; `rate_limit(qps)` restores the previous limit on exit.
- The package ships `py.typed`; heavy dependencies load on first use, so `import zhihu_cli` stays cheap.

---

## 🧪 Extras

### Optional Dependencies

```bash
pip install "zhihu-toolkit[nlp]"          # jieba, matplotlib, wordcloud, scikit-learn...
pip install "zhihu-toolkit[creator]"      # matplotlib, numpy, pandas, seaborn...
pip install "zhihu-toolkit[llm]"          # openai (zhihu agora ai, zhihu chat bot)
pip install "zhihu-toolkit[notify]"       # desktop-notifier (zhihu chat interactive --notify)
pip install "zhihu-toolkit[browser]"      # browser-cookie3 (zhihu auth import)
pip install "zhihu-toolkit[mcp]"          # click2mcp (the zhihu-mcp server entry point)
```

### Shell Completions

Click ships completion for each shell — add the matching line to your rc file:

```bash
# bash
eval "$(_ZHIHU_COMPLETE=bash_source zhihu)"
# zsh
eval "$(_ZHIHU_COMPLETE=zsh_source zhihu)"
# fish
_ZHIHU_COMPLETE=fish_source zhihu | source
```

From a repository clone, `python autocomp.py` detects your shell and prints the right line.

---

## 🤝 Contributing

PRs welcome! The codebase is organized by layer:

- **New command?** Add a file to `commands/` with a `register_<name>(group)` function, import it in `main.py`.
- **New handler?** Add a file to `content/handlers/` — follow the existing patterns.
- **New library function?** Add a wrapper to `api.py` and its name to `__all__`; the API tests fail if the handler it names is missing.

Run the formatter before submitting:

```bash
pre-commit run --all-files
ruff check .
ruff format .
```

---

## 📜 License

MIT

---

<div align="center">

*Made with ❤️ and way too many terminal sessions.*

[Report a bug](https://github.com/KrisTHL181/zhihu-toolkit/issues) · [Fork this repository](https://github.com/KrisTHL181/zhihu-toolkit/fork) · Star ⭐ this repo!

</div>
