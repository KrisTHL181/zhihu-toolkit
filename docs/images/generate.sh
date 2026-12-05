#!/usr/bin/env bash
# Regenerate the README screenshots.
#
# Requires freeze and vhs:
#   https://github.com/charmbracelet/freeze
#   https://github.com/charmbracelet/vhs
#
# The terminal font must cover CJK; Noto Sans Mono CJK SC is a safe default.
# Run from anywhere: the script changes to the repository root itself.
set -euo pipefail
cd "$(dirname "$0")/../.."

FONT="Noto Sans Mono CJK SC"
FREEZE=(freeze --font.family "$FONT" --font.size 18 --padding 24 --window)

# Real-time hot list (README hero).
"${FREEZE[@]}" \
  --execute "sh -c 'exec zhihu browse hot -n 4'" \
  -o docs/images/hot.png --wrap 80

# Single answer rendered as Markdown. PAGER=cat keeps the Rich pager from
# waiting for input inside freeze's PTY; --lines crops the long body.
"${FREEZE[@]}" \
  --execute "sh -c 'export PAGER=cat; exec zhihu browse answer https://www.zhihu.com/question/2112275417541501345/answer/2112346853320802802'" \
  -o docs/images/read.png --lines 1,42

# Incremental batch download. -j 1 keeps the [i/n] lines in order.
rm -rf demo-downloads
"${FREEZE[@]}" \
  --execute "sh -c 'exec zhihu download user liang-zi-wei-48 --type articles -n 3 -j 1 -o demo-downloads'" \
  -o docs/images/download.png --wrap 100
rm -rf demo-downloads

# Comment TUI (PNG + animated GIF).
(cd docs/images && vhs comment-tui.tape)
