#!/bin/bash
DIR="/mnt/c/Users/ms211/2026_1_class_lecture/기계학습개론/강의자료정리/01_기계학습이란"
MSG=$(cat "$DIR/_verify_request.txt"
echo ""
echo "===== detailed.md ====="
echo ""
cat "$DIR/detailed.md"
echo ""
echo "===== summary.md ====="
echo ""
cat "$DIR/summary.md")

python3 ~/.claude/skills/agent-bridge/bridge.py \
  --target codex \
  --dir "/mnt/c/Users/ms211/2026_1_class_lecture" \
  ask "$MSG" \
  --topic "ch01-verify" \
  --timeout 900 \
  --retries 3
