#!/bin/bash
DIR="/mnt/c/Users/ms211/2026_1_class_lecture/기계학습개론/강의자료정리/07_회귀-2"

MSG=$(printf '%s\n\n%s\n\n%s\n\n%s\n\n%s' \
  "[TASK: verify-check]" \
  "[PROJECT: 기계학습개론-기말대비]" \
  "Ch07 (회귀-2) 작업물. 34p PDF — 정규방정식 한계/GD/학습률/SGD/Epoch-Batch-Iteration/과적합/규제(L1 Lasso/L2 Ridge/ElasticNet)/k-fold CV. 정확성/톤/mermaid 점검." \
  "===== detailed.md =====" \
  "$(cat "$DIR/detailed.md")
===== summary.md =====
$(cat "$DIR/summary.md")")

python3 ~/.claude/skills/agent-bridge/bridge.py \
  --target codex \
  --dir "/mnt/c/Users/ms211/2026_1_class_lecture" \
  send "$MSG" \
  --topic "ch07-verify"
