#!/bin/bash
DIR="/mnt/c/Users/ms211/2026_1_class_lecture/기계학습개론/강의자료정리/08_회귀-3"

MSG=$(printf '%s\n\n%s\n\n%s\n\n%s\n\n%s' \
  "[TASK: verify-check]" \
  "[PROJECT: 기계학습개론-기말대비]" \
  "Ch08 (회귀-3, 로지스틱+소프트맥스) 작업물. 19p PDF — 로지스틱 회귀 4단계/시그모이드/로그손실 BCE/L1L2 규제(C는 역수)/Binary vs Multi-class vs Multi-label/소프트맥스/Cross Entropy. 정확성/톤/mermaid 점검." \
  "===== detailed.md =====" \
  "$(cat "$DIR/detailed.md")
===== summary.md =====
$(cat "$DIR/summary.md")")

python3 ~/.claude/skills/agent-bridge/bridge.py \
  --target codex \
  --dir "/mnt/c/Users/ms211/2026_1_class_lecture" \
  send "$MSG" \
  --topic "ch08-verify"
