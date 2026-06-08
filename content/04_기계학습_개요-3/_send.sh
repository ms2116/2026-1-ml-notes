#!/bin/bash
DIR="/mnt/c/Users/ms211/2026_1_class_lecture/기계학습개론/강의자료정리/04_기계학습_개요-3"

MSG=$(printf '%s\n\n%s\n\n%s\n\n%s\n\n%s' \
  "[TASK: verify-check]" \
  "[PROJECT: 기계학습개론-기말대비]" \
  "Ch04 (기계학습 개요-3) 작업물. 36p PDF — Hoeffding/iid/E_in vs E_out/노이즈 타겟/Overfitting/Bias-Variance Trade-off. 이 챕터는 ML 이론의 핵심이라 정확성 중요. 누락·부정확 / 톤 / mermaid 안전성 점검 부탁드립니다." \
  "===== detailed.md =====" \
  "$(cat "$DIR/detailed.md")
===== summary.md =====
$(cat "$DIR/summary.md")")

python3 ~/.claude/skills/agent-bridge/bridge.py \
  --target codex \
  --dir "/mnt/c/Users/ms211/2026_1_class_lecture" \
  send "$MSG" \
  --topic "ch04-verify"
