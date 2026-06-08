#!/bin/bash
DIR="/mnt/c/Users/ms211/2026_1_class_lecture/기계학습개론/강의자료정리/06_회귀-1"

MSG=$(printf '%s\n\n%s\n\n%s\n\n%s\n\n%s' \
  "[TASK: verify-check]" \
  "[PROJECT: 기계학습개론-기말대비]" \
  "Ch06 (회귀-1) 작업물. 27p PDF — 회귀 정의/분류축(선형-다항/단순-다중/단변량-다변량)/선형회귀/최소제곱법/정규방정식/LinearRegression/다항회귀+PolynomialFeatures/Pipeline. 모델형 챕터 처음. 정확성/톤/mermaid 점검." \
  "===== detailed.md =====" \
  "$(cat "$DIR/detailed.md")
===== summary.md =====
$(cat "$DIR/summary.md")")

python3 ~/.claude/skills/agent-bridge/bridge.py \
  --target codex \
  --dir "/mnt/c/Users/ms211/2026_1_class_lecture" \
  send "$MSG" \
  --topic "ch06-verify"
