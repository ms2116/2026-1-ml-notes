#!/bin/bash
DIR="/mnt/c/Users/ms211/2026_1_class_lecture/기계학습개론/강의자료정리/05_기계학습_프로젝트"

MSG=$(printf '%s\n\n%s\n\n%s\n\n%s\n\n%s' \
  "[TASK: verify-check]" \
  "[PROJECT: 기계학습개론-기말대비]" \
  "Ch05 (기계학습 프로젝트) 작업물. 49p PDF — 캘리포니아 주택 가격 예측 케이스로 ML 프로젝트 전체 사이클. 문제정의/MAE-MSE-RMSE/pandas/데이터타입/상한문제/Stratified/상관계수+인과/결측치/One-Hot/Min-Max+Standardization/Data Leakage/LinearRegression. 정확성 / 톤 / mermaid 점검." \
  "===== detailed.md =====" \
  "$(cat "$DIR/detailed.md")
===== summary.md =====
$(cat "$DIR/summary.md")")

python3 ~/.claude/skills/agent-bridge/bridge.py \
  --target codex \
  --dir "/mnt/c/Users/ms211/2026_1_class_lecture" \
  send "$MSG" \
  --topic "ch05-verify"
