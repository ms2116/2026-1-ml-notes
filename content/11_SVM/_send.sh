#!/bin/bash
DIR="/mnt/c/Users/ms211/2026_1_class_lecture/기계학습개론/강의자료정리/11_SVM"

MSG=$(printf '%s\n\n%s\n\n%s\n\n%s\n\n%s' \
  "[TASK: verify-check]" \
  "[PROJECT: 기계학습개론-기말대비]" \
  "Ch11 (SVM) 작업물. 38p PDF — 초평면/서포트벡터/마진/Hard vs Soft Margin/슬랙변수/C/스케일링/라그랑주/Primal Dual/커널트릭(Linear/Poly/RBF/Sigmoid)/다중클래스(OvO/OvR)/GridSearchCV. 정확성/톤/mermaid 점검." \
  "===== detailed.md =====" \
  "$(cat "$DIR/detailed.md")
===== summary.md =====
$(cat "$DIR/summary.md")")

python3 ~/.claude/skills/agent-bridge/bridge.py \
  --target codex \
  --dir "/mnt/c/Users/ms211/2026_1_class_lecture" \
  send "$MSG" \
  --topic "ch11-verify"
