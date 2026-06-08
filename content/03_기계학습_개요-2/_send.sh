#!/bin/bash
DIR="/mnt/c/Users/ms211/2026_1_class_lecture/기계학습개론/강의자료정리/03_기계학습_개요-2"

MSG=$(printf '%s\n\n%s\n\n%s\n\n%s\n\n%s' \
  "[TASK: verify-check]" \
  "[PROJECT: 기계학습개론-기말대비]" \
  "Ch03 (기계학습 개요-2) 작업물입니다. Ch01/02 와 같은 기준으로 검증해주세요. 25p PDF — 학습 방법 4갈래/Confusion Matrix/Accuracy-Precision-Recall-F1/임계값 trade-off/Undersampling-Oversampling/ROC-AUC. 누락된 핵심 / 부정확한 설명 / 톤 일관성 / mermaid 안전성 점검 부탁드립니다." \
  "===== detailed.md =====" \
  "$(cat "$DIR/detailed.md")
===== summary.md =====
$(cat "$DIR/summary.md")")

python3 ~/.claude/skills/agent-bridge/bridge.py \
  --target codex \
  --dir "/mnt/c/Users/ms211/2026_1_class_lecture" \
  send "$MSG" \
  --topic "ch03-verify"
