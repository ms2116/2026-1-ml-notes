#!/bin/bash
DIR="/mnt/c/Users/ms211/2026_1_class_lecture/기계학습개론/강의자료정리/02_기계학습_개요"

MSG=$(printf '%s\n\n%s\n\n%s\n\n%s\n\n%s' \
  "[TASK: verify-check]" \
  "[PROJECT: 기계학습개론-기말대비]" \
  "Ch02 (기계학습 개요) 작업물입니다. Ch01과 같은 기준으로 검증해주세요. 문제 발견 시 구체적 위치+수정안 짧게. PDF 38p — ML 적용조건/구성요소/Train-Val-Test/H+A/Perceptron/PLA/GD. detailed는 개념+모델 혼합형 흐름, summary는 표/Q&A 중심." \
  "===== detailed.md =====" \
  "$(cat "$DIR/detailed.md")
===== summary.md =====
$(cat "$DIR/summary.md")")

python3 ~/.claude/skills/agent-bridge/bridge.py \
  --target codex \
  --dir "/mnt/c/Users/ms211/2026_1_class_lecture" \
  send "$MSG" \
  --topic "ch02-verify"
