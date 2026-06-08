---
chapter: 04
title: 기계학습 개요-3 — 요약
tags:
  - 기말대비
  - 요약
detailed: "[[detailed]]"
up: "[[../_MOC|ML 기말 MOC]]"
---

# Ch04. 기계학습 개요-3 — 요약

> 자세한 흐름은 [[detailed]]. 여기는 시험 직전 빠르게 훑는 용도.

---

## 30초 요약

- ML은 **통계적 추정**. Hoeffding이 "표본 크기 $N$이 크면 $\nu \approx \mu$"를 보장.
- 학습이 통하려면 데이터가 **i.i.d.** (독립 + 동일 분포).
- **$E_{\text{in}}$** (학습 오차) vs **$E_{\text{out}}$** (일반화 오차). 진짜 목표는 $E_{\text{out}}$.
- 학습 성공 조건: $E_{\text{in}} \approx 0$ AND $E_{\text{out}} \approx E_{\text{in}}$.
- 노이즈: target은 함수 $y=f(x)$가 아니라 분포 $P(y \mid x)$.
- **Overfitting**: $E_{\text{in}}$ ↓ 인데 $E_{\text{out}}$ ↑. 모델 복잡도가 너무 크면 노이즈까지 외움.
- **Bias-Variance Trade-off**: 복잡도 ↑ → Bias ↓ Variance ↑. 둘 사이 sweet spot이 ML 튜닝의 핵심.

---

## 한 장 정리

```mermaid
mindmap
  root((Ch04 일반화))
    통계적 추정
      구슬 통 비유
      Hoeffding 부등식
      N 클수록 정확
    iid 조건
      Independent
      Identically Distributed
    두 가지 오차
      E_in 학습 오차
      E_out 일반화 오차
    노이즈
      target function
      target distribution
      P y given x
    Overfitting
      복잡도 높음
      노이즈까지 학습
    Bias-Variance
      Bias 편향
      Variance 분산
      trade-off
```

---

## 핵심 표 1 — Hoeffding's Inequality 한 줄

$$P[|\nu - \mu| > \epsilon] \leq 2 e^{-2 \epsilon^2 N}$$

| 의미 | 직관 |
| --- | --- |
| $N$이 크면 우변 → 0 | 데이터가 많으면 표본 비율로 진짜 비율 잘 추정 |
| $\epsilon$이 크면 우변 → 0 | 허용 오차가 크면 그 안에 들어올 확률 큼 |

→ ML 학습이 **통계적으로 성립하는 이론적 근거**.

---

## 핵심 표 2 — i.i.d. 두 글자

| 글자 | 풀이 | 깨지는 예 |
| --- | --- | --- |
| **i** | Independent (독립) | 시계열 데이터 (어제가 오늘에 영향) |
| **i.d.** | Identically Distributed | 학습/평가 분포가 다름 |

---

## 핵심 표 3 — E_in vs E_out

| 기호 | 이름 | 측정 가능? |
| --- | --- | --- |
| $E_{\text{in}}(g)$ | 학습 데이터 오차 | ✅ 학습 데이터로 직접 |
| $E_{\text{out}}(g)$ | 일반화 오차 (진짜 목표) | ❌ 직접 불가, **Test 셋으로 간접 추정** |

학습 성공 조건 = **두 가지 동시 만족**:
1. $E_{\text{in}} \approx 0$
2. $E_{\text{out}} \approx E_{\text{in}}$

---

## 핵심 표 4 — FP vs FN 비대칭 (시험 단골)

| 상황 | 위험한 오류 | 우선 지표 |
| --- | --- | --- |
| 신용카드 승인 | FN (정상 고객 거부) | Recall ↑ |
| 국정원 보안 인가 | FP (스파이 통과) | Precision ↑ |
| 암 진단 | FN (환자 놓침) | Recall ↑ |
| 스팸 필터 | FP (정상 메일 차단) | Precision ↑ |

→ "**도메인 맥락**이 어떤 오류가 더 비싼지를 결정"

---

## 핵심 표 5 — Target Function vs Target Distribution

| 구분 | 형태 | 노이즈 처리 |
| --- | --- | --- |
| Target Function | $y = f(x)$ | 같은 $x$ → 같은 $y$ (노이즈 없음 가정) |
| Target Distribution | $P(y \mid x)$ | 같은 $x$여도 $y$가 확률적 (노이즈 허용) |

데이터 생성 확률: $P(x, y) = P(x) \cdot P(y \| x)$

---

## 핵심 표 6 — Overfitting

| 징후 | 의미 |
| --- | --- |
| $E_{\text{in}}$ 매우 작음 | 학습 데이터 외움 |
| $E_{\text{out}} \gg E_{\text{in}}$ | 일반화 실패 |
| 학습 진행할수록 $E_{\text{out}}$ 다시 증가 | 노이즈까지 학습 |

해결:
- 모델 복잡도 ↓
- 데이터 ↑
- 규제 (Ridge/Lasso)
- 조기 종료
- 앙상블
- 드롭아웃 (DL)

---

## 핵심 표 7 — Bias-Variance Trade-off (시험 핵심)

| 모델 복잡도 | Bias | Variance | 증상 |
| --- | --- | --- | --- |
| 낮음 (단순) | **높음** | 낮음 | **Underfitting** |
| 적당 | 낮음 | 낮음 | **Sweet Spot** ✅ |
| 높음 (복잡) | 낮음 | **높음** | **Overfitting** |

분해 식 (참고):
$$E_{\text{out}} \approx \text{Bias}^2 + \text{Variance} + \text{Irreducible Noise}$$

- **Irreducible Noise**: 어떤 모델로도 못 줄임 (데이터 자체의 노이즈)

---

## 핵심 개념 Q&A

> 시험 중요도 높은 순.

**Q. Bias-Variance Trade-off가 뭔가?**
A. 모델 복잡도 ↑ → Bias ↓ Variance ↑. 반대로 가면 반대. **하나를 줄이면 다른 하나가 늘어남.** 둘 합을 최소화하는 sweet spot이 좋은 모델.

**Q. Bias가 크다는 것은?**
A. 평균 예측과 실제 값의 차이가 큼 → 모델이 **너무 단순해서** 진실을 못 잡음 → **Underfitting**.

**Q. Variance가 크다는 것은?**
A. 데이터 바뀔 때마다 예측이 들쭉날쭉 → 모델이 **너무 복잡해서** 데이터에 과민 → **Overfitting**.

**Q. Overfitting의 정의는?**
A. **In-sample error는 감소하는데 Out-of-sample error는 오히려 증가**하는 현상. 학습 데이터의 노이즈까지 외워서 발생.

**Q. 학습이 잘 됐다는 두 가지 조건?**
A. ① $E_{\text{in}} \approx 0$ (학습 데이터 잘 맞춤), ② $E_{\text{out}} \approx E_{\text{in}}$ (새 데이터에도 비슷한 성능).

**Q. Hoeffding's Inequality의 의미?**
A. $N$이 크면 **표본에서 본 비율 $\nu$가 진짜 비율 $\mu$에 가깝다**는 것을 확률적으로 보장. ML 학습이 통계적으로 성립하는 근거.

**Q. i.i.d.의 두 의미?**
A. **Independent** (각 데이터가 다른 데이터에 영향 X), **Identically Distributed** (모두 같은 분포에서 나옴).

**Q. Target Function이 함수가 아닐 수도 있나?**
A. 노이즈가 있으면 같은 $x$여도 $y$가 다를 수 있음. 그래서 함수 $y=f(x)$ 대신 **분포 $P(y \mid x)$** 로 모델링.

**Q. $E_{\text{out}}$을 직접 측정할 수 있나?**
A. ❌ 진짜 모든 새 데이터에 접근 불가. **Test 셋**으로 **간접 추정**할 뿐.

**Q. Overfitting의 주요 해결법?**
A. 모델 복잡도 ↓, 데이터 ↑, **규제(Regularization)**, **조기 종료**, **앙상블**, 드롭아웃 (DL).

**Q. Bias-Variance 분해 식의 세 번째 항은?**
A. **Irreducible Noise** — 데이터 자체의 노이즈. 어떤 모델로도 줄일 수 없는 한계.

**Q. 같은 분류 문제에서 FP/FN 우선순위는 어떻게 정하나?**
A. **도메인 맥락**에 따라 다름. 신용카드는 FN이 위험, 국정원은 FP가 위험.

---

## 흔한 함정

| 함정 | 정답 |
| --- | --- |
| "학습 오차가 0이면 좋은 모델" | ❌ 일반화 오차가 같이 작아야 함 |
| "복잡한 모델이 항상 좋다" | ❌ Overfitting 위험. 복잡도가 너무 크면 노이즈까지 학습 |
| "Bias와 Variance는 따로 줄일 수 있다" | ❌ **트레이드오프**. 하나를 줄이면 다른 하나가 늘어남 |
| "i.i.d. 안 만족해도 학습 OK" | ❌ Hoeffding이 성립 안 함 → 일반화 보장 X |
| "Hoeffding은 데이터 양과 무관" | ❌ **N이 클수록** 오차 확률 작아짐 |
| "Target은 항상 함수다" | ❌ 노이즈 있으면 **분포** $P(y \mid x)$ |
| "Irreducible noise는 모델 좋게 만들면 줄일 수 있다" | ❌ 데이터 자체의 한계. 어떤 모델로도 못 줄임 |
| "Underfitting은 Variance가 큰 상태" | ❌ Underfitting = **Bias 큼**, Variance 작음 |
| "Overfitting은 Bias가 큰 상태" | ❌ Overfitting = **Variance 큼**, Bias 작음 |
| "FP가 FN보다 항상 더 나쁘다" | ❌ 도메인에 따라 다름 |

---

## 진단 - 처방 의사결정

```mermaid
flowchart TD
  D([학습 결과 점검]):::ai
  D ==> Q1{E_in 낮은가?}:::ml
  Q1 -- No --> UF([Underfitting<br/>Bias 큼]):::dl
  UF --> UFFIX[복잡도 ↑<br/>특성 추가<br/>학습 더]:::sub
  Q1 -- Yes --> Q2{E_out E_in?}:::ml
  Q2 -- No, 큰 차이 --> OF([Overfitting<br/>Variance 큼]):::dl
  OF --> OFFIX[복잡도 ↓<br/>데이터 추가<br/>규제<br/>앙상블]:::sub
  Q2 -- Yes, 비슷 --> OK([좋은 모델 ✅]):::ai

  classDef ai fill:#EFF6FF,stroke:#2563EB,color:#172554,stroke-width:2px;
  classDef ml fill:#FEF3C7,stroke:#D97706,color:#422006,stroke-width:2px;
  classDef dl fill:#FEE2E2,stroke:#DC2626,color:#450A0A,stroke-width:2px;
  classDef sub fill:#F8FAFC,stroke:#94A3B8,color:#334155,stroke-width:1px;
```

---

## 자세히 보기

- [[detailed#1. 학습은 통계적 추정이다 — 구슬 통 비유|통계적 추정 + Hoeffding]]
- [[detailed#2. i.i.d. — 학습이 통하기 위한 조건|i.i.d. 조건]]
- [[detailed#3. In-sample Error vs Out-of-sample Error|E_in vs E_out]]
- [[detailed#4. 오차의 비대칭성 — FP vs FN 어느 게 더 위험한가|FP vs FN 비대칭]]
- [[detailed#5. 노이즈 타겟 — Target Function에서 Target Distribution으로|노이즈 타겟]]
- [[detailed#6. 과적합 (Overfitting)|Overfitting]]
- [[detailed#7. Bias-Variance Trade-off — ML의 가장 본질적인 trade-off|Bias-Variance]]

→ 다음 챕터: [[../05_기계학습_프로젝트/summary|Ch05. 기계학습 프로젝트]]
