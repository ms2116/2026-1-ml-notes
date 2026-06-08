---
chapter: 07
title: 회귀-2 — 요약
tags:
  - 기말대비
  - 요약
detailed: "[[detailed]]"
up: "[[../_MOC|ML 기말 MOC]]"
---

# Ch07. 회귀-2 — 요약

> 자세한 흐름은 [[detailed]]. 여기는 시험 직전 빠르게 훑는 용도.

---

## 30초 요약

- **정규방정식 한계**: 시간 $O(n^3)$, 메모리, 과적합 → GD/SGD가 필요.
- **GD**: 손실 기울기 반대 방향으로 $w$ 이동. **학습률 $\eta$가 핵심**.
- **SGD**: 한 번에 일부 데이터만. 메모리 ↓, 불안정성으로 local 탈출.
- **Epoch / Batch size / Iteration**: 학습량 단위.
- **규제(Regularization)**: 가중치 크기 통제 → 과적합 완화.
- **Lasso (L1)**: 일부 $w$를 0으로 → **자동 특성 선택**.
- **Ridge (L2)**: 모든 $w$를 작게 → **안정성**.
- **Elastic Net**: L1+L2 절충.
- **$\alpha$ 선택**: **k-fold Cross Validation**.

---

## 한 장 정리

```mermaid
mindmap
  root((Ch07 회귀-2))
    정규방정식 한계
      시간 O n3
      메모리
      과적합
    경사하강법 GD
      기울기 반대
      학습률 eta
      너무 작 느림
      너무 큰 발산
      Local minimum
    SGD
      일부 데이터
      메모리 절약
      불안정 local 탈출
    학습 단위
      Epoch
      Batch size
      Iteration
    규제
      L1 Lasso
      L2 Ridge
      Elastic Net
    Lasso L1
      일부 w 0
      자동 특성 선택
    Ridge L2
      모든 w 작게
      안정성
    하이퍼파라미터 선택
      k-fold CV
```

---

## 핵심 표 1 — 정규방정식 vs GD/SGD

| 측면 | 정규방정식 | GD | SGD |
| --- | --- | --- | --- |
| 방식 | 닫힌 식 1회 | 전체 데이터 반복 | 일부 데이터 반복 |
| 시간 복잡도 | $O(n^3)$ | $O(n)$ per step | $O(1)$ per step |
| 메모리 | 큰 | 큰 | 작음 |
| 학습률 | 없음 | 있음 | 있음 |
| 안정성 | — | 안정 | 불안정 (local 탈출 ↑) |

---

## 핵심 표 2 — 학습률 영향

| 학습률 | 동작 |
| --- | --- |
| 너무 작음 | 수렴 매우 느림 |
| 적당 | 자연스럽게 도달 ✅ |
| **너무 큼** | **발산 (overshooting)** |

---

## 핵심 표 3 — Epoch/Batch/Iteration (시험 단골)

| 용어 | 의미 |
| --- | --- |
| **Epoch** | 전체 데이터 한 번 다 봄 |
| **Batch size** | 한 번 업데이트에 쓰는 데이터 양 |
| **Iteration** | Epoch당 업데이트 횟수 = 전체 데이터 / Batch size |

> 예: 데이터 1000개, Batch 100 → 1 epoch = 10 iteration.

---

## 핵심 표 4 — Lasso vs Ridge (시험 핵심!)

| 측면 | **Lasso (L1)** | **Ridge (L2)** |
| --- | --- | --- |
| 페널티 | $\sum |w_i|$ | $\sum w_i^2$ |
| 가중치 결과 | **일부 정확히 0** | 모두 작아지지만 **0 아님** |
| 특성 선택 | ✅ 자동 | ❌ |
| 등고선 모양 | ◇ 다이아몬드 (꼭짓점 축에) | 원 |
| 상관 높은 특성 | 하나만 살림 | 둘 다 약하게 |
| 사용 | 특성 많고 일부만 중요 | 모든 특성 의미 있음 |

---

## 핵심 표 5 — 규제 $\alpha$ 영향

| $\alpha$ | 효과 |
| --- | --- |
| 너무 큼 | 과도 단순화 → **Underfitting** |
| 적당 | ✅ |
| 너무 작음 | 규제 효과 없음 → 원래 **Overfitting** |

→ **k-fold CV로 탐색**.

---

## 핵심 표 6 — k-fold CV 절차

1. Train을 **k개 fold**로 분할
2. **k-1개 학습, 1개 검증** — k번 반복
3. 평균 성능 = 그 $\alpha$의 점수
4. 가장 좋은 $\alpha$ 선택
5. 전체 train으로 재학습, **Test로 최종 평가**

> 보통 k=5 또는 k=10.

---

## 핵심 표 7 — sklearn 모델

| 모델 | 페널티 | 주요 파라미터 |
| --- | --- | --- |
| `LinearRegression` | 없음 | — |
| `Ridge` | L2 | `alpha` |
| `Lasso` | L1 | `alpha` |
| `ElasticNet` | L1+L2 | `alpha`, **`l1_ratio`** |
| `SGDRegressor` | 선택 | `penalty` ('l1'/'l2'/'elasticnet'), `alpha`, `eta0` |

---

## 핵심 개념 Q&A

> 시험 중요도 높은 순.

**Q. 정규방정식의 3가지 한계?**
A. **시간 $O(n^3)$** (특성 많을 때), **메모리** (전체 데이터 필요), **과적합** (다항 회귀 시).

**Q. 경사하강법의 핵심 아이디어?**
A. 손실 함수의 **기울기 반대 방향으로** $w$를 학습률만큼 조금씩 이동. 미분 = 0 되는 곳이 최솟값.

**Q. 학습률이 너무 크면?**
A. 최솟값을 **건너뛰어 발산(overshooting)**. 손실이 오히려 커질 수 있음.

**Q. GD가 항상 전역 최솟값에 도달하는가?**
A. **볼록 함수에만 보장**. 비선형이면 **local minimum**에 갇힐 수 있음.

**Q. SGD가 GD보다 좋은 점은?**
A. ① **메모리 절약** (대용량 데이터 가능), ② **불안정성으로 local minimum 탈출 가능**.

**Q. SGD의 단점은?**
A. **학습이 불안정**. 최적값 근처에서 못 멈추고 맴돌 수 있음.

**Q. Epoch과 Iteration의 차이?**
A. **Epoch** = 전체 데이터 한 번 다 본 단위. **Iteration** = 한 번의 파라미터 업데이트. Iteration per Epoch = 전체 데이터 / Batch size.

**Q. 규제(Regularization)란?**
A. 손실 함수에 **가중치 크기 페널티를 추가**해서 $w$가 너무 커지지 않게 함 → 과적합 완화.

**Q. Lasso의 핵심 효과?**
A. **L1 페널티** → 일부 가중치가 **정확히 0**이 됨 → **자동 특성 선택**.

**Q. Ridge의 핵심 효과?**
A. **L2 페널티** → 모든 가중치가 균일하게 작아짐. 0이 되진 않음. **안정성** 높음.

**Q. Lasso와 Ridge 중 언제 무엇?**
A. **특성이 많고 일부만 중요할 것 같으면 Lasso**. **모든 특성이 의미 있을 것 같으면 Ridge**. 둘 다 애매하면 **Elastic Net**.

**Q. Elastic Net의 `l1_ratio` 의미?**
A. L1과 L2의 **비율**. 0이면 Ridge, 1이면 Lasso, 중간이면 둘 다 적용.

**Q. 규제 강도 $\alpha$가 너무 크면?**
A. **Underfitting**. 모델이 과도하게 단순화.

**Q. $\alpha$ 선택 방법?**
A. 정형화된 공식 없음. **k-fold Cross Validation**으로 여러 값 시도해서 최적 선택.

**Q. k-fold CV에서 Test 셋을 어떻게 사용?**
A. CV는 **Train 셋 내부에서만** 수행. Test는 **최종 평가에 한 번**만 사용.

---

## 흔한 함정

| 함정 | 정답 |
| --- | --- |
| "Lasso는 모든 가중치를 작게 만듬" | ❌ 일부는 **정확히 0**. Ridge가 모두 작게 |
| "Ridge는 특성 선택 효과 있음" | ❌ Lasso만. Ridge는 0으로 안 만듦 |
| "$\alpha$를 키울수록 좋은 모델" | ❌ 너무 크면 underfitting |
| "정규방정식은 항상 GD보다 좋음" | ❌ 특성 많거나 데이터 큰 경우 GD가 유리 |
| "SGD는 GD보다 항상 빠름" | △ 한 step은 빠르지만 반복 많음 |
| "SGD는 불안정해서 쓰면 안 됨" | ❌ 그 불안정성이 **local minimum 탈출**에 도움 |
| "k-fold CV에서 Test도 fold에 포함" | ❌ Test는 **최종 한 번만**. CV는 Train 내부 |
| "Elastic Net = Lasso + Ridge 평균" | △ 두 페널티를 함께 적용. l1_ratio로 비율 조절 |
| "Batch size = Iteration" | ❌ 두 개념 다름. Iteration = epoch당 업데이트 횟수 |
| "Lasso는 상관 높은 특성을 모두 살림" | ❌ Lasso는 하나만 살리는 경향. Ridge가 둘 다 살림 |

---

## 자세히 보기

- [[detailed#1. 정규방정식의 한계|정규방정식 한계]]
- [[detailed#2. 경사 하강법 (Gradient Descent)|GD]]
- [[detailed#3. 확률적 경사 하강법 (SGD)|SGD]]
- [[detailed#4. Epoch / Batch size / Iteration|학습 단위]]
- [[detailed#5. 과적합 (Overfitting)|과적합]]
- [[detailed#6. 규제 (Regularization)|규제 도입]]
- [[detailed#7. L1 규제 — Lasso 회귀|Lasso]]
- [[detailed#8. L2 규제 — Ridge 회귀|Ridge]]
- [[detailed#9. Elastic Net|Elastic Net]]
- [[detailed#10. 규제 강도 $\alpha$ 선택 — Cross Validation|CV]]

→ 다음 챕터: [[../08_회귀-3/summary|Ch08. 회귀-3 (로지스틱 회귀)]]
