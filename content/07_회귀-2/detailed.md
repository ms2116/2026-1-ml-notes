---
chapter: 07
title: 회귀-2 (경사하강법, 규제, 교차검증)
tags:
  - 기말대비
  - 회귀
  - 경사하강법
  - 규제
  - Lasso
  - Ridge
summary: "[[summary]]"
up: "[[../_MOC|ML 기말 MOC]]"
prev: "[[../06_회귀-1/detailed|06. 회귀-1]]"
next: "[[../08_회귀-3/detailed|08. 회귀-3]]"
---

# Ch07. 회귀-2 — 자세히 보기

## 0. 이 챕터에서 배울 것

Ch06이 "회귀의 기초"였다면, Ch07은 **"회귀를 실전에 쓸 수 있게 만드는 기술"** 들을 모아 본다.

- **정규방정식의 한계** — 왜 경사하강법이 필요한가
- **경사하강법(GD)** — 학습률, 발산, 지역 최솟값
- **확률적 경사하강법(SGD)** — 시간·메모리 문제 해결
- **Epoch / Batch size / Iteration**의 정확한 관계
- 과적합과 **규제(Regularization)** 의 직관
- **L1 규제 = Lasso** vs **L2 규제 = Ridge** 의 본질적 차이
- **Elastic Net** — 둘의 절충
- 규제 비율 $\lambda$(alpha)를 어떻게 고를까 — **k-fold 교차검증**

이 챕터를 익히면 회귀뿐 아니라 거의 모든 ML 모델의 학습 방법론을 공유한다.

---

## 1. 정규방정식의 한계

> 강의 슬라이드 p2~p4

Ch06에서 정규방정식 $\mathbf{w} = (\mathbf{X}^T \mathbf{X})^{-1} \mathbf{X}^T \mathbf{Y}$로 한 번에 해를 구했다. 깔끔하지만 한계가 있다.

| 단점 | 이유 |
| --- | --- |
| **시간** | $(X^T X)^{-1}$ 계산이 $O(n^3)$ — 특성 수 $n$이 2배가 되면 시간 8배 |
| **메모리** | 전체 데이터를 메모리에 올려야 함 ($X^T X$ 크기 $n \times n$) |
| **과적합** | 다항 회귀 차수가 너무 높으면 그대로 학습 → 일반화 저하 |

→ 더 효율적이고 유연한 학습 방법이 필요. = **경사하강법(GD)**.

---

## 2. 경사 하강법 (Gradient Descent)

> 강의 슬라이드 p5~p9

> **목적 함수를 최소화하기 위해 파라미터를 반복적으로 조정**하는 최적화 알고리즘.

### 핵심 아이디어

- **현재 위치에서 손실 함수의 기울기를 계산** → 기울기의 반대 방향으로 한 걸음 이동.
- 반복하면 최솟값에 도달.

### 업데이트 식

$$w_{n+1} = w_n - \eta \nabla_w \text{MSE}(w)$$

MSE의 gradient를 풀면:
$$w_{n+1} = w_n - \eta \cdot \frac{1}{m} X^T (Xw - y)$$

### 학습률 $\eta$ — 가장 중요한 하이퍼파라미터

> 강의 슬라이드 p6~p8

| 학습률 | 동작 | 결과 |
| --- | --- | --- |
| **너무 작음** | 한 걸음이 너무 작음 | 수렴까지 시간이 매우 김 |
| **적당** | 자연스럽게 최솟값 도달 | ✅ |
| **너무 큼** | 최솟값을 **건너뛰어** 반대편으로 | **발산(overshooting)** |

```mermaid
flowchart LR
  S([현재 w]):::ai ==> G([기울기 계산]):::ml
  G ==> M([학습률만큼<br/>반대 방향 이동]):::ml
  M ==> N([새 w]):::dl
  N -. 반복 .-> S

  classDef ai fill:#EFF6FF,stroke:#2563EB,color:#172554,stroke-width:2px;
  classDef ml fill:#FEF3C7,stroke:#D97706,color:#422006,stroke-width:2px;
  classDef dl fill:#FEE2E2,stroke:#DC2626,color:#450A0A,stroke-width:2px;
```

> 💡 **하이퍼파라미터** = 사람이 값을 정해야 하는 파라미터 (학습률, 규제 강도 등). 학습으로 자동 결정되는 가중치($w$)와 구분.

### GD의 한계

> 강의 슬라이드 p9

- **볼록 함수(convex)** 가 아니면 최솟값 도달을 **보장 못 함**.
- 비선형 모델에서 손실 함수가 볼록하지 않으면 **지역 최솟값(local minimum)** 에 갇힐 수 있음.
- 선형 회귀의 MSE는 다행히 볼록 — GD가 잘 작동.

---

## 3. 확률적 경사 하강법 (SGD)

> 강의 슬라이드 p10~p13

기본 GD는 **매 업데이트마다 전체 데이터**의 gradient를 계산. 데이터가 많으면 계산·메모리 부담.

### SGD의 아이디어

> **한 번의 업데이트에 일부(또는 한 개) 데이터만 사용.**

- Batch GD: 한 번 업데이트에 **전체** 데이터.
- **SGD**: 한 번 업데이트에 **샘플 1개**.
- **Mini-batch GD**: 한 번 업데이트에 **일부**(예: 32, 64개).

### SGD의 장단점

| 측면 | 장점 | 단점 |
| --- | --- | --- |
| 메모리 | 작은 배치만 메모리에 → **대용량 데이터 가능** | — |
| 속도 | 한 번 업데이트가 빠름 | 반복 횟수는 많음 |
| 안정성 | — | **불안정** (샘플마다 방향 출렁) |
| 지역 최솟값 | **탈출 가능** (불안정성이 오히려 도움) | 최적값 근처에서 못 멈추고 맴돌 수 있음 |

> 💡 SGD의 노이즈가 단점이자 장점 — local minimum에 빠진 GD를 "흔들어 깨우는" 효과.

---

## 4. Epoch / Batch size / Iteration

> 강의 슬라이드 p14

학습량을 정확히 세려면 세 용어의 관계를 알아야 한다.

| 용어 | 정의 |
| --- | --- |
| **Epoch** | 전체 데이터를 한 번 다 보고 학습 완료 |
| **Batch size** | 한 번 업데이트에 사용하는 데이터 양 |
| **Iteration** | Batch size로 전체 데이터를 도는 데 필요한 반복 수 |

### 관계식

$$\text{Iteration per Epoch} = \frac{\text{전체 데이터 수}}{\text{Batch size}}$$

#### 예

- 데이터 1000개, Batch size = 100 → 1 epoch = 10 iteration.
- 10 epoch 학습 = 총 100 iteration.

### sklearn의 `SGDRegressor`

> 강의 슬라이드 p15

```python
from sklearn.linear_model import SGDRegressor
model = SGDRegressor(max_iter=1000, tol=1e-3, eta0=0.01)
model.fit(X_train, y_train)
```

| 파라미터 | 의미 |
| --- | --- |
| `max_iter` | 학습 반복 횟수 (epoch 수) |
| `tol` | 학습 중단 시점 (early stopping). loss 감소가 tol 미만이면 멈춤 |
| `eta0` | 초기 학습률 |

---

## 5. 과적합 (Overfitting)

> 강의 슬라이드 p16~p18

Ch04에서 이미 다룬 개념이지만, 회귀에 특화해서 다시 본다.

### 원인

> 강의 슬라이드 p16

1. **데이터 부족** — 적은 표본으로 패턴 추정.
2. **모델의 표현력이 너무 큼** — 다항 회귀 차수 ↑, 복잡한 모델.

### 다항 회귀의 함정

> 강의 슬라이드 p17~p18

- 10차 다항 회귀로 비선형 데이터를 학습 → 학습 데이터엔 완벽 fit.
- 하지만 새 데이터엔 들쭉날쭉. 곡선이 학습 점들에 맞춰 출렁댐.

→ **모델 복잡도를 줄이지 않고 과적합을 잡는 도구**가 필요. = **규제(Regularization)**.

---

## 6. 규제 (Regularization)

> 강의 슬라이드 p19

> **가중치 $w$가 너무 큰 값을 가지지 않도록 손실 함수에 페널티를 추가.**

### 직관

- 10차 다항 회귀라도 **각 차수의 계수($w_i$)가 매우 작으면** 곡선이 부드러워짐.
- 차수를 줄이는 것과 비슷한 효과를 **계수 크기 통제**로 달성.

```mermaid
flowchart TD
  J([기존 손실 J0]):::ai ==> JR([규제 추가 J = J0 + αΩw]):::ml
  JR ==> W1[w 크기 작아짐]:::dl
  W1 ==> W2[곡선 부드러워짐]:::dl
  W2 ==> W3[과적합 완화]:::dl

  classDef ai fill:#EFF6FF,stroke:#2563EB,color:#172554,stroke-width:2px;
  classDef ml fill:#FEF3C7,stroke:#D97706,color:#422006,stroke-width:2px;
  classDef dl fill:#FEE2E2,stroke:#DC2626,color:#450A0A,stroke-width:2px;
```

### 규제 강도 $\alpha$ ($\lambda$)

- 페널티 항 앞에 곱해지는 계수.
- $\alpha$ 클수록 → 가중치 더 작게 → 모델 더 단순.
- $\alpha$ 작을수록 → 페널티 약함 → 원래 학습과 비슷.

---

## 7. L1 규제 — Lasso 회귀

> 강의 슬라이드 p20~p21

### 정의

$$J(\theta) = \text{MSE}(\theta) + \alpha \sum_{i=1}^{n} |\theta_i|$$

- 가중치의 **절댓값 합**을 추가.
- 이 규제가 추가된 선형 회귀 = **Lasso 회귀**.

### Lasso의 핵심 특징

> 강의 슬라이드 p21

| 특징 | 설명 |
| --- | --- |
| **희소성(sparsity)** | 일부 가중치가 정확히 **0이 됨** → 해당 특성 자동 제거 |
| **자동 특성 선택** | 중요한 특성만 남기는 효과 |
| **해석 가능** | "어떤 특성이 정말 중요한가" 파악 쉬움 |

> 💡 Lasso의 별명: **"특성 선택자"**.

---

## 8. L2 규제 — Ridge 회귀

> 강의 슬라이드 p22~p23

### 정의

$$J(\theta) = \text{MSE}(\theta) + \alpha \sum_{i=1}^{n} \theta_i^2$$

- 가중치의 **제곱 합**을 추가.
- 이 규제가 추가된 선형 회귀 = **Ridge 회귀**.

### Ridge의 핵심 특징

> 강의 슬라이드 p23

| 특징 | 설명 |
| --- | --- |
| **모든 특성 유지** | 가중치를 균일하게 작게 만들지만 0으로 만들진 않음 |
| **높은 안정성** | 특성 간 상관관계가 높을 때 안정적 |
| **상관 특성 처리** | 비슷한 특성 둘이 있으면 둘에 가중치를 적당히 나눠줌 |

> 💡 Ridge의 별명: **"특성 보존자"**.

### Lasso vs Ridge 핵심 비교

```mermaid
flowchart TD
  REG([규제]):::ai ==> L1([L1 = Lasso<br/>절댓값 합]):::ml
  REG ==> L2([L2 = Ridge<br/>제곱 합]):::dl

  L1 ==> L1A[일부 가중치 0]:::sub
  L1 ==> L1B[자동 특성 선택]:::sub
  L1 ==> L1C[해석 쉬움]:::sub

  L2 ==> L2A[모든 가중치 0 아님]:::sub
  L2 ==> L2B[균일하게 작게]:::sub
  L2 ==> L2C[안정성 높음]:::sub

  classDef ai fill:#EFF6FF,stroke:#2563EB,color:#172554,stroke-width:2px;
  classDef ml fill:#FEF3C7,stroke:#D97706,color:#422006,stroke-width:2px;
  classDef dl fill:#FEE2E2,stroke:#DC2626,color:#450A0A,stroke-width:2px;
  classDef sub fill:#F8FAFC,stroke:#94A3B8,color:#334155,stroke-width:1px;
```

| 측면 | Lasso (L1) | Ridge (L2) |
| --- | --- | --- |
| 페널티 | $\sum |w_i|$ | $\sum w_i^2$ |
| 결과 | 일부 $w$가 정확히 0 | 모든 $w$가 작아지지만 0은 아님 |
| 특성 선택 | ✅ 자동 | ❌ 모두 유지 |
| 상관 높은 특성 | 하나만 살림 (나머지 0) | 둘 다 약하게 살림 |
| 사용 시기 | 특성 많고 일부만 중요할 때 | 모든 특성이 어느 정도 의미 있을 때 |

### 시각적 직관

> 강의 슬라이드 p26~p27

- **L1 페널티의 등고선** = 다이아몬드(◇) 모양 → 꼭짓점이 축 위에 → 가중치가 0이 되는 해가 자주 선택됨.
- **L2 페널티의 등고선** = 원 모양 → 부드럽게 줄어들기만 함, 0이 되지 않음.

---

## 9. Elastic Net

> 강의 슬라이드 p24

> **L1과 L2 둘 다 함께 적용** — Lasso와 Ridge의 절충.

$$J(\theta) = \text{MSE}(\theta) + \alpha \left[ r \sum |\theta_i| + (1-r) \sum \theta_i^2 \right]$$

- $r$ = `l1_ratio` (L1 비율). 0이면 Ridge만, 1이면 Lasso만.
- 특성 선택 효과(L1) + 안정성(L2) 둘 다 얻음.

### 언제 쓰는가

- **특성이 많고**, **상관관계도 강할 때**.
- 순수 Lasso는 상관 특성 중 하나만 살리는 경향이 있어 정보 손실. Elastic Net이 더 안전.

---

## 10. 규제 강도 $\alpha$ 선택 — Cross Validation

> 강의 슬라이드 p28~p31

### $\alpha$의 영향

> 강의 슬라이드 p28

| $\alpha$ | 동작 | 결과 |
| --- | --- | --- |
| **너무 큼** | 페널티가 압도적 | 모델이 **과도하게 단순화** → Underfitting |
| **적당** | 균형 | ✅ |
| **너무 작음** | 페널티 거의 없음 | 규제 효과 없음 → 원래 과적합 그대로 |

### 어떻게 고를까?

> 강의 슬라이드 p29

> **정형화된 공식 없음.** 여러 $\alpha$를 시도해보고 가장 좋은 걸 고름.

문제: Test 셋을 보면 안 됨 (Data Leakage).
해결: **k-fold Cross Validation**.

### k-fold Cross Validation

> 강의 슬라이드 p30~p31

1. 학습 데이터를 **k개 fold**로 분할.
2. 그중 **k-1개로 학습**, **1개로 검증**.
3. 검증 fold를 바꿔가며 **k번 반복** → 평균 성능 = 그 $\alpha$의 점수.
4. 가장 좋은 $\alpha$ 선택.
5. 그 $\alpha$로 **전체 학습 데이터** 재학습 → Test로 최종 평가.

```mermaid
flowchart TD
  TR([Train 데이터]):::ai ==> SP[k개 fold 분할]:::ml
  SP ==> L1[fold 1: 검증<br/>나머지 학습]:::sub
  SP ==> L2[fold 2: 검증<br/>나머지 학습]:::sub
  SP ==> Lk[fold k: 검증<br/>나머지 학습]:::sub
  L1 ==> AVG[k번의 결과 평균]:::dl
  L2 ==> AVG
  Lk ==> AVG
  AVG ==> BEST([최적 α 선택]):::ai

  classDef ai fill:#EFF6FF,stroke:#2563EB,color:#172554,stroke-width:2px;
  classDef ml fill:#FEF3C7,stroke:#D97706,color:#422006,stroke-width:2px;
  classDef dl fill:#FEE2E2,stroke:#DC2626,color:#450A0A,stroke-width:2px;
  classDef sub fill:#F8FAFC,stroke:#94A3B8,color:#334155,stroke-width:1px;
```

### 보통의 k

- k=5 또는 k=10이 가장 많이 쓰임.
- k가 크면 정확하지만 시간 ↑.

---

## 11. sklearn의 규제 모델들

> 강의 슬라이드 p32~p34

### Ridge / Lasso / ElasticNet

```python
from sklearn.linear_model import Ridge, Lasso, ElasticNet

ridge = Ridge(alpha=1.0)
lasso = Lasso(alpha=0.1)
elastic = ElasticNet(alpha=0.1, l1_ratio=0.5)
```

| 모델 | 주요 파라미터 |
| --- | --- |
| `Ridge` | `alpha` (규제 강도) |
| `Lasso` | `alpha` |
| `ElasticNet` | `alpha`, **`l1_ratio`** (0=Ridge, 1=Lasso) |

### SGDRegressor에서의 규제

```python
SGDRegressor(penalty='l2', alpha=0.0001)  # L2 (기본값)
SGDRegressor(penalty='l1')                # L1
SGDRegressor(penalty='elasticnet', l1_ratio=0.5)
```

| 파라미터 | 의미 |
| --- | --- |
| `penalty` | 'l1', 'l2', 'elasticnet' |
| `alpha` | 규제 강도 |

---

## 12. 다음 챕터로 가기 전에 정리

이 챕터의 핵심을 한 줄씩 다시 짚는다.

- **정규방정식의 한계**: 시간 $O(n^3)$, 메모리, 과적합 → GD/SGD가 필요.
- **경사하강법**: 손실의 기울기 반대 방향으로 $w$ 이동. 학습률 $\eta$가 핵심.
- **학습률 함정**: 너무 작으면 느림, 너무 크면 **발산**.
- **GD 한계**: 볼록 함수가 아니면 **local minimum**.
- **SGD**: 한 번 업데이트에 일부 데이터만. 메모리 ↓, 불안정성으로 local 탈출 가능.
- **Epoch/Batch size/Iteration**: 학습량을 세는 세 단위.
- **과적합**: 데이터 부족 또는 모델 복잡도 ↑ 가 원인.
- **규제**: 가중치 크기를 통제해 과적합 완화.
- **Lasso (L1)**: 일부 $w$를 0으로 → **특성 선택**.
- **Ridge (L2)**: 모든 $w$ 작게 → **안정성**.
- **Elastic Net**: 둘의 절충. 상관 특성 많을 때 유리.
- **$\alpha$ 선택**: **k-fold Cross Validation**으로 탐색.

다음 챕터는 회귀를 **분류 문제로 변형**한 **로지스틱 회귀**.

→ [[../08_회귀-3/detailed|Ch08. 회귀-3 (로지스틱 회귀)]]
