---
chapter: 11
title: SVM (Support Vector Machine)
tags:
  - 기말대비
  - SVM
  - Margin
  - Kernel
summary: "[[summary]]"
up: "[[../_MOC|ML 기말 MOC]]"
prev: "[[../10_앙상블/detailed|10. 앙상블]]"
next: "[[../12_clustering/detailed|12. Clustering]]"
---

# Ch11. SVM — 자세히 보기

## 0. 이 챕터에서 배울 것

**"두 클래스를 가장 멀리 떨어진 경계선으로 가르는"** 분류 모델 — SVM.

- 서포트 벡터, 마진, 초평면의 정의
- **Hard Margin** vs **Soft Margin** SVM
- 슬랙 변수 $\xi$와 페널티 파라미터 $C$
- 라그랑주 승수법 — Primal vs Dual 문제
- **비선형 분류** — 다항식 특성과 한계
- **커널 트릭** (Kernel Trick) — 차원 변환 없이 고차원 내적
- 4가지 대표 커널 (Linear, Polynomial, RBF, Sigmoid)
- 다중 클래스 — OvO, OvR, 계층적
- sklearn `SVC`와 `GridSearchCV`

---

## 1. SVM이란?

> 강의 슬라이드 p2~p6

> **n차원 공간의 데이터를 (n-1)차원의 초평면(hyperplane)으로 가르는 분류 모델.**

- 2차원 데이터 → 직선으로 가름.
- 3차원 데이터 → 평면으로 가름.
- 일반화 → (n-1)차원 초평면.
- 이진 분류에 최적화.

### 결정 경계 식

$$w^T x + b = 0$$

| 조건 | 클래스 |
| --- | --- |
| $w^T x + b \geq +1$ | +1 |
| $w^T x + b \leq -1$ | -1 |

---

## 2. 서포트 벡터와 마진

> 강의 슬라이드 p5~p9

### 서포트 벡터 (Support Vectors)

> **결정 경계에 가장 가까운 데이터**들.

```mermaid
flowchart LR
  D([데이터]):::ai
  D ==> SV([서포트 벡터<br/>경계에 가장 가까움]):::dl
  D ==> O([나머지 데이터<br/>학습에 영향 적음]):::sub
  SV ==> M([마진 결정]):::ml

  classDef ai fill:#EFF6FF,stroke:#2563EB,color:#172554,stroke-width:2px;
  classDef ml fill:#FEF3C7,stroke:#D97706,color:#422006,stroke-width:2px;
  classDef dl fill:#FEE2E2,stroke:#DC2626,color:#450A0A,stroke-width:2px;
  classDef sub fill:#F8FAFC,stroke:#94A3B8,color:#334155,stroke-width:1px;
```

### 마진 (Margin)

> **두 클래스의 서포트 벡터 사이 거리.**

수식으로:
$$\text{margin} = \frac{2}{\|w\|}$$

### SVM의 핵심 아이디어

> **마진을 최대화하는 초평면 ($w, b$)을 찾자.**

직관: 마진이 클수록 새 데이터가 들어와도 잘못 분류할 가능성이 낮음 → **일반화 성능 ↑**.

---

## 3. 목적 함수 — 최대화에서 최소화로

> 강의 슬라이드 p10

마진 최대화 = $\|w\|$ 최소화.

$$\max \frac{2}{\|w\|_2} \Leftrightarrow \min \frac{1}{2} \|w\|_2 \Leftrightarrow \min \frac{1}{2} \|w\|_2^2$$

- 일반적으로 **최소화 형태**가 다루기 편함.
- 제곱은 미분이 깔끔해서 사용.

---

## 4. 특성 스케일링이 SVM에 중요한 이유

> 강의 슬라이드 p11

> SVM은 **거리(마진)** 를 기준으로 작동.
> 특성별 값 범위가 다르면 → **값이 큰 특성이 거리 계산을 압도** → 잘못된 경계.

→ **SVM 전에 반드시 스케일링** (StandardScaler 등).

---

## 5. Hard Margin vs Soft Margin

> 강의 슬라이드 p12~p17

### Hard Margin SVM

> **이상치를 허용하지 않음** — 모든 데이터가 마진 밖에 완벽히 위치.

#### 목적 함수

$$\min \frac{1}{2} \|w\|_2^2 \quad \text{subject to} \quad y_i (w^T x_i + b) \geq 1$$

#### 한계

- 데이터에 노이즈/이상치가 있으면 **해를 찾을 수 없음**.
- 억지로 맞추면 마진이 매우 좁아져 **일반화 성능 ↓**.
- 선형 분리 불가능 데이터엔 적용 불가.

### Soft Margin SVM

> **이상치를 어느 정도 허용** — 더 넓은 마진 확보.

#### 슬랙 변수 $\xi_i$ 도입

> 강의 슬라이드 p15~p16

> 데이터 $x_i$가 결정 경계를 침범하거나 잘못 분류된 정도.

| $\xi_i$ 값 | 의미 |
| --- | --- |
| $\xi_i = 0$ | 올바르게 분류, 마진 밖 |
| $0 < \xi_i < 1$ | 마진 내부에 위치 (경계 침범) |
| $\xi_i \geq 1$ | 오분류 |

#### 목적 함수

$$\min \frac{1}{2} \|w\|_2^2 + C \sum_{i=1}^{m} \xi_i$$
$$\text{subject to} \quad y_i (w^T x_i + b) \geq 1 - \xi_i$$

#### 페널티 파라미터 $C$

| $C$ | 동작 |
| --- | --- |
| **$C$가 크면** | 페널티 큼 → 이상치 허용 적음 → **Hard에 가까워짐** |
| **$C$가 작으면** | 페널티 작음 → 이상치 많이 허용 → **마진 넓어짐**, underfitting 위험 |

> 💡 LogisticRegression의 `C`와 동일한 의미 — **규제 강도의 역수**.

```mermaid
flowchart LR
  C([C 파라미터]):::ai
  C ==> CL[C 큼]:::ml
  C ==> CS[C 작음]:::ml
  CL ==> HM[Hard에 가까움<br/>마진 좁음]:::dl
  CS ==> SM[Soft 강함<br/>마진 넓음]:::dl

  classDef ai fill:#EFF6FF,stroke:#2563EB,color:#172554,stroke-width:2px;
  classDef ml fill:#FEF3C7,stroke:#D97706,color:#422006,stroke-width:2px;
  classDef dl fill:#FEE2E2,stroke:#DC2626,color:#450A0A,stroke-width:2px;
```

---

## 6. 최적화 — 라그랑주 승수법

> 강의 슬라이드 p18~p21

### 제약 조건이 있는 최적화

SVM은 단순 최소화가 아니라 **제약 조건 하의 최소화** 문제.

### 라그랑주 승수법

> **제약 조건이 있는 다변수 최적화를 제약 조건 없는 형태로 변환**.

목적 함수와 제약 조건을 하나의 식으로 통합.

### Primal vs Dual

| 형태 | 변수 | 의미 |
| --- | --- | --- |
| **Primal Problem** | $w, b$ (Primal variable) | 원래 형태 — 직접 풀기 |
| **Dual Problem** | $\alpha$ (Dual variable, 라그랑주 승수) | 변환된 형태 — 풀기 더 쉬움 |

### Dual 문제의 식

$$\max L(\alpha) = \sum_{i=1}^{m} \alpha_i - \frac{1}{2} \sum_{i=1}^{m} \sum_{j=1}^{m} \alpha_i \alpha_j y_i y_j x_i^T x_j$$

> 💡 핵심 관찰: **데이터의 내적 $x_i^T x_j$** 만 등장 → 커널 트릭의 핵심.

---

## 7. 비선형 분류 — 다항식 특성

> 강의 슬라이드 p22~p27

### 문제

대부분의 실제 데이터는 **선형 분리 불가능**.

### 해결 — 차원 확장

> **저차원에서 안 풀리는 문제를 고차원에서 풀자.**

#### 매핑 함수 $\Phi(x)$

$$x \to \Phi(x)$$

예: $x \to (x, x^2)$ 처럼 다항식 특성으로 확장.

#### 직관

1차원 직선에서 못 가르는 점들도 → 2차원 곡면 위에서는 평면으로 가를 수 있음.

### 다항식 방식의 한계

> 강의 슬라이드 p25~p27

- 차수가 높아지면:
  - **특성 수 폭증** (예: 3차원 데이터의 3차 다항식 → 20개 특성)
  - $\Phi(x_i)^T \Phi(x_j)$ 내적 **계산량 폭증**.
- **학습 속도와 메모리** 모두 문제.

→ 더 영리한 방법이 필요. = **커널 트릭**.

---

## 8. 커널 트릭 (Kernel Trick)

> 강의 슬라이드 p28~p30

### 핵심 아이디어

> **고차원으로 매핑하지 않고, 고차원 내적 결과만 계산**.

#### 수학적 트릭

매핑 함수 $\Phi$ 자체는 만들지 않고, **커널 함수 $K$** 를 사용:
$$K(x_i, x_j) = \Phi(x_i)^T \Phi(x_j)$$

→ **매핑 자체를 안 하면서 매핑한 결과만 얻음**.

### 예시

$\Phi: [x_1, x_2] \to [x_1^2, \sqrt{2} x_1 x_2, x_2^2]$의 경우:

$$\Phi(x)^T \Phi(z) = (x_1 z_1 + x_2 z_2)^2 = (x^T z)^2$$

→ 3차원으로 변환 안 하고도 단순한 2차원 내적의 제곱으로 같은 결과 얻음.

### 일반적인 커널 함수

> 강의 슬라이드 p30

| 커널 | 식 |
| --- | --- |
| **Linear** | $K(a, b) = a^T b$ |
| **Polynomial** | $K(a, b) = (\gamma a^T b + r)^d$ |
| **Gaussian RBF** | $K(a, b) = \exp(-\gamma \|a - b\|^2)$ |
| **Sigmoid** | $K(a, b) = \tanh(\gamma a^T b + r)$ |

```mermaid
flowchart TD
  K([커널 종류]):::ai
  K ==> KL[Linear<br/>선형 데이터]:::ml
  K ==> KP[Polynomial<br/>다항식 관계]:::ml
  K ==> KR[RBF<br/>가우시안, 가장 자주]:::dl
  K ==> KS[Sigmoid<br/>신경망 유사]:::sub

  classDef ai fill:#EFF6FF,stroke:#2563EB,color:#172554,stroke-width:2px;
  classDef ml fill:#FEF3C7,stroke:#D97706,color:#422006,stroke-width:2px;
  classDef dl fill:#FEE2E2,stroke:#DC2626,color:#450A0A,stroke-width:2px;
  classDef sub fill:#F8FAFC,stroke:#94A3B8,color:#334155,stroke-width:1px;
```

> 💡 **RBF**가 sklearn `SVC`의 기본 커널이고, 가장 자주 쓰임.

### RBF 커널의 $\gamma$ 의미

- **$\gamma$가 크면**: 종 모양이 좁고 뾰족 → 결정 경계가 데이터 점에 밀착 → **과적합 위험**.
- **$\gamma$가 작으면**: 종이 넓고 평평 → 부드러운 경계 → **underfitting 위험**.

---

## 9. 다중 클래스 SVM

> 강의 슬라이드 p31~p33

SVM은 본질적으로 **이진 분류**. K개 클래스는 확장이 필요.

### One-vs-One (OvO)

> 강의 슬라이드 p31

- 모든 **클래스 쌍**에 대해 이진 분류기 학습.
- K개 클래스 → $\binom{K}{2}$개 모델.
- 예측 시: 모든 모델에 입력 넣고 **다수결**.

### One-vs-Rest (OvR)

> 강의 슬라이드 p32

- 각 클래스마다 **"이 클래스 vs 나머지"** 이진 분류기 학습.
- K개 모델.
- 예측 시: **가장 높은 점수**를 가진 모델의 클래스.

### 계층적 접근

> 강의 슬라이드 p33

- 클래스를 **트리 형태로 그룹화** → 단계별로 분류.
- 예: 8 클래스를 2 그룹씩 묶어 트리 구성.

### 비교

| 측면 | OvO | OvR | 계층적 |
| --- | --- | --- | --- |
| 모델 수 | $\binom{K}{2}$ | $K$ | $\log K$ 수준 |
| 학습 시간 | 길지만 각 모델 작음 | 짧음 | 짧음 |
| 클래스 불균형 | 적음 | **큼** | 그룹화에 따라 |

> sklearn `SVC`는 기본적으로 **OvO** 사용.

---

## 10. sklearn — `SVC`

> 강의 슬라이드 p34~p36

```python
from sklearn.svm import SVC

model = SVC(
    kernel='rbf',     # 'linear', 'poly', 'rbf', 'sigmoid'
    C=1.0,            # 페널티 파라미터 (작을수록 마진 ↑)
    gamma='scale',    # RBF의 γ ('scale', 'auto', 또는 float)
    degree=3,         # poly 커널의 차수
    coef0=0.0         # poly/sigmoid 커널의 상수항
)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)
```

### 주요 파라미터

| 파라미터 | 의미 | 기본값 |
| --- | --- | --- |
| **`kernel`** | 커널 종류 | `'rbf'` |
| **`C`** | 페널티 (오차 가중치) | 1.0 |
| **`gamma`** | RBF/Poly의 $\gamma$ | `'scale'` |
| `degree` | Poly 차수 | 3 |
| `coef0` | Poly/Sigmoid 상수항 | 0.0 |

> 💡 회귀에는 `SVR` (Support Vector Regressor).

---

## 11. GridSearchCV — 하이퍼파라미터 자동 탐색

> 강의 슬라이드 p37~p38

> **모든 후보 조합을 시도해서 최적 조합 자동 선택**.

```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    'C': [0.1, 1, 10],
    'kernel': ['rbf', 'linear'],
    'gamma': ['scale', 'auto', 0.1, 1]
}

grid = GridSearchCV(
    estimator=SVC(),
    param_grid=param_grid,
    cv=5,                # k-fold CV
    scoring='accuracy'   # 'accuracy', 'f1', 'neg_mean_squared_error' 등
)

grid.fit(X_train, y_train)
print(grid.best_params_)
print(grid.best_score_)
```

### 주요 파라미터

| 파라미터 | 의미 |
| --- | --- |
| `estimator` | 학습할 모델 |
| `param_grid` | 후보 하이퍼파라미터 dict |
| `cv` | k-fold 수 |
| `scoring` | 평가 지표 |

> ⚠️ 후보가 많으면 **시간 폭증** ($n_1 \times n_2 \times \dots \times k$). RandomizedSearchCV가 대안.

---

## 12. 다음 챕터로 가기 전에 정리

이 챕터의 핵심을 한 줄씩 다시 짚는다.

- **SVM** = (n-1)차원 초평면으로 데이터 분류. 마진 최대화.
- **서포트 벡터**: 결정 경계에 가장 가까운 데이터.
- **마진**: 서포트 벡터 사이 거리 = $2/\|w\|$.
- 목적: $\min \frac{1}{2}\|w\|^2$ (마진 최대화의 등가 형태).
- **Hard Margin**: 이상치 허용 X, 노이즈 데이터에 약함.
- **Soft Margin**: 슬랙 변수 $\xi$ + 페널티 $C$로 이상치 일부 허용.
- **$C$ 의미**: 크면 Hard에 가까움, 작으면 마진 넓어짐.
- **Feature Scaling 필수** — 거리 기반 모델.
- **라그랑주 승수법**으로 Primal → Dual 변환.
- **비선형**: 다항식 특성 추가 → 차원 ↑ → 선형 분리 가능.
- **커널 트릭**: 매핑 없이 고차원 내적 직접 계산.
- 대표 커널: **Linear / Polynomial / RBF / Sigmoid**.
- **RBF가 기본값**. $\gamma$가 클수록 결정 경계 복잡 (과적합 위험).
- 다중 클래스: **OvO** (모델 많음), **OvR** (불균형 큼), **계층적**.
- 하이퍼파라미터 자동 탐색: **GridSearchCV**.

다음 챕터는 비지도학습 — **군집(Clustering)**.

→ [[../12_clustering/detailed|Ch12. Clustering]]
