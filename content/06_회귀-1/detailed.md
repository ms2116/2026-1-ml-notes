---
chapter: 06
title: 회귀-1 (선형회귀, 정규방정식, 다항회귀)
tags:
  - 기말대비
  - 회귀
  - 선형회귀
  - 다항회귀
summary: "[[summary]]"
up: "[[../_MOC|ML 기말 MOC]]"
prev: "[[../05_기계학습_프로젝트/detailed|05. 기계학습 프로젝트]]"
next: "[[../07_회귀-2/detailed|07. 회귀-2]]"
---

# Ch06. 회귀-1 — 자세히 보기

## 0. 이 챕터에서 배울 것

본격적인 첫 ML 모델 — **회귀 분석**. 한 번 쭉 읽으면 손에 잡힌다.

- 회귀 분석의 정의와 분류 (선형/다항, 단변량/다변량, 단순/다중)
- **선형 회귀** — 가장 단순한 ML 모델
- 최적 가중치를 찾는 **최소제곱법** + **정규방정식**
- scikit-learn의 `LinearRegression` 사용법
- 직선으로 안 되는 데이터를 다루는 **다항 회귀** + `PolynomialFeatures`
- 전처리·학습·평가를 묶어주는 **Pipeline**

회귀는 ML의 출발점이라, 뒤 챕터들에서 분류·트리·SVM을 배울 때도 "회귀와 어떻게 다른가"가 자주 등장한다.

---

## 1. 회귀 분석이란?

> 강의 슬라이드 p2

> **종속 변수(y)와 독립 변수(X)의 관계성을 찾고, X로 y를 예측하는 분석.**

| 용어 | 의미 | ML 표현 |
| --- | --- | --- |
| **독립 변수 X** | 결과에 영향을 주는 요인 | 학습 데이터의 **입력** |
| **종속 변수 y** | 독립 변수에 의해 나타나는 결과 | 학습 데이터의 **정답(label/target)** |

> 💡 회귀의 출력은 **연속값**. 분류와의 결정적 차이.

---

## 2. 회귀의 분류

> 강의 슬라이드 p3~p5

회귀는 두 축으로 나뉜다.

### 2-1. 관계의 형태별 (선형 vs 다항)

| 종류 | 모델 형태 |
| --- | --- |
| **선형 회귀** | $y = w_1 x_1 + w_2 x_2 + \dots + w_n x_n + b$ |
| **다항 회귀** | $y = w_1 x_1^1 + w_2 x_2^2 + \dots + b$ (거듭제곱 항 포함) |

### 2-2. 변수 개수별 (단/다)

```mermaid
flowchart TD
  R([회귀 모델]):::ai
  R ==> Y1([종속 변수 1개<br/>단변량]):::ml
  R ==> Y2([종속 변수 2개 이상<br/>다변량]):::ml

  Y1 ==> Y1X1([독립 변수 1개<br/>단변량 단순 회귀]):::dl
  Y1 ==> Y1X2([독립 변수 2개+<br/>단변량 다중 회귀]):::dl
  Y2 ==> Y2X1([독립 변수 1개<br/>다변량 단순 회귀]):::dl
  Y2 ==> Y2X2([독립 변수 2개+<br/>다변량 다중 회귀]):::dl

  classDef ai fill:#EFF6FF,stroke:#2563EB,color:#172554,stroke-width:2px;
  classDef ml fill:#FEF3C7,stroke:#D97706,color:#422006,stroke-width:2px;
  classDef dl fill:#FEE2E2,stroke:#DC2626,color:#450A0A,stroke-width:2px;
```

| 종속 변수 | 독립 변수 | 이름 | 캘리포니아 케이스 예 |
| --- | --- | --- | --- |
| 1개 | 1개 | 단변량 단순 회귀 | 학습 시간 → 성적 |
| 1개 | 2개+ | **단변량 다중 회귀** | 9개 특성 → 주택가격 (Ch05) |
| 2개+ | 1개 | 다변량 단순 회귀 | 한 입력 → 여러 출력 동시 |
| 2개+ | 2개+ | 다변량 다중 회귀 | 여러 입력 → 여러 출력 동시 |

> 시험 함정: "단순 회귀가 독립 변수 1개, 다중 회귀가 종속 변수 2개 이상이다?" → ❌. **단순/다중은 독립 변수 개수**, **단변량/다변량은 종속 변수 개수**.

---

## 3. 선형 회귀 — 가장 단순한 모델

> 강의 슬라이드 p6~p7

> **입력과 출력 사이를 직선(또는 평면, 초평면) 형태로 설명.**

### 직관

성적에 영향을 주는 요인을 $X$, 그 결과인 성적을 $y$라 하자.
- $X$가 1단위 증가하면 $y$가 얼마나 변할까? → **기울기 $w$**.
- $X = 0$일 때 $y$의 기본값은? → **편향 $b$**.

→ $y = wX + b$ 한 줄로 모델이 완성된다.

### 기호 정리

> 강의 슬라이드 p10

| 기호 | 의미 |
| --- | --- |
| $x$ | 입력 한 개 (샘플 하나) |
| $X$ | 전체 입력 데이터 |
| $y$ | 정답 (target) |
| $\hat{y}$ | 모델 예측값 |
| $w$ | 가중치 (weight) |
| $b$ | 편향 (bias) |
| $\theta$ | $w$와 $b$를 묶은 전체 학습 파라미터 |

---

## 4. 단변량 단순 선형 회귀 — 예제로 보기

> 강의 슬라이드 p8~p14

학습 시간(X) → 성적(y) 데이터:

| X (시간) | 2 | 4 | 6 | 8 |
| --- | --- | --- | --- | --- |
| y (성적) | 81 | 93 | 91 | 97 |

### 모델

$$y = ax + b$$

- 목표: 데이터를 가장 잘 대표하는 **최적의 $a, b$** 찾기.

### 좋은 직선의 기준 — 오차가 작은 직선

> 강의 슬라이드 p12

각 데이터 점 $(x_i, y_i)$와 직선 위의 예측값 $\hat{y}_i = ax_i + b$ 사이의 차이가 **오차**.

$$\text{오차 합} = \sum_i (y_i - \hat{y}_i)$$

이 오차를 **제곱**해서 합한 값(오차제곱합 SSE) 또는 평균낸 값(평균제곱오차 MSE)을 최소화하면 → 최적의 $a, b$. (1/m로 평균을 내도 최솟값 위치는 같으므로 SSE/MSE 둘 다 결과 동일.)

### 최소제곱법 (Least Squares)

> 강의 슬라이드 p13~p14

오차 제곱합 $J(a, b) = \sum_i (y_i - (ax_i + b))^2$ 을 미분해서 0이 되는 점을 찾으면 **닫힌 식**으로 답이 나온다.

$$a = \frac{\sum_i (\bar{x} - x_i)(\bar{y} - y_i)}{\sum_i (\bar{x} - x_i)^2}, \quad b = \bar{y} - a\bar{x}$$

여기서 $\bar{x}, \bar{y}$는 각 변수의 평균.

### 위 데이터에 적용

- $\bar{x} = 5$, $\bar{y} = 90.5$
- $a = \frac{(5-2)(90.5-81) + (5-4)(90.5-93) + (5-6)(90.5-91) + (5-8)(90.5-97)}{(5-2)^2 + (5-4)^2 + (5-6)^2 + (5-8)^2} = \frac{46}{20} = 2.3$
- $b = 90.5 - 5 \cdot 2.3 = 79$

→ **회귀 직선: $y = 2.3x + 79$**

---

## 5. 단변량 다중 선형 회귀

> 강의 슬라이드 p15~p16

독립 변수가 2개 이상이면:

$$y = w_1 x_1 + w_2 x_2 + \dots + w_n x_n + b$$

예: 학습 시간($x_1$) + 과외 횟수($x_2$) → 성적($y$).

이 경우 **각 $x_i$의 기울기 $w_i$**와 $b$를 모두 찾아야 한다.

수동 계산은 복잡 → **정규방정식**으로 해결.

---

## 6. 정규방정식 (Normal Equation)

> 강의 슬라이드 p17~p20

선형 회귀의 해를 **수치적 반복 없이 한 번에** 구하는 닫힌 식.

### 출발점 — 목적 함수 (MSE)

$$J(\theta) = \text{MSE}(\mathbf{y}, \hat{\mathbf{y}}) = \frac{1}{m} \sum_{i=1}^{m} (y_i - \mathbf{x}_i \theta)^2$$

행렬로 정리 ($X$는 설계행렬, $\theta$는 편향 포함 가중치 벡터):
$$J(\theta) = (\mathbf{Y} - \mathbf{X}\theta)^T (\mathbf{Y} - \mathbf{X}\theta)$$

> 💡 편향 $b$도 같이 학습하려면 $X$의 첫 열에 1을 추가해 $\theta = (b, w_1, ..., w_n)$ 로 묶어 표기.

### 미분 = 0

> $f(x) = x^2$의 최솟값은 미분이 0일 때 → 동일 원리.

$$\frac{\partial J}{\partial \theta} = -2 \mathbf{X}^T \mathbf{Y} + 2 \mathbf{X}^T \mathbf{X} \theta = 0$$

정리하면:

$$\boxed{\theta = (\mathbf{X}^T \mathbf{X})^{-1} \mathbf{X}^T \mathbf{Y}}$$

이게 **정규방정식**. 한 번의 행렬 연산으로 최적 $\mathbf{w}$ 끝.

### 정규방정식의 의미

```mermaid
flowchart TD
  S([데이터 X, Y]):::ai
  S ==> M[목적함수 J = MSE]:::ml
  M ==> D[미분 J/dw = 0]:::ml
  D ==> N[정규방정식<br/>w = X^T·X 역행렬 · X^T·Y]:::dl

  classDef ai fill:#EFF6FF,stroke:#2563EB,color:#172554,stroke-width:2px;
  classDef ml fill:#FEF3C7,stroke:#D97706,color:#422006,stroke-width:2px;
  classDef dl fill:#FEE2E2,stroke:#DC2626,color:#450A0A,stroke-width:2px;
```

### 정규방정식 vs 경사하강법

| 측면 | 정규방정식 | 경사하강법 |
| --- | --- | --- |
| 방식 | 닫힌 식 한 번 | 반복적 업데이트 |
| 학습률 | 없음 | 있음 |
| 특성 수가 많을 때 | $(X^T X)^{-1}$ 계산이 매우 비쌈 | 잘 작동 |
| 특성 수 적을 때 | 깔끔 | 굳이 필요 X |
| 데이터 양 | 메모리에 맞아야 함 | 미니배치/스트리밍 가능 |

> 💡 일반적으로 **수십~수백 개 특성**까지는 정규방정식, **그 이상**은 경사하강법(또는 SGD).

---

## 7. scikit-learn — `LinearRegression`

> 강의 슬라이드 p21

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)        # 학습 (정규방정식 내부 사용)
y_pred = model.predict(X_test)     # 추론

print(model.coef_)        # 가중치 w (각 특성별)
print(model.intercept_)   # 편향 b
```

- 단변량/다중 모두 동일 인터페이스.
- 내부적으로는 **최소제곱 해를 구하는 선형대수 solver** (예: `lstsq`)를 사용. 정규방정식은 같은 닫힌 해를 설명하는 개념적 도구.

---

## 8. 다항 회귀 (Polynomial Regression)

> 강의 슬라이드 p22~p26

### 왜 필요한가

> 직선으로 설명되지 않는 데이터는 곡선이 더 적합.

예: 면적이 작을 땐 가격이 천천히 오르다, 면적이 커지면 가격이 가파르게 오르는 데이터.

### 다항 회귀의 정의

> 거듭제곱 항이 포함된 비선형 함수.

$$y = a_1 x^2 + a_2 x + b \quad \text{(2차 다항 회귀)}$$

> **핵심 트릭**: 다항 회귀를 **선형 회귀로 풀 수 있다.**

### 어떻게? — 입력 변환

> 강의 슬라이드 p25

원본 입력 $X$를 **거듭제곱 항 + 상호작용 항을 추가한 새 입력**으로 변환:

$$X = (x_1, x_2, \dots) \to X' = (x_1, x_2, x_1^2, x_1 x_2, x_2^2, \dots)$$

> 💡 sklearn `PolynomialFeatures(degree=2)`는 기본적으로 **제곱항 ($x_i^2$)과 상호작용항 ($x_i x_j$)** 을 함께 생성. 상호작용항은 변수 간 교호효과를 잡아주는 효과가 있음.

이러면 $y = a_1 x^2 + a_2 x + b$가 **$x^2$와 $x$ 두 특성에 대한 선형 회귀**가 된다.

→ **선형 회귀의 도구를 그대로 쓰면서** 비선형 관계를 표현.

### sklearn의 `PolynomialFeatures`

> 강의 슬라이드 p26

```python
from sklearn.preprocessing import PolynomialFeatures

poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly.fit_transform(X)
# 이제 X_poly로 LinearRegression 학습
```

주요 파라미터:
- `degree`: 최대 차수 (2, 3, ...)
- `include_bias`: True면 0차항(상수 1) 추가

```mermaid
flowchart LR
  X([원본 X]):::ai ==> P([PolynomialFeatures<br/>거듭제곱 항 생성]):::ml
  P ==> XP([변환된 X']):::ml
  XP ==> LR([LinearRegression]):::dl

  classDef ai fill:#EFF6FF,stroke:#2563EB,color:#172554,stroke-width:2px;
  classDef ml fill:#FEF3C7,stroke:#D97706,color:#422006,stroke-width:2px;
  classDef dl fill:#FEE2E2,stroke:#DC2626,color:#450A0A,stroke-width:2px;
```

### 차수가 커지면 일어나는 일

- degree가 클수록 더 복잡한 곡선을 표현 가능.
- **너무 크면 overfitting** (Ch04에서 배운 그 함정).
- → 적당한 degree 선택이 중요. 보통 2~3차로 시작.

---

## 9. Pipeline / make_pipeline

> 강의 슬라이드 p27

> 전처리 + 학습을 **하나의 흐름**으로 묶어주는 도구.

### 왜 필요한가

회귀 학습은 보통 여러 단계:
1. 다항 특성 생성 (`PolynomialFeatures`)
2. 스케일링 (`StandardScaler`)
3. 학습 (`LinearRegression`)

매번 따로 호출하면 코드가 복잡하고, **Data Leakage** 실수 위험.

### Pipeline 사용

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression

pipe = make_pipeline(
    PolynomialFeatures(degree=2, include_bias=False),
    StandardScaler(),
    LinearRegression()
)

pipe.fit(X_train, y_train)    # 모든 단계가 train에 fit
pred = pipe.predict(X_test)   # 모든 단계가 test에 transform만
```

### Pipeline의 핵심 이점

- 단계별 코드가 한 줄에 압축.
- **Data Leakage 방지하기 쉬움** — train에만 `fit`, test에는 `transform`/`predict`만 적용하도록 자연스럽게 강제. (Pipeline 자체가 모든 누수를 막는 건 아니므로 split 전에 전체 데이터에 fit하는 식의 실수는 여전히 주의)
- 교차검증/그리드서치 같은 후속 도구에 그대로 들어감.

---

## 10. 다음 챕터로 가기 전에 정리

이 챕터의 핵심을 한 줄씩 다시 짚는다.

- **회귀** = 연속값 예측. 분류와의 결정적 차이.
- 회귀 분류: **선형/다항** × **단순/다중** × **단변량/다변량**.
- **선형 회귀** = 입력의 가중합으로 출력을 예측. $y = w^T x + b$.
- 최적 가중치 = **오차 제곱합(MSE)을 최소화**하는 $w$.
- **정규방정식**: $\mathbf{w} = (\mathbf{X}^T \mathbf{X})^{-1} \mathbf{X}^T \mathbf{Y}$ — 한 번에 답.
- **다항 회귀**: 거듭제곱 항을 새 특성으로 추가 → **선형 회귀로 해결 가능**.
- `PolynomialFeatures` → `StandardScaler` → `LinearRegression`을 **Pipeline**으로 묶기.
- degree가 클수록 곡선이 복잡해지지만 **overfitting 위험**도 같이 증가.

다음 챕터에서는 **경사하강법으로 회귀 학습**, **규제(Ridge/Lasso)** 등 회귀의 본격적인 활용을 다룬다.

→ [[../07_회귀-2/detailed|Ch07. 회귀-2]]
