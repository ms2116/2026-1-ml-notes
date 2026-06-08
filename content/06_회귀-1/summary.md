---
chapter: 06
title: 회귀-1 — 요약
tags:
  - 기말대비
  - 요약
detailed: "[[detailed]]"
up: "[[../_MOC|ML 기말 MOC]]"
---

# Ch06. 회귀-1 — 요약

> 자세한 흐름은 [[detailed]]. 여기는 시험 직전 빠르게 훑는 용도.

---

## 30초 요약

- **회귀** = 연속값 예측. 분류와의 결정적 차이.
- 분류: **선형/다항** × **단순/다중** × **단변량/다변량**.
- **선형 회귀**: $y = w^T x + b$. MSE 최소화.
- **정규방정식**: $\theta = (X^T X)^{-1} X^T Y$ — 닫힌 식 한 번에 답.
- **다항 회귀**: $x \to (x, x^2, x^3, ...)$로 변환 후 **선형 회귀로 해결**.
- **Pipeline**: 전처리 + 학습을 묶어 Data Leakage 방지.

---

## 한 장 정리

```mermaid
mindmap
  root((Ch06 회귀-1))
    회귀 정의
      독립 변수 X
      종속 변수 y
      연속값 예측
    분류 축
      선형 vs 다항
      단순 vs 다중
      단변량 vs 다변량
    선형 회귀
      y = w x + b
      MSE 최소화
      최소제곱법
    정규방정식
      닫힌 식
      X^T X 역행렬
      한 번에 해
    다항 회귀
      PolynomialFeatures
      degree
      비선형 표현
    Pipeline
      make_pipeline
      Leakage 방지
```

---

## 핵심 표 1 — 회귀 분류 (시험 단골)

| 종속 변수 | 독립 변수 | 이름 |
| --- | --- | --- |
| 1개 | 1개 | 단변량 단순 회귀 |
| 1개 | 2개+ | **단변량 다중 회귀** |
| 2개+ | 1개 | 다변량 단순 회귀 |
| 2개+ | 2개+ | 다변량 다중 회귀 |

> 핵심: **단순/다중 = 독립변수 개수**, **단/다변량 = 종속변수 개수**. 헷갈리지 말 것.

---

## 핵심 표 2 — 선형 vs 다항 회귀

| 측면 | 선형 회귀 | 다항 회귀 |
| --- | --- | --- |
| 모델 | $y = w^T x + b$ | $y = w_1 x + w_2 x^2 + \dots + b$ |
| 관계 | 선형 | 비선형 (곡선) |
| 해결 방법 | 정규방정식 / GD | $x \to (x, x^2, \dots)$ 변환 후 선형 회귀 |
| sklearn | `LinearRegression` | `PolynomialFeatures` + `LinearRegression` |

> 💡 다항 회귀도 **결국 선형 회귀로 푼다** — 입력만 변환할 뿐.

---

## 핵심 표 3 — 정규방정식

$$\boxed{\mathbf{w} = (\mathbf{X}^T \mathbf{X})^{-1} \mathbf{X}^T \mathbf{Y}}$$

| 측면 | 정규방정식 | 경사하강법 |
| --- | --- | --- |
| 방식 | 닫힌 식 1회 | 반복 업데이트 |
| 학습률 | 없음 | 있음 |
| 특성 많을 때 | $(X^T X)^{-1}$ 비쌈 | 잘 작동 |
| 데이터 큰 경우 | 메모리 부담 | 미니배치 가능 |

> 활용 기준: **특성 수십~수백 개**까지 정규방정식, 그 이상은 GD.

---

## 핵심 표 4 — 기호 정리

| 기호 | 의미 |
| --- | --- |
| $x$ | 입력 한 개 |
| $X$ | 전체 입력 |
| $y$ | 정답 |
| $\hat{y}$ | 예측값 |
| $w$ | 가중치 |
| $b$ | 편향 |
| $\theta$ | $w$ + $b$ 통칭 |

---

## 핵심 개념 Q&A

> 시험 중요도 높은 순.

**Q. 선형 회귀의 식과 학습 목적?**
A. $y = w^T x + b$. **MSE(평균제곱오차)를 최소화**하는 $w, b$를 찾는 것.

**Q. 정규방정식이란?**
A. **선형 회귀의 닫힌 해**. $w = (X^T X)^{-1} X^T Y$. 미분 = 0을 풀어 얻음.

**Q. 정규방정식과 경사하강법의 차이?**
A. 정규방정식 = **한 번에 해**, 학습률 없음, 특성 많으면 역행렬 비쌈. 경사하강법 = **반복 업데이트**, 학습률 필요, 특성 많아도 OK.

**Q. 단순 회귀와 다중 회귀의 차이?**
A. **독립 변수 개수**. 1개면 단순, 2개+이면 다중.

**Q. 단변량 회귀와 다변량 회귀의 차이?**
A. **종속 변수 개수**. 1개면 단변량, 2개+이면 다변량.

**Q. 다항 회귀를 어떻게 선형 회귀로 푸는가?**
A. 입력을 거듭제곱 항으로 변환: $X = (x_1, x_2, \dots) \to X' = (x_1, x_1^2, x_2, x_2^2, \dots)$. 그러면 **새 특성에 대한 선형 회귀** 문제가 됨.

**Q. `PolynomialFeatures`의 `degree`가 너무 크면?**
A. 모델이 너무 복잡해져 **overfitting** 위험.

**Q. Pipeline의 핵심 이점?**
A. 전처리·학습을 한 단위로 묶어 코드 간결 + **Data Leakage 자동 방지** (fit은 train에만, transform은 둘 다).

**Q. 좋은 회귀 직선의 기준?**
A. **데이터와 직선 사이의 오차(제곱합)이 최소**인 직선.

**Q. sklearn `LinearRegression`의 주요 속성?**
A. `.coef_` (가중치 w), `.intercept_` (편향 b), `.fit()` (학습), `.predict()` (추론).

**Q. 최소제곱법이 뭔가?**
A. **오차 제곱합을 최소화**하는 방법. 미분으로 닫힌 해(정규방정식)를 얻을 수 있음.

---

## 흔한 함정

| 함정 | 정답 |
| --- | --- |
| "단순 회귀 = 종속 변수 1개" | ❌ 단순/다중은 **독립** 변수 개수 |
| "다항 회귀는 선형 회귀와 무관" | ❌ 입력만 변환하면 선형 회귀로 해결 |
| "정규방정식은 모든 데이터에 좋음" | ❌ 특성 수가 매우 많으면 역행렬 계산이 비쌈 |
| "PolynomialFeatures의 degree를 키울수록 좋음" | ❌ Overfitting 위험 |
| "Pipeline 없이 따로 fit/transform 해도 동일" | △ 결과는 같을 수 있지만 **Data Leakage 실수 위험** |
| "회귀의 출력은 카테고리" | ❌ 회귀는 **연속값**. 카테고리는 분류 |
| "LinearRegression은 SGD를 사용" | ❌ 내부적으로 정규방정식(또는 그 변형) 사용 |
| "PolynomialFeatures는 스케일링도 같이 해줌" | ❌ 별도. StandardScaler 따로 적용 |

---

## 핵심 코드 패턴

### 베이스라인 선형 회귀

```python
from sklearn.linear_model import LinearRegression
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
```

### 다항 회귀 (Pipeline)

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression

pipe = make_pipeline(
    PolynomialFeatures(degree=2, include_bias=False),
    StandardScaler(),
    LinearRegression()
)
pipe.fit(X_train, y_train)
pred = pipe.predict(X_test)
```

> 순서 주의: **다항 특성 생성 → 스케일링 → 학습** (스케일링이 먼저면 다항 특성이 스케일링 후에 만들어져 비효율).

---

## 자세히 보기

- [[detailed#1. 회귀 분석이란?|회귀 정의]]
- [[detailed#2. 회귀의 분류|분류 축]]
- [[detailed#3. 선형 회귀 — 가장 단순한 모델|선형 회귀]]
- [[detailed#4. 단변량 단순 선형 회귀 — 예제로 보기|최소제곱법 예제]]
- [[detailed#6. 정규방정식 (Normal Equation)|정규방정식]]
- [[detailed#7. scikit-learn — `LinearRegression`|LinearRegression]]
- [[detailed#8. 다항 회귀 (Polynomial Regression)|다항 회귀]]
- [[detailed#9. Pipeline / make_pipeline|Pipeline]]

→ 다음 챕터: [[../07_회귀-2/summary|Ch07. 회귀-2]]
