---
chapter: 08
title: 회귀-3 (로지스틱 회귀, 소프트맥스)
tags:
  - 기말대비
  - 회귀
  - 분류
  - 로지스틱회귀
  - 소프트맥스
summary: "[[summary]]"
up: "[[../_MOC|ML 기말 MOC]]"
prev: "[[../07_회귀-2/detailed|07. 회귀-2]]"
next: "[[../09_의사결정트리/detailed|09. 의사결정트리]]"
---

# Ch08. 회귀-3 (로지스틱 회귀, 소프트맥스) — 자세히 보기

## 0. 이 챕터에서 배울 것

이름은 "회귀"이지만 **분류** 모델을 다루는 챕터다. "회귀의 아이디어를 어떻게 분류로 변형하는가"를 따라가면 자연스럽게 손에 잡힌다.

- 왜 선형 회귀를 그대로 분류에 못 쓰는가
- **로지스틱 회귀**의 4단계 핵심 아이디어
- **시그모이드 함수** — 0~1 사이로 압축하는 S자 곡선
- **로그 손실 함수(Binary Cross Entropy)** 와 왜 MSE 대신 쓰는가
- 로지스틱 회귀에도 적용되는 **L1/L2 규제**
- 다중 클래스로의 확장 — **소프트맥스 회귀**
- **Binary vs Multi-class vs Multi-label** 분류의 차이
- 크로스 엔트로피 손실
- sklearn `LogisticRegression` 사용법

---

## 1. 분류에 회귀를 쓴다고?

> 강의 슬라이드 p2~p5

### 로지스틱 회귀의 정체

> 이름은 **회귀**지만 실제로는 **분류 모델**. 특히 **이진 분류**에 자주 쓰임.

예시:
- 공부 시간 → 합격(1) / 불합격(0)
- 메일 내용 → 스팸(1) / 정상(0)
- 환자 특성 → 양성(1) / 음성(0)

### 왜 선형 회귀를 그대로 쓰면 안 되나

> 강의 슬라이드 p4~p5

선형 회귀로 합격(1) / 불합격(0)을 예측해보면:
- 출력 범위가 **제한 없음** — 음수도, 1보다 큰 값도 나옴.
- 분류 정답은 **0 또는 1만** 존재 — 범위 불일치.
- 새 데이터 한 점에 따라 직선이 크게 흔들림.

→ **출력을 0~1 사이로 제한할 변환**이 필요.

---

## 2. 로지스틱 회귀의 핵심 아이디어 (4단계)

> 강의 슬라이드 p6

```mermaid
flowchart LR
  X([입력 x]):::ai ==> S1["선형식<br/>z = w·x + b"]:::ml
  S1 ==> S2["시그모이드<br/>σ(z)"]:::ml
  S2 ==> S3["확률<br/>P(y=1 | x)"]:::dl
  S3 ==> S4["임계값과 비교<br/>0.5 이상? → 1"]:::dl

  classDef ai fill:#EFF6FF,stroke:#2563EB,color:#172554,stroke-width:2px;
  classDef ml fill:#FEF3C7,stroke:#D97706,color:#422006,stroke-width:2px;
  classDef dl fill:#FEE2E2,stroke:#DC2626,color:#450A0A,stroke-width:2px;
```

### 단계별

1. **선형식 계산**: $z = w_1 x_1 + w_2 x_2 + \dots + b$
2. **시그모이드에 통과**: $\hat{y} = \sigma(z)$ — 0~1 사이로 변환
3. **확률로 해석**: $\hat{y} = P(y = 1 \mid x)$
4. **임계값(threshold) 적용**: $\hat{y} \geq 0.5$ 이면 1, 아니면 0

> 💡 핵심: **선형 회귀의 출력에 시그모이드를 씌워 확률로 만든다**. 학습은 여전히 선형식의 $w, b$를 조정.

---

## 3. 시그모이드 함수 (Sigmoid)

> 강의 슬라이드 p7~p9

### 정의

$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

### 그래프 특징

```mermaid
flowchart LR
  N["음수 z<br/>z → -∞"]:::sub ==> R1["σ(z) → 0"]:::dl
  Z["z = 0"]:::sub ==> R2["σ(z) = 0.5"]:::ml
  P["양수 z<br/>z → +∞"]:::sub ==> R3["σ(z) → 1"]:::ai

  classDef ai fill:#EFF6FF,stroke:#2563EB,color:#172554,stroke-width:2px;
  classDef ml fill:#FEF3C7,stroke:#D97706,color:#422006,stroke-width:2px;
  classDef dl fill:#FEE2E2,stroke:#DC2626,color:#450A0A,stroke-width:2px;
  classDef sub fill:#F8FAFC,stroke:#94A3B8,color:#334155,stroke-width:1px;
```

- S자 모양 곡선.
- 입력이 어떤 실수든 출력은 **0~1**.
- $z = 0$에서 0.5.
- 부드러운 곡선이라 **미분 가능** → 경사하강법 적용 가능.

### 선형식과 결합

$$\hat{y} = \sigma(z) = \frac{1}{1 + e^{-(wx + b)}}$$

- 학습 대상은 여전히 **$w, b$**.
- 출력만 시그모이드로 0~1 확률로 변환.

---

## 4. 손실 함수 — 로그 손실 (Log Loss / Binary Cross Entropy)

> 강의 슬라이드 p10~p12

### 왜 MSE 대신 로그 손실?

> 강의 슬라이드 p10

로지스틱 회귀의 좋은 손실 함수가 되려면:

| 상황 | 좋은 손실 함수는? |
| --- | --- |
| $y=1$인데 $\hat{y}=0$ 예측 | **최대 손실** (완전 틀림) |
| $y=1$인데 $\hat{y}=1$ 예측 | 0 손실 |
| $y=0$인데 $\hat{y}=1$ 예측 | **최대 손실** |
| $y=0$인데 $\hat{y}=0$ 예측 | 0 손실 |

→ MSE는 이 비대칭성을 잘 표현 못 함. **로그 손실**이 적합.

### 로그 손실 수식

> 강의 슬라이드 p11

$$L = -[y \log \hat{y} + (1-y) \log (1 - \hat{y})]$$

| $y$ 값 | 손실 식이 어떻게 작동 |
| --- | --- |
| $y = 1$ | $L = -\log \hat{y}$ → $\hat{y}$가 1에 가까울수록 0, 0에 가까우면 $\infty$ |
| $y = 0$ | $L = -\log (1 - \hat{y})$ → $\hat{y}$가 0에 가까울수록 0, 1에 가까우면 $\infty$ |

→ **틀리면 무한대로 페널티**. 0과 1 사이 확률 출력에 딱 맞는 형태.

### 전체 데이터의 평균 손실

> 강의 슬라이드 p12

$$J(w) = -\frac{1}{n} \sum_{i=1}^{n} [y_i \log \hat{y}_i + (1-y_i) \log (1 - \hat{y}_i)]$$

- 학습 목표: $\min_w J(w)$.
- 풀이 방법: 경사하강법.

> 💡 이 식의 이름이 **Binary Cross Entropy(BCE)**. 정보이론에서 유도된 형태.

---

## 5. 로지스틱 회귀의 규제

> 강의 슬라이드 p13

Ch07에서 본 L1/L2 규제가 그대로 적용된다.

| 규제 | 손실 식 |
| --- | --- |
| **L1** | $J(w) = J_0(w) + \lambda \|w\|_1$ |
| **L2** | $J(w) = J_0(w) + \lambda \|w\|_2^2$ |

- $J_0(w)$ = 로그 손실.
- 효과:
  - **L1**: 일부 가중치 0 → 특성 선택.
  - **L2**: 모든 가중치 작게 → 안정.

> sklearn `LogisticRegression`의 기본 규제 = **L2** (`penalty='l2'`). 규제 강도는 `C` 파라미터 ($\alpha$의 **역수**).

---

## 6. 다중 분류 (Multi-class Classification)

> 강의 슬라이드 p14~p15

로지스틱 회귀는 **2개 클래스**만 다룬다. 3개 이상은?

### 세 가지 분류 패턴 (시험 단골)

| 종류 | 의미 | 예 | 출력 |
| --- | --- | --- | --- |
| **Binary classification** | 두 클래스 중 하나 | 승인 / 거부 | 하나의 확률 |
| **Multi-class classification** | K개 클래스 중 **하나** | MNIST 숫자 0~9 | K개 확률, 합 = 1 |
| **Multi-label classification** | K개 클래스 중 **N개** | 이미지에 사람/개/자동차 동시 | 각 클래스별 **독립 확률** |

> ⚠️ 시험 함정:
> - **Multi-class**: 클래스끼리 **상호 배타적**. 합 1.
> - **Multi-label**: 클래스끼리 **독립**. 합 1 아님.

---

## 7. 소프트맥스 회귀 (Softmax Regression)

> 강의 슬라이드 p16~p17

> 로지스틱 회귀를 **K개 클래스**로 확장한 모델 = **소프트맥스 회귀(Multinomial Logistic Regression)**.

### 소프트맥스 함수

$$\hat{y}_k = P(y = k \mid x) = \frac{e^{z_k}}{\sum_{i=1}^{K} e^{z_i}}$$

- 입력: K개 클래스별 점수 $z_k$.
- 출력: K개 클래스별 확률.
- **모든 확률의 합 = 1** (보장).

### 직관

- 각 점수를 **지수**($e^z$)에 통과 → 차이가 더 도드라짐.
- 그 합으로 나눠 정규화 → 합 1.

#### 예시

점수 (2.0, 1.0, 0.1)이 들어오면:
- $e^{2.0}, e^{1.0}, e^{0.1}$로 변환.
- 합으로 나누면 (0.7, 0.2, 0.1) 같이 합 1인 확률이 나옴.

→ 가장 큰 확률을 가진 클래스 = 예측.

---

## 8. 크로스 엔트로피 손실 (Cross Entropy Loss)

> 강의 슬라이드 p18

소프트맥스 회귀의 손실 함수.

$$J(\theta) = -\frac{1}{m} \sum_{i=1}^{m} \sum_{k=1}^{K} y_k^{(i)} \log \hat{y}_k^{(i)}$$

- 이진 분류의 로그 손실의 **K개 클래스 일반화**.
- 실제 정답 클래스의 예측 확률을 **최대화**하는 방향.

### Binary Cross Entropy vs Categorical Cross Entropy

| 종류 | 적용 | 손실 함수 |
| --- | --- | --- |
| Binary | 이진 분류 | $-[y\log \hat{y} + (1-y)\log(1-\hat{y})]$ |
| Categorical | 다중 분류 (one-hot) | $-\sum_k y_k \log \hat{y}_k$ |

---

## 9. sklearn — `LogisticRegression`

> 강의 슬라이드 p19

```python
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(
    penalty='l2',     # 규제 종류: 'l1', 'l2', 'elasticnet', None
    C=1.0,            # 규제 강도의 역수. 작을수록 규제 ↑
    max_iter=1000,    # 최대 학습 반복 수
    multi_class='auto'  # 'ovr'(One-vs-Rest), 'multinomial'(소프트맥스)
)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)         # 클래스 예측
y_prob = model.predict_proba(X_test)   # 확률 예측
```

### 주요 파라미터

| 파라미터 | 의미 |
| --- | --- |
| `penalty` | 규제 종류 |
| **`C`** | **규제 강도의 역수** — 작을수록 규제 강함, 클수록 약함 (보통 `0.01`~`100` 범위) |
| `max_iter` | 학습 반복 횟수 |
| `multi_class` | 다중 분류 처리 방식 |

> ⚠️ 헷갈리기 쉬운 점: Ridge/Lasso의 `alpha`는 **규제 강도 자체**, LogisticRegression의 `C`는 **역수**. 방향이 반대!

### Multi-class 처리 방식 (`multi_class`)

| 값 | 의미 |
| --- | --- |
| `ovr` (One-vs-Rest) | K개 이진 분류기를 학습 → 각각 "이 클래스 vs 나머지" |
| `multinomial` | **소프트맥스 회귀** 직접 사용 |
| `auto` | 데이터 보고 자동 선택 |

---

## 10. 실습 연결 — Titanic 생존 예측

> 강의 보조 자료: `8_회귀3_LogisticRegression_titanic.ipynb`

타이타닉 데이터로 로지스틱 회귀를 적용한 실습 노트북. 이 챕터의 대표적인 케이스 스터디.

핵심 흐름:
1. 데이터 로드 + 전처리 (결측치, 범주형 인코딩)
2. 파생 특성 (FamilySize, IsAlone)
3. Train/Test 분할 + Stratified
4. `Pipeline(StandardScaler, LogisticRegression)` 학습
5. 평가 (Accuracy, Confusion Matrix, Classification Report)
6. PolynomialFeatures + L1/L2 규제 비교
7. 검증 곡선으로 `C` 튜닝

→ Ch07의 규제 + Ch08의 로지스틱 + Ch05의 프로젝트 사이클이 한 데 모이는 챕터.

---

## 11. 다음 챕터로 가기 전에 정리

이 챕터의 핵심을 한 줄씩 다시 짚는다.

- **로지스틱 회귀** = 이름은 회귀, 실제는 **이진 분류** 모델.
- 핵심 4단계: **선형식 → 시그모이드 → 확률 → 임계값**.
- **시그모이드**: $\sigma(z) = 1/(1+e^{-z})$. 0~1 사이 S자 곡선.
- 손실 함수 = **로그 손실(Binary Cross Entropy)**. MSE 대신 쓰는 이유 = 0/1 분류의 비대칭성을 잘 표현.
- L1/L2 규제 그대로 적용 (`C`가 강도의 역수임에 주의).
- **Multi-class**: K개 중 하나, 합 1. **Multi-label**: K개 중 N개, 독립.
- **소프트맥스 회귀**: 로지스틱 회귀의 K-클래스 확장.
- 소프트맥스 손실 = **크로스 엔트로피**.

다음 챕터는 다른 형태의 분류기 — **의사결정 트리**.

→ [[../09_의사결정트리/detailed|Ch09. 의사결정 트리]]
