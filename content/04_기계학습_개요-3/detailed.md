---
chapter: 04
title: 기계학습 개요-3 (일반화, 과적합, Bias-Variance)
tags:
  - 기말대비
  - ML-개론
  - 과적합
  - Bias-Variance
summary: "[[summary]]"
up: "[[../_MOC|ML 기말 MOC]]"
prev: "[[../03_기계학습_개요-2/detailed|03. 기계학습 개요-2]]"
next: "[[../05_기계학습_프로젝트/detailed|05. 기계학습 프로젝트]]"
---

# Ch04. 기계학습 개요-3 — 자세히 보기

## 0. 이 챕터에서 배울 것

ML 이론의 **가장 본질적인 질문**을 다루는 챕터다. "학습 데이터에서 잘 맞는 g가 처음 보는 데이터에도 잘 맞을 거라고 어떻게 확신하지?"라는 질문.

한 번 쭉 읽으면 손에 잡힌다.

- 학습이 본질적으로 **통계적 추정**이라는 관점 (구슬 통 비유, Hoeffding)
- 데이터가 **i.i.d.** 여야 학습이 통하는 이유
- **In-sample error** vs **Out-of-sample error**의 결정적 차이
- 데이터에 노이즈가 있을 때의 **Target Distribution** 개념
- **과적합(Overfitting)** 이 왜 일어나는가
- **Bias-Variance Trade-off** — ML에서 가장 중요한 개념 중 하나

뒤 챕터(회귀, 트리, SVM 등) 어디서든 "왜 규제를 쓰는가", "왜 교차검증을 쓰는가" 같은 질문에 답할 때 이 챕터의 개념이 등장한다.

---

## 1. 학습은 통계적 추정이다 — 구슬 통 비유

> 강의 슬라이드 p3~p10

### 왜 학습이 통계인가?

데이터 $D$로 학습한 $g$가 진짜 $f$에 가까울지를 어떻게 알까?
**$D$가 세상을 대표하는 표본**이라면 $g \approx f$ 일 거라는 게 ML의 핵심 가정. 이걸 통계적으로 이야기해보자.

### 구슬 통 비유

> 강의 슬라이드 p5~p6

상황 설정:
- 빨간 구슬과 녹색 구슬이 섞인 통이 있다.
- **빨간 구슬의 비율 $\mu$ = 우리가 알고 싶은 진짜 값** (= target function $f$의 비유)
- 통째로 셀 수는 없음 — **모집단의 진짜 비율은 모름**
- 그래서 통에서 $N$개 표본을 꺼내본다 → 그 중 빨간 비율 = $\nu$ (= 데이터로부터 추정한 $g$의 비유)

**질문**: $\nu$로 $\mu$를 알 수 있을까?

### 동전 던지기 직관

> 강의 슬라이드 p7~p8

동전의 앞면 확률 = 0.5인 줄 안다. 하지만 실제로 던져보면:
- 2번 던졌을 때 앞면 비율: 0, 0.5, 1 모두 가능
- 10번 던졌을 때: 0.5 근처 확률이 높아짐
- 1000번 던졌을 때: 거의 확실히 0.5에 수렴

→ **표본 크기 $N$이 커질수록 $\nu$가 $\mu$에 가까워진다.** 이게 수학적으로 보장되는 게 **Hoeffding's Inequality**.

### Hoeffding's Inequality (호프딩 부등식)

> 강의 슬라이드 p9~p10

$$P[|\nu - \mu| > \epsilon] \leq 2 e^{-2 \epsilon^2 N}$$

해석:
- $\nu$와 $\mu$가 $\epsilon$ 이상 차이날 확률이 **지수적으로** 작아진다.
- $N$이 크면 → 오차 확률 ↓
- $\epsilon$이 크면(허용 오차가 크면) → 오차 확률 ↓

> ⚠️ 시험 포인트: Hoeffding의 의미는 **"N이 크면 표본 비율 $\nu$가 진짜 비율 $\mu$를 잘 추정한다"**. ML 학습이 통계적으로 성립하는 이론적 근거.

### ML로 번역하면

- $\mu$ = $E_{\text{out}}(h)$ (진짜 일반화 오차, 모름)
- $\nu$ = $E_{\text{in}}(h)$ (학습 데이터에서의 오차, 측정 가능)
- **고정된 가설 $h$에 대해서** $N$이 충분히 크면 $E_{\text{in}}(h) \approx E_{\text{out}}(h)$

> ⚠️ **중요한 caveat**: Hoeffding 자체는 **"미리 고정된 한 가설 h"** 에 대해 표본 추정이 정확하다는 보장. 학습 과정에서 **데이터를 보고 $g$를 골라내는 경우**에는, **가설 공간의 크기와 모델 복잡도**까지 같이 고려해야 한다. 이게 뒤에 나올 overfitting/bias-variance 논의의 출발점.

---

## 2. i.i.d. — 학습이 통하기 위한 조건

> 강의 슬라이드 p11~p12

Hoeffding이 성립하려면 데이터가 특정 조건을 만족해야 한다. 이게 **i.i.d. condition**.

### i.i.d.의 두 글자

| 약자 | 풀이 | 의미 |
| --- | --- | --- |
| **i** | independent (독립) | 한 표본의 결과가 다른 표본에 영향을 안 줌 |
| **i.d.** | identically distributed (동일 분포) | 모든 표본이 **같은 확률 분포**에서 나옴 |

### 주사위 예시

- **독립**: 첫 번째 던진 결과가 1이든 6이든, 두 번째 결과에 영향 X.
- **동일 분포**: 매번 던질 때마다 1~6이 모두 균등한 1/6 확률.

### i.i.d.가 깨지는 흔한 경우

| 상황 | 어디가 깨짐? |
| --- | --- |
| 시간 순 주식 데이터 (어제 가격이 오늘에 영향) | **독립 ❌** |
| 학습 데이터와 평가 데이터의 분포가 다름 (예: 다른 시즌) | **동일 분포 ❌** |
| 학습 데이터 중복이 많아 사실상 같은 표본 | **독립 ❌** |

> 💡 i.i.d.가 깨지면 학습한 모델이 새 데이터에 잘 안 맞을 가능성이 커진다. 시계열, 도메인 변화 등에 추가 기법 필요.

---

## 3. In-sample Error vs Out-of-sample Error

> 강의 슬라이드 p13~p16

ML에서 가장 핵심적으로 구분해야 하는 두 가지 오차.

### 정의

| 기호 | 이름 | 의미 |
| --- | --- | --- |
| $E_{\text{in}}(g)$ | In-sample error | **학습에 사용한 데이터**에 대한 오차 (= 학습 오차) |
| $E_{\text{out}}(g)$ | Out-of-sample error | **학습에 안 쓴 새 데이터**에 대한 오차 (= 일반화 오차) |

### 우리가 진짜 원하는 것

> **$E_{\text{out}}$을 작게 만드는 것이 ML의 진짜 목적.**

학습 데이터에서 100% 맞춰도 새 데이터에서 50% 맞추면 쓸모없다.
하지만 $E_{\text{out}}$은 **직접 측정할 수 없다** (= 진짜 새 데이터가 있어야 가능). 그래서 다음 두 단계로 접근:

1. **Validation/Test 셋**으로 $E_{\text{out}}$을 **간접 추정**.
2. **Hoeffding**이 보장하는 대로 $N$이 크면 $E_{\text{in}} \approx E_{\text{out}}$ — 그래서 $E_{\text{in}}$도 의미가 있는 것.

### 학습이 잘 됐다는 것은?

> 강의 슬라이드 p31

두 가지 조건을 **동시에** 만족해야 한다.

1. **$E_{\text{in}}(g)$ 가 충분히 작음** — 학습 데이터를 잘 맞춤 (문제의 노이즈 수준을 고려한 기준)
2. **$E_{\text{out}}(g) \approx E_{\text{in}}(g)$** — 새 데이터에도 비슷한 성능 (작은 generalization gap)

> 💡 노이즈가 있는 데이터에서는 좋은 모델도 $E_{\text{in}}$이 0에 닿지 못한다 — 노이즈를 외우면 오히려 overfitting. 그래서 "$E_{\text{in}} \approx 0$"보다 "**작은 $E_{\text{in}}$ + 작은 gap**"이 더 안전한 표현.

```mermaid
flowchart TD
  START([학습 결과 점검]):::ai
  START ==> Q1{E_in 작은가?}:::ml
  Q1 -- No --> UF([Underfitting<br/>모델이 너무 단순]):::dl
  Q1 -- Yes --> Q2{E_out ~ E_in?}:::ml
  Q2 -- No --> OF([Overfitting<br/>모델이 너무 복잡]):::dl
  Q2 -- Yes --> OK([좋은 모델]):::ai

  classDef ai fill:#EFF6FF,stroke:#2563EB,color:#172554,stroke-width:2px;
  classDef ml fill:#FEF3C7,stroke:#D97706,color:#422006,stroke-width:2px;
  classDef dl fill:#FEE2E2,stroke:#DC2626,color:#450A0A,stroke-width:2px;
```

> 시험에 자주 나옴: "학습이 잘 되었다는 것은?" → 두 조건 모두 명시할 것.

---

## 4. 오차의 비대칭성 — FP vs FN 어느 게 더 위험한가

> 강의 슬라이드 p17~p20

같은 분류 문제라도 **상황에 따라 어떤 오류가 더 치명적인지가 다르다**.

### 신용카드 승인 vs 국정원 보안 — 정반대 결정

| 상황 | False Positive (자격 없음을 있음이라 판단) | False Negative (자격 있음을 없음이라 판단) | 더 위험한 쪽 (PDF 기준) |
| --- | --- | --- | --- |
| **신용카드 승인** | 부적격자 발급 (상대적으로 비용 작음) | 정상 고객 불편 | **FN** |
| **국정원 요원 보안 인가** | **정보 유출** (심각) | 요원 불편 (사소) | **FP** |

> ⚠️ 신용카드 예시는 PDF의 가정(부적격자 발급이 회사 수익 손실 정도)을 따른 것. 실제로는 **positive class 정의**(승인을 positive로 둘지 거부를 positive로 둘지) + **기관의 비용 정책**에 따라 FP/FN의 의미와 비용이 달라진다.

→ 같은 분류 문제도 **도메인 맥락**이 우선순위를 결정.
이게 Ch03의 Precision vs Recall 트레이드오프와 직결된다 ([[../03_기계학습_개요-2/detailed#3-3. Recall (재현율, 민감도)|Recall]] / [[../03_기계학습_개요-2/detailed#3-2. Precision (정밀도)|Precision]] 우선 결정).

---

## 5. 노이즈 타겟 — Target Function에서 Target Distribution으로

> 강의 슬라이드 p21~p26

지금까지 우리는 $y = f(x)$로, **같은 입력이면 항상 같은 출력**이 나온다고 가정해왔다. 실제로는 그렇지 않다.

### 신용카드 심사관 예시

> 강의 슬라이드 p22~p23

- 심사관 A가 어제 부부싸움으로 기분이 안 좋다 → 똑같은 고객을 어제와 다르게 판단할 수 있다.
- 심사관 B, C는 A와 같은 기준이 아닐 수 있다.

→ **같은 $x$인데 $y$가 달라질 수 있다.** = **노이즈(noise)**.

### Target Function → Target Distribution

> 강의 슬라이드 p24

| 기호 | 의미 |
| --- | --- |
| $y = f(x)$ | Target function — 입력에 대해 **하나의** 정답 출력 |
| $P(y \| x)$ | Target distribution — 입력 $x$일 때 $y$가 출력될 **확률** |

목표를 함수가 아니라 분포로 일반화하면, 노이즈가 있는 현실 데이터도 다룰 수 있다.

### 데이터 생성 확률

> 강의 슬라이드 p25

학습 데이터 $(x, y)$ 한 쌍이 생성될 확률은:

$$P(x, y) = P(x) \cdot P(y | x)$$

- $P(x)$: 입력 $x$가 뽑힐 확률 (= 어떤 종류의 데이터가 자주 들어오는지)
- $P(y \mid x)$: 그 $x$에 대한 정답 분포 (= 노이즈 포함)

> 💡 ML이 진짜로 학습하는 건 "함수"가 아니라 "분포"라고 보는 게 더 정확.

---

## 6. 과적합 (Overfitting)

> 강의 슬라이드 p27~p30

ML 모델이 빠지는 가장 흔한 함정.

### 정의

> **In-sample error는 감소하는데 Out-of-sample error는 오히려 증가**하는 현상.

```mermaid
flowchart TD
  START([학습 진행]):::ai
  START ==> EI[E_in 감소]:::ml
  START ==> EO{E_out 변화는?}:::dl

  EO -- 같이 감소 --> GOOD([정상 학습]):::ai
  EO -- 오히려 증가 --> BAD([Overfitting!]):::dl

  classDef ai fill:#EFF6FF,stroke:#2563EB,color:#172554,stroke-width:2px;
  classDef ml fill:#FEF3C7,stroke:#D97706,color:#422006,stroke-width:2px;
  classDef dl fill:#FEE2E2,stroke:#DC2626,color:#450A0A,stroke-width:2px;
```

### 왜 일어나는가?

> 강의 슬라이드 p29

- 모델의 **복잡도(complexity)** 가 너무 높을 때.
- 복잡도가 높다 = **표현할 수 있는 함수의 범위가 넓다** (딥러닝에선 capacity가 크다고 표현).
- 학습 데이터를 세밀하게 외울 수 있다 → **데이터의 노이즈까지 외운다**.
- 결과: 학습 데이터엔 완벽하지만 **새 데이터엔 약함**.

### 직관적 비유

- 학생 A: 시험 범위 책 한 권을 통째로 외워서, 책에 나온 문제는 100점.
  → 하지만 응용 문제 나오면 0점.
- 학생 B: 책의 원리를 이해.
  → 시험 점수는 좀 낮을 수 있지만, 응용 문제도 풀 수 있음.

→ 학생 A = Overfitting, 학생 B = 일반화 잘 된 모델.

### Overfitting 신호

| 신호 | 의미 |
| --- | --- |
| 학습 오차가 매우 낮음 (거의 0) | 모델이 외울 정도로 fit |
| 평가 오차가 학습 오차보다 훨씬 큼 | 일반화 실패 |
| 학습이 진행될수록 평가 오차가 다시 증가 | 노이즈를 외우기 시작 |

### 해결 방향

- 모델 복잡도 ↓ (간단한 모델 사용)
- 데이터 양 ↑
- **규제(Regularization)** — 가중치 크기 제한
- **조기 종료(Early Stopping)** — 학습이 더 나빠지기 전에 멈춤
- **앙상블** — 여러 모델 평균
- **드롭아웃** (DL에서)

> Ch07에서 본격 다루는 Ridge/Lasso 같은 규제가 모두 여기서 출발.

---

## 7. Bias-Variance Trade-off — ML의 가장 본질적인 trade-off

> 강의 슬라이드 p31~p36

Out-of-sample error를 두 가지 성분으로 **분해**해서 보면, 모델 복잡도와 어떻게 연결되는지 명확해진다.

### Bias와 Variance의 정의

> 강의 슬라이드 p32

| 성분 | 풀이 | 의미 |
| --- | --- | --- |
| **Bias (편향)** | 반복 학습 시 평균 예측과 실제 값의 차이 | 모델이 진실에서 얼마나 떨어져 있는가 |
| **Variance (분산)** | 데이터 바뀔 때마다 모델 예측의 변동성 | 모델이 데이터 변화에 얼마나 흔들리는가 |

### 직관적 이미지 — 다트 보드 비유

| Bias | Variance | 그림 |
| --- | --- | --- |
| 낮음 | 낮음 | 정중앙에 집중 (이상적) |
| 높음 | 낮음 | 한쪽 구석에 집중 (정확한데 빗나감) |
| 낮음 | 높음 | 중앙 근처에 흩어짐 (평균은 맞는데 일관성 X) |
| 높음 | 높음 | 사방으로 흩어지고 빗나감 (최악) |

### Bias-Variance와 Under/Overfitting

> 강의 슬라이드 p34

```mermaid
flowchart TD
  M1([모델 복잡도 낮음]):::ai ==> B1[Bias 높음]:::ml
  M1 ==> V1[Variance 낮음]:::ml
  B1 ==> UF([Underfitting]):::dl

  M2([모델 복잡도 높음]):::ai ==> B2[Bias 낮음]:::ml
  M2 ==> V2[Variance 높음]:::ml
  V2 ==> OF([Overfitting]):::dl

  classDef ai fill:#EFF6FF,stroke:#2563EB,color:#172554,stroke-width:2px;
  classDef ml fill:#FEF3C7,stroke:#D97706,color:#422006,stroke-width:2px;
  classDef dl fill:#FEE2E2,stroke:#DC2626,color:#450A0A,stroke-width:2px;
```

- **편향이 크다** = 가설 $g$와 실제 $f$의 차이가 큼 → 모델이 너무 단순 → **Underfitting**
- **분산이 크다** = 같은 가설 공간 내에서도 결과가 들쭉날쭉 → 데이터에 과민 → **Overfitting**

### Trade-off의 본질

> 강의 슬라이드 p35~p36

| 모델 복잡도 ↑ | Bias ↓ | Variance ↑ | Overfitting 위험 |
| --- | --- | --- | --- |
| 모델 복잡도 ↓ | Bias ↑ | Variance ↓ | Underfitting 위험 |

→ **하나를 줄이려면 다른 하나가 늘어난다.** 둘의 합을 최소화하는 "Sweet Spot"을 찾는 것이 모델 튜닝의 본질.

### 식으로 보면 (참고만)

Out-of-sample error는 대략 다음으로 분해된다:
$$E_{\text{out}} \approx \text{Bias}^2 + \text{Variance} + \text{Irreducible Noise}$$

- **Irreducible Noise**: 데이터 자체의 노이즈. 어떤 모델로도 줄일 수 없음.
- 우리가 통제할 수 있는 건 Bias와 Variance.

> 💡 실습 참조: `2_기계학습개요-2_trade-off-test/` 폴더에 Python 코드와 데이터 있음.

### 해결 가이드라인

| 진단 | 처방 |
| --- | --- |
| **Underfitting** (Bias 큼) | 모델 복잡도 ↑, 특성 더 만들기, 학습 더 시키기 |
| **Overfitting** (Variance 큼) | 모델 복잡도 ↓, 데이터 더 모으기, 규제, 앙상블 |
| 둘 다 안 좋음 | 데이터 자체나 문제 정의를 의심 |

---

## 8. 다음 챕터로 가기 전에 정리

이 챕터의 핵심을 한 줄씩 다시 짚는다.

- ML은 **통계적 추정**이다. Hoeffding이 N이 크면 표본 비율이 진짜 비율에 가까움을 보장.
- 데이터는 **i.i.d.** (독립 + 동일 분포) 여야 학습이 통한다.
- $E_{\text{in}}$ (학습 오차) ≠ $E_{\text{out}}$ (일반화 오차). **목표는 $E_{\text{out}}$ 최소화**.
- 학습 성공 = $E_{\text{in}} \approx 0$ AND $E_{\text{out}} \approx E_{\text{in}}$ 둘 다.
- 같은 분류 문제도 **FP/FN 중 어느 게 더 위험한지는 도메인에 달림**.
- 노이즈가 있으면 target은 함수가 아니라 **분포** $P(y|x)$.
- **Overfitting**: $E_{\text{in}}$은 줄지만 $E_{\text{out}}$은 오히려 증가. 모델이 노이즈까지 외움.
- **Bias-Variance**: 모델 복잡도 ↑ → Bias ↓ Variance ↑. 둘 사이 sweet spot 찾기가 핵심.

다음 챕터는 **실제 ML 프로젝트 한 사이클** — 문제 정의부터 배포까지 단계별로 짚는다.

→ [[../05_기계학습_프로젝트/detailed|Ch05. 기계학습 프로젝트]]
