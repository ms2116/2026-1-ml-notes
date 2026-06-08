---
chapter: 08
title: 회귀-3 (로지스틱/소프트맥스) — 요약
tags:
  - 기말대비
  - 요약
detailed: "[[detailed]]"
up: "[[../_MOC|ML 기말 MOC]]"
---

# Ch08. 회귀-3 (로지스틱/소프트맥스) — 요약

> 자세한 흐름은 [[detailed]]. 여기는 시험 직전 빠르게 훑는 용도.

---

## 30초 요약

- **로지스틱 회귀** = 이름은 회귀, 실제는 **이진 분류**.
- 4단계: **선형식 → 시그모이드 → 확률 → 임계값**.
- 시그모이드: $\sigma(z) = 1/(1+e^{-z})$. 0~1 S자 곡선.
- 손실 = **로그 손실(Binary Cross Entropy)**. MSE 대신 사용.
- L1/L2 규제 그대로 적용. sklearn `C`는 **규제 강도의 역수**.
- **Multi-class** (하나만, 합 1) vs **Multi-label** (여러개 가능, 독립).
- **소프트맥스 회귀** = 로지스틱의 K-클래스 확장.
- 소프트맥스 손실 = **크로스 엔트로피**.

---

## 한 장 정리

```mermaid
mindmap
  root((Ch08 로지스틱))
    핵심 4단계
      선형식
      시그모이드
      확률
      임계값
    시그모이드
      0~1 사이
      S자 곡선
      미분 가능
    손실 함수
      로그 손실
      Binary Cross Entropy
      MSE 안 씀
    규제
      L1
      L2
      C는 역수
    분류 종류
      Binary
      Multi-class
      Multi-label
    소프트맥스
      K 클래스
      확률 합 1
      Cross Entropy
```

---

## 핵심 표 1 — 로지스틱 회귀 4단계

| 단계 | 식 |
| --- | --- |
| 1. 선형식 | $z = w \cdot x + b$ |
| 2. 시그모이드 | $\hat{y} = \sigma(z) = \frac{1}{1 + e^{-z}}$ |
| 3. 확률 해석 | $\hat{y} = P(y = 1 \mid x)$ |
| 4. 임계값 | $\hat{y} \geq 0.5$ → 1, 아니면 0 |

---

## 핵심 표 2 — 시그모이드 함수

| 입력 $z$ | $\sigma(z)$ |
| --- | --- |
| $-\infty$ | 0 |
| 0 | **0.5** |
| $+\infty$ | 1 |

> 출력 = **확률**처럼 해석. 미분 가능 → GD로 학습.

---

## 핵심 표 3 — 로그 손실 (Binary Cross Entropy)

$$L = -[y \log \hat{y} + (1-y) \log (1 - \hat{y})]$$

| $y$ | $\hat{y}$ | 손실 |
| --- | --- | --- |
| 1 | 1 | 0 (완벽) |
| 1 | 0 | $\infty$ (최악) |
| 0 | 0 | 0 (완벽) |
| 0 | 1 | $\infty$ (최악) |

→ MSE보다 0/1 분류에 적합.

---

## 핵심 표 4 — 분류 3종 (시험 단골)

| 종류 | 의미 | 예 | 출력 |
| --- | --- | --- | --- |
| **Binary** | 두 클래스 중 하나 | 스팸/정상 | 하나의 확률 |
| **Multi-class** | K개 중 **하나** | MNIST 0~9 | K개 확률, **합 = 1** |
| **Multi-label** | K개 중 **N개** | 이미지 태그 (사람+개+자동차) | 각 **독립 확률**, 합 1 아님 |

> 핵심: Multi-class = 상호배타, Multi-label = 독립.

---

## 핵심 표 5 — 소프트맥스 함수

$$\hat{y}_k = \frac{e^{z_k}}{\sum_{i=1}^{K} e^{z_i}}$$

- 입력: K개 클래스 점수.
- 출력: K개 확률, 합 1.
- **로지스틱 회귀의 K-클래스 확장**.

---

## 핵심 표 6 — sklearn `LogisticRegression` 파라미터

| 파라미터 | 의미 |
| --- | --- |
| `penalty` | 'l1', 'l2'(기본), 'elasticnet', None |
| **`C`** | **규제 강도의 역수** (Ridge/Lasso의 `alpha`와 반대 방향!) |
| `max_iter` | 학습 반복 횟수 |
| `multi_class` | 'ovr' / 'multinomial' / 'auto' |

```python
model = LogisticRegression(penalty='l2', C=1.0, max_iter=1000)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)
```

---

## 핵심 개념 Q&A

> 시험 중요도 높은 순.

**Q. 로지스틱 회귀가 회귀인가 분류인가?**
A. 이름은 회귀지만 **분류** 모델. 특히 이진 분류.

**Q. 왜 선형 회귀를 그대로 분류에 못 쓰는가?**
A. 출력 범위 제한이 없어 음수나 1+가 나옴. 분류는 **0 또는 1**만 정답이라 범위 불일치 + 직선이 불안정.

**Q. 로지스틱 회귀의 4단계?**
A. **선형식 → 시그모이드 → 확률 해석 → 임계값 적용**.

**Q. 시그모이드 함수의 출력 범위?**
A. **0 ~ 1**. $z = 0$에서 0.5.

**Q. 왜 MSE 대신 로그 손실(Cross Entropy)?**
A. 0/1 분류의 비대칭성을 표현. 틀리면 손실이 **무한대로** 커지는 형태가 더 적합. MSE는 0/1 출력에 대해 약함.

**Q. 로그 손실이 $y=1$일 때 어떻게 동작?**
A. $L = -\log \hat{y}$. $\hat{y}$가 1에 가까울수록 0, 0에 가까울수록 $\infty$.

**Q. `C` 파라미터의 의미는?**
A. **규제 강도의 역수**. C가 **작을수록 규제 강함**. (Ridge의 `alpha`와 정반대 방향!)

**Q. Multi-class와 Multi-label의 차이?**
A. **Multi-class** = K개 중 **하나** 선택 (확률 합 1). **Multi-label** = K개 중 **여러 개** 가능 (각각 독립 확률).

**Q. 소프트맥스 회귀가 뭔가?**
A. 로지스틱 회귀의 **K-클래스 확장**. 소프트맥스 함수로 K개 확률을 만들고, **크로스 엔트로피**로 학습.

**Q. 소프트맥스 함수의 출력 합은?**
A. **항상 1**. 모든 클래스 확률을 더하면 1.

**Q. 소프트맥스 회귀의 손실 함수?**
A. **크로스 엔트로피(Cross Entropy)** — 로그 손실의 K-클래스 일반화.

**Q. 로지스틱 회귀에서 multi_class='ovr'와 'multinomial'의 차이?**
A. **OvR (One-vs-Rest)**: K개 이진 분류기 사용. **Multinomial**: 소프트맥스 회귀 직접 사용.

**Q. 로지스틱 회귀의 학습 방법은?**
A. **경사하강법**으로 로그 손실을 최소화.

**Q. `predict_proba`와 `predict`의 차이?**
A. `predict_proba` = **확률** 출력. `predict` = **클래스 라벨**(0/1).

---

## 흔한 함정

| 함정 | 정답 |
| --- | --- |
| "로지스틱 회귀는 회귀" | ❌ 이름만 회귀, 실제는 **분류** |
| "선형 회귀를 그대로 분류에 써도 됨" | ❌ 출력 범위 문제 |
| "MSE로 로지스틱 회귀 학습 가능" | △ 수학적으론 가능하지만 비효율. **로그 손실**이 적합 |
| "C가 클수록 규제가 강함" | ❌ **C는 역수**. 작을수록 강함 |
| "소프트맥스는 항상 0~1 사이" | ✅ 맞음. 합도 1 |
| "Multi-class와 Multi-label은 같음" | ❌ Multi-class = 하나만, Multi-label = 여러 개 |
| "시그모이드는 미분 불가능" | ❌ 부드러운 S곡선이라 모든 점에서 미분 가능 |
| "로지스틱 회귀에는 규제 없음" | ❌ L1, L2 모두 적용 가능 |
| "Cross Entropy는 회귀에 사용" | ❌ **분류** 손실 함수 |
| "OvR과 Multinomial 결과 항상 같음" | ❌ 다를 수 있음. Multinomial이 보통 더 일관적 |

---

## 자세히 보기

- [[detailed#2. 로지스틱 회귀의 핵심 아이디어 (4단계)|4단계]]
- [[detailed#3. 시그모이드 함수 (Sigmoid)|시그모이드]]
- [[detailed#4. 손실 함수 — 로그 손실 (Log Loss / Binary Cross Entropy)|로그 손실]]
- [[detailed#5. 로지스틱 회귀의 규제|규제]]
- [[detailed#6. 다중 분류 (Multi-class Classification)|Multi-class vs Multi-label]]
- [[detailed#7. 소프트맥스 회귀 (Softmax Regression)|소프트맥스]]
- [[detailed#9. sklearn — `LogisticRegression`|sklearn]]
- [[detailed#10. 실습 연결 — Titanic 생존 예측|Titanic 실습]]

→ 다음 챕터: [[../09_의사결정트리/summary|Ch09. 의사결정트리]]
