---
chapter: 10
title: 앙상블 (Ensemble Learning)
tags:
  - 기말대비
  - 앙상블
  - Bagging
  - Boosting
  - RandomForest
summary: "[[summary]]"
up: "[[../_MOC|ML 기말 MOC]]"
prev: "[[../09_의사결정트리/detailed|09. 의사결정트리]]"
next: "[[../11_SVM/detailed|11. SVM]]"
---

# Ch10. 앙상블 — 자세히 보기

## 0. 이 챕터에서 배울 것

**"여러 약한 모델을 묶어 더 강한 모델을 만드는"** 메타 기법. 한 번 쭉 읽으면 손에 잡힌다.

- 왜 앙상블이 효과적인가 — **콩도르세 배심원 정리**
- 데이터 샘플링 기반 — **Bagging vs Pasting**
- **OOB(Out-of-Bag)** 평가
- **Random Forest** — 트리 + Bagging의 결합
- 순차 학습 기반 — **Boosting** (AdaBoost, Gradient Boosting)
- 모델 결합 — **Voting (Hard/Soft)**, **Stacking**
- 특성 샘플링 — Random Subspace / Random Patches
- sklearn 모델들

이 챕터를 익히면 대부분의 ML 대회에서 상위권이 쓰는 기법들을 모두 알게 된다.

---

## 1. 왜 앙상블인가? — 콩도르세 배심원 정리

> 강의 슬라이드 p2~p5

### 도입 — 두 그룹 중 어느 쪽이 더 정확한가?

| 그룹 | 구성 |
| --- | --- |
| A | **80% 정확도**의 판사 1명 |
| B | **60% 정확도**의 배심원 31명 |

→ 의외로 **B(다수결)** 이 더 정확하다 — 콩도르세의 정리(1785).

### 핵심 아이디어

> **평범한 다수가 한 명의 전문가를 이길 수 있다.**

집단 지성, 대중의 지혜, "백지장도 맞들면 낫다"의 수학적 버전.

### 콩도르세 정리의 조건

> 강의 슬라이드 p5

1. **개별적 합리성** — 각 개인이 옳을 확률이 **무작위(50%)보다 높아야** 함.
2. **판단의 독립성** — 외부 영향이나 타인 의견에 좌우되지 않아야 함.
3. **진정성 있는 투표** — 각자 자신의 판단으로.

> ⚠️ **독립성**이 깨지면 정리가 무너짐. ML에서도 마찬가지.

---

## 2. 왜 효과가 있을까 — 확률로 보기

> 강의 슬라이드 p7~p9

### 동전 던지기 비유

앞면 확률 51%인 동전을 1000번 던지면 → 앞면이 뒷면보다 많이 나올 확률 ≈ **73%**.
- 한 번은 51%로 약하지만, 1000번 평균을 내면 73%로 강력.

### ML에 적용

| 비유 | 의미 |
| --- | --- |
| 51% 동전 | **정확도 51%인 약한 모델** |
| 1000번 던짐 | **약한 모델 1000개의 앙상블** |
| 73% 확률 | 앙상블의 향상된 정확도 |

→ 개별 모델이 약해도, **충분히 많고 독립적**이면 앙상블이 강력.

---

## 3. 동전 던지기와 앙상블의 차이

> 강의 슬라이드 p10

| 측면 | 동전 던지기 | ML 앙상블 |
| --- | --- | --- |
| 독립성 | 완전 독립 | **부분 의존** (같은 데이터에서 학습) |
| 오류 | 무작위 | 어려운 샘플에서 **여러 모델이 함께 틀림** |

→ ML에서는 **모델 간 독립성을 인위적으로 만들어줘야** 한다.
방법: 데이터를 다르게, 특성을 다르게, 학습 방식을 다르게.

---

## 4. Bagging (Bootstrap Aggregating)

> 강의 슬라이드 p11~p14

### 핵심 아이디어

> **샘플링된 복수의 데이터셋으로 모델을 학습 → 결과 집계**.

```mermaid
flowchart LR
  D([전체 학습 데이터]):::ai
  D ==> S1[Bootstrap 1<br/>복원추출]:::ml
  D ==> S2[Bootstrap 2<br/>복원추출]:::ml
  D ==> S3[Bootstrap 3<br/>복원추출]:::ml
  S1 ==> M1[Model 1]:::dl
  S2 ==> M2[Model 2]:::dl
  S3 ==> M3[Model 3]:::dl
  M1 ==> A([Aggregating]):::ai
  M2 ==> A
  M3 ==> A

  classDef ai fill:#EFF6FF,stroke:#2563EB,color:#172554,stroke-width:2px;
  classDef ml fill:#FEF3C7,stroke:#D97706,color:#422006,stroke-width:2px;
  classDef dl fill:#FEE2E2,stroke:#DC2626,color:#450A0A,stroke-width:2px;
```

### 동작

1. 원본 학습 데이터에서 **복원추출**(같은 데이터 중복 허용)로 여러 새 데이터셋 생성.
2. 각 데이터셋으로 **같은 구조의 모델을 따로 학습**.
3. 예측 시 모든 모델의 결과를 **집계**(분류=다수결, 회귀=평균).

> 💡 **Bootstrap** = 복원추출. **Aggregating** = 집계.

### Bagging의 효과

- 각 모델이 **약간 다른 데이터**를 보므로 다양한 모델 생성.
- **Variance 감소** → 과적합 완화.
- 결정 트리처럼 분산이 큰 모델에 특히 효과적.

---

## 5. OOB (Out-of-Bag) 평가

> 강의 슬라이드 p13~p14

### 정의

> 복원추출 시 **선택되지 않은 데이터** = OOB sample.

| 모델 | Bootstrap 데이터 | OOB |
| --- | --- | --- |
| $h_1$ | $\{x_1, x_2, x_2, x_5, x_6\}$ | $\{x_3, x_4\}$ |
| $h_2$ | $\{x_1, x_1, x_3, x_4, x_6\}$ | $\{x_2, x_5\}$ |
| $h_3$ | $\{x_2, x_3, x_3, x_5, x_6\}$ | $\{x_1, x_4\}$ |

### OOB 예측

- 각 샘플에 대해, **그 샘플을 안 본 모델들의 예측만 결합**.
- 예: $x_4$는 $h_1, h_3$의 학습에 안 쓰임 → $\hat{y}_{OOB} = f_{agg}(h_1(x_4), h_3(x_4))$.

### OOB의 가치

- **별도의 validation set 없이도** 일반화 성능 평가 가능.
- 복원추출 시 평균적으로 **각 데이터가 약 63%만 사용** → 나머지 37%가 자연스러운 검증셋.

> 💡 sklearn `BaggingClassifier(oob_score=True)`로 활성화.

---

## 6. Pasting

> 강의 슬라이드 p15~p16

### Bagging vs Pasting

| 측면 | Bagging | Pasting |
| --- | --- | --- |
| 추출 방식 | **복원추출 (중복 허용)** | 비복원추출 (중복 X) |
| 효과 | 분산 ↓, 약간의 편향 ↑ | 분산 ↓, 편향 영향 적음 |
| OOB 가능 | ✅ | ❌ |
| sklearn | `BaggingClassifier(bootstrap=True)` | `BaggingClassifier(bootstrap=False)` |

> Bagging이 훨씬 일반적. Pasting은 데이터가 매우 많을 때 가끔.

---

## 7. Random Forest

> 강의 슬라이드 p17

> **Bagging + 결정 트리**의 결합. 가장 유명한 앙상블 모델 중 하나.

```mermaid
flowchart LR
  D([데이터]):::ai
  D ==> RF([Random Forest]):::ai
  RF ==> T1[Tree 1]:::ml
  RF ==> T2[Tree 2]:::ml
  RF ==> TN[Tree N]:::ml
  T1 ==> V([다수결/평균]):::dl
  T2 ==> V
  TN ==> V

  classDef ai fill:#EFF6FF,stroke:#2563EB,color:#172554,stroke-width:2px;
  classDef ml fill:#FEF3C7,stroke:#D97706,color:#422006,stroke-width:2px;
  classDef dl fill:#FEE2E2,stroke:#DC2626,color:#450A0A,stroke-width:2px;
```

### Random Forest = Bagging + 트리 + 특성 무작위 선택

각 트리에서:
1. **Bootstrap 샘플**로 학습 데이터 구성.
2. 각 분할 노드마다 **특성도 일부 무작위 선택** → 다양성 ↑.

→ 각 트리가 **서로 다른 데이터 + 서로 다른 특성**을 봄 → 강한 다양성.

### 장점

- 결정 트리의 **회전 민감**, **과적합** 단점을 효과적으로 보완.
- 거의 모든 상황에서 강력한 베이스라인.
- 특성 중요도(`feature_importances_`) 계산 가능.

---

## 8. Boosting — 순차 학습

> 강의 슬라이드 p18

> **여러 분류기가 순차적으로 학습**. **각 단계에서 이전 모델의 단점(오류)를 보완**.

### Bagging vs Boosting

```mermaid
flowchart TD
  E([앙상블]):::ai
  E ==> B1([Bagging<br/>병렬 학습, 독립]):::ml
  E ==> B2([Boosting<br/>순차 학습, 의존]):::dl

  B1 -.-> B1A[Random Forest]:::sub
  B2 -.-> B2A[AdaBoost]:::sub
  B2 -.-> B2B[Gradient Boosting]:::sub

  classDef ai fill:#EFF6FF,stroke:#2563EB,color:#172554,stroke-width:2px;
  classDef ml fill:#FEF3C7,stroke:#D97706,color:#422006,stroke-width:2px;
  classDef dl fill:#FEE2E2,stroke:#DC2626,color:#450A0A,stroke-width:2px;
  classDef sub fill:#F8FAFC,stroke:#94A3B8,color:#334155,stroke-width:1px;
```

| 측면 | Bagging | Boosting |
| --- | --- | --- |
| 학습 방식 | 병렬, 독립 | **순차**, 이전 모델 결과 활용 |
| 주된 효과 | **Variance 감소** | **Bias 감소** |
| 과적합 위험 | 적음 | 더 큼 (강력하지만 주의) |
| 약점 보완 | Variance 큰 모델 | Bias 큰 모델 (약한 학습자) |

---

## 9. AdaBoost (Adaptive Boosting)

> 강의 슬라이드 p19~p23

### 핵심 아이디어

> **이전 모델이 틀린 데이터에 가중치를 더 줘서**, 다음 모델이 그 어려운 샘플에 더 집중하게 함.

### 동작

> 강의 슬라이드 p20

1. 데이터 가중치 초기화: 모두 $1/m$.
2. **j번째 모델** 학습 → 가중치 반영해 학습 진행.
3. **에러율 계산**: $\text{err}_j = \frac{\sum w_i \cdot [y_i \neq \hat{y}_i]}{\sum w_i}$
4. **모델 가중치**: $\alpha_j = \eta \ln \frac{1 - \text{err}_j}{\text{err}_j}$
5. **데이터 가중치 업데이트**:
   - 맞춘 데이터: 그대로
   - **틀린 데이터: $w_i \cdot \exp(\alpha_j)$ 로 증가**
6. 정규화 후 다음 모델 학습으로.

### 예시

> 강의 슬라이드 p22

데이터 10개, 첫 모델이 2개 틀렸을 때:

| idx | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 초기 가중치 | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 |
| 예측 | O | **X** | O | O | **X** | O | O | O | O | O |
| 새 가중치 | 0.1 | **0.4** | 0.1 | 0.1 | **0.4** | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 |

→ 틀린 1, 4번 데이터의 가중치 ↑ → 다음 모델은 이들에 더 집중.

### 최종 예측

$$H(x) = \sum_{j=1}^{n} \alpha_j \cdot h_j(x)$$

- **에러율이 낮은 모델일수록 큰 가중치** $\alpha_j$.
- 모든 모델의 가중 평균이 최종 예측.

---

## 10. Gradient Boosting

> 강의 슬라이드 p24~p26

### 핵심 아이디어

> **이전 모델이 줄이지 못한 오차(residual)를 다음 모델이 학습**.

```mermaid
flowchart TD
  M1[Model 1<br/>전체 y 예측]:::ai
  M1 ==> R1([잔차 r1 = y - 예측1]):::ml
  R1 ==> M2[Model 2<br/>r1 예측]:::ai
  M2 ==> R2([잔차 r2 = r1 - 예측2]):::ml
  R2 ==> M3[Model 3<br/>r2 예측]:::ai

  classDef ai fill:#EFF6FF,stroke:#2563EB,color:#172554,stroke-width:2px;
  classDef ml fill:#FEF3C7,stroke:#D97706,color:#422006,stroke-width:2px;
```

### AdaBoost와의 결정적 차이

> 강의 슬라이드 p25

| 측면 | AdaBoost | Gradient Boosting |
| --- | --- | --- |
| 학습 방식 | 같은 task, 어려운 샘플에 가중치 ↑ | **각 모델이 다른 학습 대상 (잔차)** |
| 약한 학습자 | 보통 결정 그루터기(짧은 트리) | 보통 결정 트리 |
| 일반화 | 비교적 안정 | 매우 강력하지만 과적합 위험 |

### 최종 예측

$$H(x) = f_0(x) + \nu \sum_{j=1}^{n} h_j(x)$$

- $f_0(x)$ = 초기 모델 (예: 데이터 평균).
- $\nu$ = 학습률(반영 비율).

> 💡 현대 ML 대회 우승 단골: XGBoost, LightGBM, CatBoost = Gradient Boosting의 효율화 버전.

---

## 11. Voting — 모델 결합

> 강의 슬라이드 p27~p28

여러 모델의 결과를 어떻게 합칠 것인가? = Voting.

### Hard Voting vs Soft Voting

| 종류 | 결합 방식 |
| --- | --- |
| **Hard Voting** | 각 모델의 예측 클래스 중 **다수결** |
| **Soft Voting** | 각 모델의 **예측 확률을 평균** → 가장 높은 클래스 |

### 예시

> 강의 슬라이드 p28

4개 모델, 4 클래스 분류:

| 모델 | 확률 | Hard 예측 |
| --- | --- | --- |
| M1 | [0.30, 0.05, **0.60**, 0.05] | 2 |
| M2 | [0.35, 0.05, **0.50**, 0.10] | 2 |
| M3 | [**0.80**, 0.05, 0.10, 0.05] | 0 |
| M4 | [0.30, 0.10, 0.20, **0.40**] | 3 |

- **Hard**: 2번이 2표로 최다 → **클래스 2**.
- **Soft**: 평균 확률 [**0.44**, 0.06, 0.35, 0.15] → **클래스 0**!

> 💡 Soft Voting이 더 좋은 경우가 많음 — 확률 정보까지 활용.

---

## 12. Stacking

> 강의 슬라이드 p29

> **각 모델의 출력을 입력으로 받는** 새로운 **메타 모델**을 학습.

### 동작

1. 여러 모델(레이어 1)을 학습.
2. 그 모델들의 예측을 **입력 특성**으로 사용.
3. 정답 y를 출력으로 하는 **메타 모델(레이어 2)** 학습.

→ Voting은 단순 평균/다수결, Stacking은 **학습된 결합 함수**.

---

## 13. 기타 — Random Subspace / Random Patches

> 강의 슬라이드 p30

각 모델이 **특성도 일부만** 사용:

| 방법 | 데이터 샘플링 | 특성 샘플링 |
| --- | --- | --- |
| **Random Subspace** | 전체 사용 | 일부만 |
| **Random Patches** | 일부 | 일부 |

> 고차원 데이터에서 특히 유용.

---

## 14. sklearn 모델들

> 강의 슬라이드 p31~p36

### VotingClassifier

```python
from sklearn.ensemble import VotingClassifier
voting = VotingClassifier(
    estimators=[('lr', lr), ('rf', rf), ('svc', svc)],
    voting='soft'    # 'hard' or 'soft'
)
```

### BaggingClassifier

```python
from sklearn.ensemble import BaggingClassifier
bag = BaggingClassifier(
    estimator=DecisionTreeClassifier(),
    n_estimators=10,
    max_samples=1.0,
    bootstrap=True,    # True=Bagging, False=Pasting
    oob_score=True
)
```

### RandomForestClassifier

```python
from sklearn.ensemble import RandomForestClassifier
rf = RandomForestClassifier(
    n_estimators=100,
    max_depth=None,
    max_features='sqrt',  # 분할 시 고려할 특성 수
    bootstrap=True,
    oob_score=True
)
```

### AdaBoostClassifier

```python
from sklearn.ensemble import AdaBoostClassifier
ada = AdaBoostClassifier(
    estimator=DecisionTreeClassifier(max_depth=1),
    n_estimators=50,
    learning_rate=1.0
)
```

### GradientBoostingClassifier

```python
from sklearn.ensemble import GradientBoostingClassifier
gb = GradientBoostingClassifier(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.1
)
```

> sklearn의 GradientBoosting은 **결정 트리 기반**.

---

## 15. 다음 챕터로 가기 전에 정리

이 챕터의 핵심을 한 줄씩 다시 짚는다.

- **콩도르세 배심원 정리**: 평범한 다수가 한 명의 전문가를 이길 수 있다.
- 효과의 조건: **모델 간 독립성** + 각자 무작위보다는 나은 정확도.
- **Bagging**: 복원추출로 다른 데이터셋 → 같은 모델 여러 개 학습 → 집계.
- **OOB**: Bagging의 자연스러운 검증 셋 (선택 안 된 ~37%).
- **Pasting**: 비복원추출 버전. OOB 불가.
- **Random Forest**: Bagging + 결정 트리 + 특성 무작위 선택.
- **Boosting**: 순차 학습, 이전 모델 오류 보완. **Bias 감소**.
- **AdaBoost**: 틀린 데이터에 가중치 ↑.
- **Gradient Boosting**: 잔차를 다음 모델이 학습.
- **Voting**: Hard(다수결) vs Soft(확률 평균).
- **Stacking**: 메타 모델로 결합 학습.
- 트리 기반 앙상블(RF, GBM)이 가장 강력하고 널리 사용.

다음 챕터는 다른 형태의 강력한 분류기 — **SVM**.

→ [[../11_SVM/detailed|Ch11. SVM]]
