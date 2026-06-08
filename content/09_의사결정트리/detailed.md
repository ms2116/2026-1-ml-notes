---
chapter: 09
title: 의사결정트리 (Decision Tree)
tags:
  - 기말대비
  - 결정트리
  - 엔트로피
  - 지니
summary: "[[summary]]"
up: "[[../_MOC|ML 기말 MOC]]"
prev: "[[../08_회귀-3/detailed|08. 회귀-3]]"
next: "[[../10_앙상블/detailed|10. 앙상블]]"
---

# Ch09. 의사결정트리 — 자세히 보기

## 0. 이 챕터에서 배울 것

스무고개처럼 **"질문을 위에서부터 내려가며"** 데이터를 분류하는 직관적 모델 — 의사결정트리. 한 번 쭉 읽으면 손에 잡힌다.

- 결정트리의 구조와 동작
- **장점 — 해석 가능** (화이트박스 모델), 전처리 부담 적음
- **Top-Down Induction** 알고리즘
- 최적 분할 기준 — **불순도(Impurity)** 의 두 측정 방법
  - **엔트로피 + Information Gain** (ID3/C4.5)
  - **지니 불순도** (CART, sklearn 기본)
- 다분기 vs **이진 분할** (sklearn은 이진만)
- 약점 — **과적합**과 데이터 **회전 민감**
- **가지치기(pruning)** 로 과적합 막기
- sklearn `DecisionTreeClassifier` 사용법

---

## 1. 의사결정트리란?

> 강의 슬라이드 p2~p4

> **"if-else 기반의 규칙"** 으로 데이터를 분류하거나 회귀하는 지도학습 모델.

논리적 전개가 **스무고개**와 비슷.

### 트리 구조

```mermaid
flowchart TD
  R([Root Node<br/>날 수 있나요?]):::ai
  R -- True --> I1([철새인가요?]):::ml
  R -- False --> I2([깃털이 있나요?]):::ml
  I1 -- True --> L1[까치]:::dl
  I1 -- False --> L2[비둘기]:::dl
  I2 -- True --> L3[닭]:::dl
  I2 -- False --> L4[펭귄]:::dl

  classDef ai fill:#EFF6FF,stroke:#2563EB,color:#172554,stroke-width:2px;
  classDef ml fill:#FEF3C7,stroke:#D97706,color:#422006,stroke-width:2px;
  classDef dl fill:#FEE2E2,stroke:#DC2626,color:#450A0A,stroke-width:2px;
```

| 노드 종류 | 의미 |
| --- | --- |
| **Root Node** | 가장 위에서 시작하는 노드. 첫 분류 질문 |
| **Internal Node** | 중간 노드. 또 다른 분류 질문 |
| **Leaf Node** (terminal) | 더 분할 안 되는 끝 노드. 최종 클래스/값 |

> 💡 분류와 회귀 모두 가능. Leaf 노드 값이 카테고리면 분류, 연속값이면 회귀.

---

## 2. 결정트리의 장점

> 강의 슬라이드 p5

| 장점 | 설명 |
| --- | --- |
| **해석 가능** | "어떤 조건을 거쳐 이 답이 나왔는지" 사람이 보고 이해 가능 |
| **시각화** | 트리 그림으로 직관적 표현 |
| **전처리 부담 적음** | 스케일링 거의 필요 X (각 노드는 한 특성만 봄) |
| **혼합 데이터 처리** | 수치형/범주형 모두 자연스럽게 다룸 |

### 화이트박스 vs 블랙박스

> 강의 슬라이드 p6

| 종류 | 예 | 특징 |
| --- | --- | --- |
| **화이트박스 (White box)** | **결정트리**, 회귀 | 추론 과정 설명 가능 |
| **블랙박스 (Black box)** | 딥러닝, 복잡한 앙상블 | 추론 과정 설명 어려움 |

> 의료·금융 같은 분야에서 결정트리가 선호되는 큰 이유 — "왜 그렇게 판단했는가"를 설명할 수 있음.

---

## 3. 트리는 어떻게 만들어지는가? — Top-Down Induction

> 강의 슬라이드 p7

```mermaid
flowchart TD
  S([데이터 D]):::ai
  S ==> A([최적의 분할 조건 A 탐색]):::ml
  A ==> B([A를 결정 속성으로 선택]):::ml
  B ==> C([A 기준으로 데이터 분할]):::ml
  C ==> D{정지 조건<br/>만족?}:::dl
  D -- No --> A
  D -- Yes --> END([트리 완성]):::ai

  classDef ai fill:#EFF6FF,stroke:#2563EB,color:#172554,stroke-width:2px;
  classDef ml fill:#FEF3C7,stroke:#D97706,color:#422006,stroke-width:2px;
  classDef dl fill:#FEE2E2,stroke:#DC2626,color:#450A0A,stroke-width:2px;
```

### 단계

1. **다음 노드에 대한 최적의 결정 조건 탐색** ($A$).
2. ($A$)를 결정 속성(node)으로 선택.
3. ($A$) 기준으로 데이터 분할 → 자식 노드 생성.
4. **정지 조건 확인** (예: 깊이 한계, 최소 샘플 수, 순도 도달).
5. 만족 안 하면 1번부터 반복.

> 핵심 질문: **"어떤 조건이 최적의 분할인가?"** → 불순도(Impurity)로 측정.

---

## 4. 불순도 (Impurity)

> 강의 슬라이드 p10~p11

> **노드 안에 서로 다른 클래스가 얼마나 섞여 있는지**를 나타내는 지표.

### 직관

| 노드 | Yes | No | 불순도 |
| --- | --- | --- | --- |
| A | 5 | 5 | 골고루 섞임 → **높음** |
| B | 9 | 1 | 한쪽이 우세 → 낮음 |
| C | 10 | 0 | 완전히 한쪽 → **0** |

→ 트리는 **불순도가 낮아지는 방향으로** 분할.

### 두 가지 측정 방법

```mermaid
flowchart TD
  IM([불순도 측정]):::ai
  IM ==> EN([엔트로피<br/>Entropy]):::ml
  IM ==> GI([지니 불순도<br/>Gini Impurity]):::ml

  EN -.-> ID3[ID3 / C4.5]:::sub
  GI -.-> CART[CART<br/>sklearn 기본]:::sub

  classDef ai fill:#EFF6FF,stroke:#2563EB,color:#172554,stroke-width:2px;
  classDef ml fill:#FEF3C7,stroke:#D97706,color:#422006,stroke-width:2px;
  classDef sub fill:#F8FAFC,stroke:#94A3B8,color:#334155,stroke-width:1px;
```

---

## 5. 엔트로피와 Information Gain

> 강의 슬라이드 p12~p17

### 정보량과 엔트로피의 직관

> 강의 슬라이드 p12~p13

- **정보 = 놀람의 정도** (= 예상치 못한 사건일수록 정보량 ↑)
- 예: "브라질이 한국전에서 이김" = 예상 → 정보량 낮음.
- 예: "한국이 브라질을 이김" = 놀람 → **정보량 높음**.

### 정보량 식

$$I(X) = -\log_2 P(X)$$

- 확률이 낮을수록 $-\log P$가 큼 → 정보량 ↑.

### 엔트로피 (평균 정보량)

$$H(X) = -\sum_{i=1}^{n} P(x_i) \log_2 P(x_i)$$

- 정보의 **기댓값**.
- 분포가 골고루 섞일수록 엔트로피 ↑ (불순도 ↑).
- 한쪽으로 몰릴수록 엔트로피 ↓ (불순도 ↓).

### Information Gain

> 강의 슬라이드 p15

> 분할 전후의 **엔트로피 감소량**.

$$\text{Gain}(S, A) = \text{Entropy}(S) - \sum_v \frac{|S_v|}{|S|} \text{Entropy}(S_v)$$

- $S$ = 분할 전 데이터, $A$ = 분할 조건, $S_v$ = 분할 후 각 자식 노드의 데이터.
- **Gain이 큰 조건 = 좋은 분할**.

### 트리 학습 전략 (Entropy 기반)

매 노드에서:
1. 가능한 모든 분할 조건에 대해 Gain 계산.
2. **Gain이 가장 큰 조건**을 그 노드의 분할 기준으로 선택.

---

## 6. 지니 불순도 (Gini Impurity)

> 강의 슬라이드 p18~p20

### 식

$$\text{Gini}(A) = 1 - \sum_i P(x_i)^2$$

- 노드 안에서 두 샘플을 뽑았을 때 **클래스가 다를 확률**.
- 최댓값 0.5 (이진 분류, 5:5일 때), 최솟값 0 (한 쪽만).

### 직관적 비교

| 노드 분포 | 엔트로피 | 지니 |
| --- | --- | --- |
| 5:5 | 1.0 | 0.5 |
| 9:1 | ~0.47 | ~0.18 |
| 10:0 | 0 | 0 |

### Entropy vs Gini

| 측면 | Entropy | Gini |
| --- | --- | --- |
| 식 | $-\sum P \log P$ | $1 - \sum P^2$ |
| 계산 비용 | $\log$ 계산 비쌈 | 빠름 |
| 결과 | 거의 유사 | 거의 유사 |
| 알고리즘 | ID3, C4.5 | **CART (sklearn 기본)** |

> 💡 실용적으로는 거의 같은 결과를 냄. **Gini가 약간 빠름**.

---

## 7. 분할 방식 — 다분기 vs 이진

> 강의 슬라이드 p22~p23

### 다분기 분할 (Multi-way split)

예: Outlook(Sunny/Overcast/Rain) 기준 → 한 번에 **3개 가지**로 분할.

### 이진 분할 (Binary split)

각 분할은 **두 가지로만** ("X = a" vs "X ≠ a", 또는 "X < threshold" vs "X ≥ threshold").

### 알고리즘별 차이

| 알고리즘 | 분할 방식 | 불순도 |
| --- | --- | --- |
| **ID3** | 다분기 | 엔트로피/IG |
| **C4.5** | 다분기 (개선) | 엔트로피/Gain Ratio |
| **CART** | **이진** | 지니 (또는 엔트로피) |

> ⚠️ **sklearn은 CART 기반 → 이진 분할만 지원**.

### CART의 범주형 처리 (sklearn 기준)

> 강의 슬라이드 p24

- **One-hot encoding**: `Outlook_Sunny`, `Outlook_Overcast`, `Outlook_Rain` 각각 따로 분할 기준.
- **Label encoding**: Sunny/Overcast/Rain을 0/1/2로 매핑 후, threshold(예: 0.5, 1.5)로 이진 분할.

→ 범주형 인코딩에 따라 결과 달라짐. **One-hot이 일반적으로 더 자연스러움**.

---

## 8. 결정트리의 약점

> 강의 슬라이드 p25~p27

### 약점 1 — 데이터 회전에 민감

- 결정트리의 결정 경계는 **수평/수직 계단 모양**.
- 데이터를 살짝 회전시키면 트리 구조가 완전히 달라짐.
- **해결**: PCA 등으로 축을 정렬한 후 학습.

### 약점 2 — 과적합 위험

> 강의 슬라이드 p26~p27

- 깊이 제한 없으면 **모든 데이터를 완벽히 분류**할 때까지 분할.
- 학습 데이터의 노이즈까지 외움 → 일반화 실패.
- "한 데이터만을 위한 규칙"이 만들어질 수 있음.

---

## 9. 가지치기 (Pruning) — 과적합 방지

> 강의 슬라이드 p28~p29

### 두 가지 접근

```mermaid
flowchart TD
  P([가지치기]):::ai
  P ==> PRE([사전 가지치기<br/>Pre-pruning]):::ml
  P ==> POST([사후 가지치기<br/>Post-pruning]):::ml

  PRE -.-> PRE1[트리 생성을<br/>일찍 중단]:::sub
  POST -.-> POST1[다 만든 후<br/>가지를 잘라냄]:::sub

  classDef ai fill:#EFF6FF,stroke:#2563EB,color:#172554,stroke-width:2px;
  classDef ml fill:#FEF3C7,stroke:#D97706,color:#422006,stroke-width:2px;
  classDef sub fill:#F8FAFC,stroke:#94A3B8,color:#334155,stroke-width:1px;
```

### 사전 가지치기 (Pre-pruning)

> **트리 생성을 조기에 중단**.

대표 방법:
- 최대 깊이 제한 (`max_depth`)
- 최소 분할 샘플 수 (`min_samples_split`)
- 최대 leaf 수 (`max_leaf_nodes`)
- 최소 leaf 샘플 수 (`min_samples_leaf`)

### 사후 가지치기 (Post-pruning)

> **제약 없이 트리를 다 만든 후 가지를 잘라냄**.

- 데이터가 적은 노드를 삭제하거나 병합.
- 검증 성능이 떨어지지 않는 선에서 가지치기.

---

## 10. sklearn — `DecisionTreeClassifier`

> 강의 슬라이드 p30

```python
from sklearn.tree import DecisionTreeClassifier

model = DecisionTreeClassifier(
    criterion='gini',         # 'gini' 또는 'entropy'
    max_depth=5,              # 최대 깊이 (Pre-pruning)
    min_samples_split=2,      # 분할에 필요한 최소 샘플 수
    min_samples_leaf=1,       # leaf에 남길 최소 샘플 수
    max_leaf_nodes=None       # 최대 leaf 수
)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)
```

### 주요 파라미터

| 파라미터 | 의미 | 기본값 |
| --- | --- | --- |
| `criterion` | 불순도 측정 | `'gini'` |
| **`max_depth`** | 최대 깊이 (가장 자주 튜닝) | `None` (무제한) |
| `min_samples_split` | 분할에 필요한 최소 샘플 | 2 |
| `max_leaf_nodes` | 최대 leaf 수 | `None` |

> 💡 회귀에는 `DecisionTreeRegressor`. 인터페이스 동일.

---

## 11. 다음 챕터로 가기 전에 정리

이 챕터의 핵심을 한 줄씩 다시 짚는다.

- 결정트리 = **if-else 규칙**의 시각화. 분류·회귀 모두 가능.
- **장점**: 해석 가능(화이트박스), 전처리 부담 적음, 혼합 데이터 처리.
- **구축 방식**: Top-Down — 최적 분할 찾고 → 분할 → 정지 조건 만족까지 반복.
- **분할 기준**: 불순도(Impurity) 감소량.
- **엔트로피 + Information Gain** (ID3/C4.5) vs **지니 불순도** (CART, sklearn).
- 둘은 거의 유사한 결과. **Gini가 약간 빠름**.
- sklearn은 **이진 분할만**. 다분기 X.
- **단점**: 데이터 회전 민감, **과적합** 위험.
- 과적합 해결: **사전 가지치기** (`max_depth` 등) + 사후 가지치기.

다음 챕터는 결정트리의 약점을 보완하는 **앙상블** — Random Forest, Gradient Boosting.

→ [[../10_앙상블/detailed|Ch10. 앙상블]]
