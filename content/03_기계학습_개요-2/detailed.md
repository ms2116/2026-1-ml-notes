---
chapter: 03
title: 기계학습 개요-2 (학습 방법 + 평가 지표)
tags:
  - 기말대비
  - ML-개론
  - 평가지표
  - 데이터불균형
summary: "[[summary]]"
up: "[[../_MOC|ML 기말 MOC]]"
prev: "[[../02_기계학습_개요/detailed|02. 기계학습 개요]]"
next: "[[../04_기계학습_개요-3/detailed|04. 기계학습 개요-3]]"
---

# Ch03. 기계학습 개요-2 — 자세히 보기

## 0. 이 챕터에서 배울 것

Ch02가 "기계학습의 부품들"이었다면, Ch03은 **"학습 방법의 갈래 + 학습 결과를 평가하는 도구"** 를 본격적으로 다룬다. 한 번 쭉 읽으면 손에 잡힌다.

- 지도 / 비지도 / 준지도 / 강화학습 — 4가지 학습 방법의 정확한 차이
- 분류와 군집이 비슷해 보이지만 본질이 다른 이유
- **Confusion Matrix** — 모든 분류 평가의 출발점
- **Accuracy, Precision, Recall, F1** — 언제 어떤 지표를 봐야 하는지
- 데이터 불균형이 평가에 미치는 영향과 해결법 (Undersampling / Oversampling)
- **ROC Curve / AUC** — 임계값 변화 전체를 훑어보는 평가 방법

뒤 챕터들에서 어떤 모델이든 결국 "잘 학습됐는가?"를 따져야 하니, 여기서 본 평가 지표는 **모든 챕터의 공통 어휘**가 된다.

---

## 1. 학습 방법 4가지 — 정확히 구분하기

> 강의 슬라이드 p3~p12

Ch01에서 큰 분류(지도/비지도/강화)를 봤다면, 여기서는 한 단계 더 깊이 들어간다.

```mermaid
graph TD
  ML([기계학습]):::root
  ML ==> SUP([지도학습]):::ai
  ML ==> UNSUP([비지도학습]):::ml
  ML ==> SEMI([준지도학습]):::sub
  ML ==> RL([강화학습]):::dl

  SUP -.-> SUP1[정답 라벨 사용]
  UNSUP -.-> UNSUP1[정답 없이 입력만]
  SEMI -.-> SEMI1[라벨 + 무라벨 혼합]
  RL -.-> RL1[보상 신호로 학습]

  classDef root fill:#F1F5F9,stroke:#334155,color:#0F172A,stroke-width:2px;
  classDef ai fill:#EFF6FF,stroke:#2563EB,color:#172554,stroke-width:2px;
  classDef ml fill:#FEF3C7,stroke:#D97706,color:#422006,stroke-width:2px;
  classDef dl fill:#FEE2E2,stroke:#DC2626,color:#450A0A,stroke-width:2px;
  classDef sub fill:#F8FAFC,stroke:#94A3B8,color:#334155,stroke-width:1px;
```

### 1-1. 지도학습 (Supervised Learning)

> 강의 슬라이드 p3~p5

- **정답이 붙은 데이터**로 학습. 정답은 보통 사람이 만든다.
- 입력 → 출력 관계를 학습해서, 처음 보는 입력에 대해 출력을 추측.

두 갈래:

| 종류 | 출력 형태 | 예시 |
| --- | --- | --- |
| **회귀 (Regression)** | 연속값 (실수) | 키 → 몸무게, 면적 → 집값 |
| **분류 (Classification)** | 이산값 (카테고리) | 사진 → 개/고양이, 메일 → 스팸/정상 |

### 1-2. 비지도학습 (Unsupervised Learning)

> 강의 슬라이드 p6~p9

- **정답 없이** 입력 데이터의 패턴, 구조, 상관관계를 학습.
- 대표 작업: **Clustering(군집화)**, **Feature extraction(특성 추출)** 등.

#### Clustering의 동작 원리

- Feature space (= 데이터의 특성이 표현된 공간)에서 **거리**를 기준으로 비슷한 데이터끼리 묶음.
- 같은 군집 = 가까운 거리, 다른 군집 = 먼 거리.

### 1-3. 분류 vs 군집 — 비슷해 보이지만 본질이 다름

> 강의 슬라이드 p8~p9

가장 자주 헷갈리는 개념. 결과만 보면 둘 다 "데이터를 그룹으로 나눔"이라 비슷.

| 측면 | 분류 (Classification) | 군집 (Clustering) |
| --- | --- | --- |
| 정답 라벨 | **있음** (학습 시 명시) | **없음** |
| 그룹의 의미 | 미리 정의 (예: 1센트, 5센트...) | 알고리즘이 임의 번호 부여 (0번, 1번...) |
| 라벨 의미 고정성 | 라벨에 **고정된 의미** | **군집 번호 자체에 의미 없음**, 실행마다 바뀔 수 있음 |
| 학습 종류 | 지도학습 | 비지도학습 |

> ⚠️ 핵심 차이: **"잘 학습된 클러스터링이 분류와 같은 결과를 내더라도, 다시 돌리면 라벨이 뒤바뀔 수 있다."**
> 예: 동전 군집을 두 번 학습했을 때, 1번 학습에선 군집 0이 "10센트", 2번 학습에선 군집 0이 "25센트"일 수 있음. 군집 번호 자체에는 의미가 없다.

### 1-4. 준지도학습 (Semi-supervised Learning)

> 강의 슬라이드 p10~p11

- 라벨이 있는 데이터(소량) + 라벨이 없는 데이터(다량)를 **함께** 사용.
- **현실에서 자주 만나는 상황**에 대응: "정답 다는 비용은 비싸지만, 데이터 모으는 비용은 싸다".

#### 대표 방법: Pseudo Labeling

1. 라벨 있는 데이터로 지도학습 모델을 일단 학습.
2. 그 모델로 라벨 없는 데이터에 **임시 정답(pseudo label)** 부여.
3. 임시 정답이 붙은 데이터까지 함께 사용해 모델 재학습.
4. 1~3 반복.

> 직관: "내가 자신있게 맞춘 답은 다음 학습에 추가하자".

### 1-5. 강화학습 (Reinforcement Learning)

> 강의 슬라이드 p12

- 에이전트(agent)가 환경(environment)에서 행동(action)을 하고 **보상(reward)** 을 받음.
- 누적 보상을 최대화하는 행동 정책을 학습.

```mermaid
graph LR
  A([에이전트]):::ai ==> ACT([행동]):::ml
  ACT ==> E([환경]):::dl
  E ==> R([보상]):::ml
  R ==> A
  E ==> S([상태]):::sub
  S ==> A

  classDef ai fill:#EFF6FF,stroke:#2563EB,color:#172554,stroke-width:2px;
  classDef ml fill:#FEF3C7,stroke:#D97706,color:#422006,stroke-width:2px;
  classDef dl fill:#FEE2E2,stroke:#DC2626,color:#450A0A,stroke-width:2px;
  classDef sub fill:#F8FAFC,stroke:#94A3B8,color:#334155,stroke-width:1px;
```

핵심 특징:
- **같은 행동도 환경/상태에 따라 보상이 달라짐**. (예: 같은 수를 둬도 상황에 따라 좋은 수/나쁜 수)
- 명시적 정답이 없지만 "보상"이라는 학습 신호가 있다 → 지도/비지도와는 다른 별개의 갈래.
- 응용: 알파고, 자율주행, 게임 AI, 로봇 제어.

---

## 2. 평가의 출발점 — Confusion Matrix

> 강의 슬라이드 p13

분류 모델을 평가할 때 가장 기초가 되는 표. 모든 평가 지표가 여기서 나온다.

> 강의 슬라이드의 표 방향: 행 = 분류 결과(예측), 열 = 실제 정답.

|  | **실제: True** | **실제: False** |
| --- | --- | --- |
| **분류 결과: True** | TP (True Positive) | FP (False Positive) |
| **분류 결과: False** | FN (False Negative) | TN (True Negative) |

용어:
- **TP**: 실제 True인데 모델도 True라고 예측 → 정답
- **TN**: 실제 False인데 모델도 False라고 예측 → 정답
- **FP**: 실제 False인데 모델은 True라고 예측 → **오답 (거짓 경보, False alarm)**
- **FN**: 실제 True인데 모델은 False라고 예측 → **오답 (놓침, Miss)**

> 💡 외우는 팁: T/F는 "예측이 맞았나(True) 틀렸나(False)", P/N은 "예측이 무엇이었나(Positive/Negative)".
> → **TP** = "맞춘 Positive 예측", **FN** = "틀린 Negative 예측" (= 사실 Positive였는데 놓침)

---

## 3. 평가 지표 4가지 — 언제 무엇을 봐야 하는가

> 강의 슬라이드 p13~p17

### 3-1. Accuracy (정확도)

> 강의 슬라이드 p13~p14

$$\text{Accuracy} = \frac{TP + TN}{TP + FN + FP + TN}$$

- **가장 직관적**: 전체 중에 맞춘 비율.
- **장점**: 한눈에 들어옴.
- **치명적 한계**: **데이터가 불균형하면 무력**.

#### Accuracy의 한계 예

99%가 정상, 1%가 암 환자인 의료 데이터.
- 모든 사람을 "정상"이라고 예측하는 단순 모델 → 정확도 99%.
- 하지만 정작 **암 환자는 한 명도 못 잡음** → 진짜로는 쓸모없는 모델.

→ 불균형 데이터에서는 다른 지표가 필요하다.

### 3-2. Precision (정밀도)

> 강의 슬라이드 p15

$$\text{Precision} = \frac{TP}{TP + FP}$$

- **모델이 True라고 예측한 것 중 진짜 True의 비율**.
- 직관: "**경보를 울렸을 때 그게 진짜일 확률**".
- 높을수록 → 모델이 신중함 (거짓 경보 적음).

**언제 중요한가**: 거짓 양성(FP)이 비싼 비용을 발생시킬 때.
- 예: 스팸 필터 — 정상 메일을 스팸으로 잘못 분류하면 사용자가 중요 메일을 놓침. Precision이 핵심.

### 3-3. Recall (재현율, 민감도)

> 강의 슬라이드 p15

$$\text{Recall} = \frac{TP}{TP + FN}$$

- **실제 True인 것 중 모델이 잡아낸 비율**.
- 직관: "**진짜 양성 중 몇 % 를 놓치지 않고 잡았는가**".
- 높을수록 → 모델이 빠뜨리지 않음.

**언제 중요한가**: 거짓 음성(FN, 놓침)이 위험한 상황.
- 예: 암 진단 — 진짜 환자를 정상이라고 놓치면 생명에 직결. Recall이 핵심.

### 3-4. Precision-Recall Trade-off

> 강의 슬라이드 p16

두 지표는 **상충 관계**. 한쪽을 높이면 다른 쪽이 낮아짐.

```mermaid
graph LR
  A([임계값 ↑<br/>엄격한 모델]):::ai ==> AP[Precision ↑]:::ml
  A ==> AR[Recall ↓]:::dl
  B([임계값 ↓<br/>관대한 모델]):::ai ==> BP[Precision ↓]:::dl
  B ==> BR[Recall ↑]:::ml

  classDef ai fill:#EFF6FF,stroke:#2563EB,color:#172554,stroke-width:2px;
  classDef ml fill:#FEF3C7,stroke:#D97706,color:#422006,stroke-width:2px;
  classDef dl fill:#FEE2E2,stroke:#DC2626,color:#450A0A,stroke-width:2px;
```

직관:
- **임계값(threshold)을 높이면** = "확신할 때만 True라고 함" → 잘못된 경보 줄어듦(P↑), 대신 놓치는 게 많아짐(R↓).
- **임계값을 낮추면** = "조금만 의심돼도 True" → 안 놓치지만(R↑), 거짓 경보 늘어남(P↓).

> 무엇을 우선할지는 **문제 상황**이 결정. 의료 진단 → Recall, 스팸 필터 → Precision.

### 3-5. F1 Score — 두 지표의 균형

> 강의 슬라이드 p17

$$F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$

- Precision과 Recall의 **조화평균(harmonic mean)**.
- 둘 중 하나만 높아도 F1이 올라가지 않음. **둘 다 적절히 높아야** F1이 높음.
- **데이터가 불균형할 때 Accuracy보다 신뢰할 수 있는 지표**.

#### F1 vs Accuracy 비교 예 (불균형 데이터)

> 강의 슬라이드 p19

A/B/C 3 클래스 분류, 클래스 C가 소수일 때 (PDF p19):
- 전체 **Accuracy = 0.90**, **Precision = 0.77**, **Recall = 0.69**, **F1 = 0.73**
- 특히 클래스 C는 **Precision = 0.5, Recall = 0.2**로 무너짐 → F1(C) = 0.29.
- 전체 Accuracy만 보면 좋아 보이지만, F1과 클래스별 지표가 진짜 상태를 드러냄.

→ "정확도만 보면 좋아 보이는데 실제로는 일부 클래스 성능이 무너진 모델"을 F1이 발견해준다.

> 💡 산술평균 대신 조화평균을 쓰는 이유: 한쪽이 0에 가까우면 F1도 0에 가까워짐. "둘 다 높아야 의미 있다"는 평가 철학.

---

## 4. 데이터 불균형 (Class Imbalance)

> 강의 슬라이드 p20~p22

평가 지표만으로는 부족하다. 불균형 자체를 데이터 단계에서 완화해야 할 때가 많다.

### 4-1. Undersampling — 다수 클래스를 줄이기

> 강의 슬라이드 p20~p21

- 다수 클래스의 데이터를 **샘플링해서 줄임** → 소수 클래스와 균형 맞춤.
- 장점: 학습 데이터가 작아져 계산 빠름.
- 단점: **정보 손실** — 다수 클래스의 일부 데이터를 그냥 버리는 것.

#### 대표: Tomek Links

> 강의 슬라이드 p21

- 다수/소수 클래스가 **거의 같은 위치에 있을 때**, 다수 쪽 데이터를 제거.
- 효과: 클래스 간 경계가 **더 명확해짐** → 모델이 결정 경계를 잘 학습.

### 4-2. Oversampling — 소수 클래스를 늘리기

> 강의 슬라이드 p20, p22

- 소수 클래스의 데이터를 **복제하거나 새로 생성** → 다수와 균형.
- 장점: 정보 손실 없음.
- 단점: 복제만 하면 **과적합 위험** (소수 데이터 그대로 외워버림).

#### 대표: SMOTE (Synthetic Minority Oversampling Technique)

> 강의 슬라이드 p22

- 소수 클래스 데이터 **두 점을 잇는 직선 위에** 새로운 가상 데이터를 생성.
- 단순 복제가 아니라 **새 점**을 만들어내므로 과적합 위험이 줄어듦.
- 가장 자주 쓰이는 oversampling 방법.

```mermaid
graph TD
  IMBAL([불균형 데이터]):::dl
  IMBAL ==> U([Undersampling<br/>다수 줄이기]):::ai
  IMBAL ==> O([Oversampling<br/>소수 늘리기]):::ml

  U ==> TL[Tomek Links]:::sub
  O ==> SM[SMOTE]:::sub

  classDef ai fill:#EFF6FF,stroke:#2563EB,color:#172554,stroke-width:2px;
  classDef ml fill:#FEF3C7,stroke:#D97706,color:#422006,stroke-width:2px;
  classDef dl fill:#FEE2E2,stroke:#DC2626,color:#450A0A,stroke-width:2px;
  classDef sub fill:#F8FAFC,stroke:#94A3B8,color:#334155,stroke-width:1px;
```

| 방법 | 장점 | 단점 |
| --- | --- | --- |
| Undersampling (Tomek Links) | 빠름, 결정 경계 명확 | 정보 손실 |
| Oversampling (SMOTE) | 정보 손실 없음 | 학습 시간 ↑, 과적합 가능 |

---

## 5. ROC Curve와 AUC — 임계값을 휩쓰는 평가

> 강의 슬라이드 p23~p25

이전 지표(Precision/Recall/F1)는 **하나의 임계값**에서의 성능. 임계값을 바꾸면 값도 바뀐다.
**모든 임계값에 걸친 모델 능력**을 한 그림으로 보고 싶을 때 → ROC.

### 5-1. ROC Curve (Receiver Operating Characteristic)

> 강의 슬라이드 p23~p24

축:
- **x축**: FPR (False Positive Rate) = $\frac{FP}{FP + TN}$ — 정상을 잘못 양성으로 분류한 비율
- **y축**: TPR (True Positive Rate) = Recall = $\frac{TP}{TP + FN}$ — 양성을 제대로 잡은 비율

임계값을 1 → 0으로 점차 낮추면서 (TPR, FPR) 점을 찍어 연결한 곡선.

#### ROC Curve의 모양 해석

- **왼쪽 위 모서리 (0, 1)** = 이상적 모델 (FPR=0, TPR=1).
- **대각선 (y=x)** = 무작위 추측 수준 (찍는 것과 차이가 없음).
- **곡선이 왼쪽 위로 휘어질수록** = 좋은 모델.

### 5-2. AUC (Area Under the Curve)

> 강의 슬라이드 p25

ROC 곡선 **아래의 면적**.

| AUC | 해석 |
| --- | --- |
| **1.0** | 완벽한 모델 |
| **0.9 이상** | 매우 우수 |
| **0.8 ~ 0.9** | 좋음 |
| **0.7 ~ 0.8** | 쓸 만함 |
| **0.5** | 무작위 추측 수준 (쓸모 없음) |
| **0.5 미만** | 거꾸로 예측하는 모델 (오히려 뒤집으면 좋음) |

> 💡 AUC의 강점: **임계값에 독립적**. 모델 자체의 분류 능력을 평가.

> 시험 함정:
> - "AUC가 0.5면 좋은 모델이다?" → ❌. **무작위 수준**.
> - "AUC는 데이터 불균형에 영향을 받는다?" → △. 비교적 강건하지만 극단적 불균형엔 약함. **PR-AUC** (Precision-Recall AUC)가 더 적절.

---

## 6. 다음 챕터로 가기 전에 정리

이 챕터의 핵심을 한 줄씩 다시 짚는다.

- 학습 방법은 4갈래: **지도 / 비지도 / 준지도 / 강화**.
- **분류와 군집은 결과는 비슷해 보여도 본질이 다르다** — 라벨 유무, 재현성.
- **Confusion Matrix**가 모든 분류 평가의 출발점. TP/FP/FN/TN 의미 확실히.
- **Accuracy**는 직관적이지만 불균형 데이터에 무력.
- **Precision** = "내가 양성이라 한 것 중 진짜는?", **Recall** = "진짜 양성 중 얼마나 잡았나?".
- 둘은 **트레이드오프**. 임계값 ↑ = P ↑ R ↓ / 임계값 ↓ = P ↓ R ↑.
- **F1** = P와 R의 조화평균. 불균형 데이터 평가에 적합.
- 불균형 해결: **Undersampling** (Tomek Links) / **Oversampling** (SMOTE).
- **ROC Curve** = 임계값 휩쓸며 그린 (FPR, TPR) 곡선. **AUC** = 그 면적. 임계값에 독립적.

다음 챕터에서는 **모델의 본질적 한계**를 다룬다 — 과대적합/과소적합, 편향-분산 트레이드오프, 모델 선택 전략.

→ [[../04_기계학습_개요-3/detailed|Ch04. 기계학습 개요-3]]
