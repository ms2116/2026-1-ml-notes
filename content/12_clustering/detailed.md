---
chapter: 12
title: Clustering (군집)
tags:
  - 기말대비
  - 비지도학습
  - 군집
  - KMeans
  - DBSCAN
summary: "[[summary]]"
up: "[[../_MOC|ML 기말 MOC]]"
prev: "[[../11_SVM/detailed|11. SVM]]"
next: "[[../13_dimensionality_reduction/detailed|13. 차원 축소]]"
---

# Ch12. Clustering — 자세히 보기

## 0. 이 챕터에서 배울 것

**정답 라벨 없이** 데이터를 비슷한 것끼리 묶는 비지도학습 — 클러스터링.

- 지도학습 분류 vs 비지도 클러스터링의 본질적 차이
- **K-Means** — 거리 기반의 대표 알고리즘
- K-Means의 학습 과정 (초기화 → 할당 → 갱신)
- **K-Means++** — 안정적인 초기화
- 최적 K 찾기 — **엘보우** + **실루엣 분석**
- **DBSCAN** — 밀도 기반 (Core/Border/Noise Point)
- **계층적 클러스터링** — 병합적 vs 분할적, 덴드로그램
- 거리 측정 방식 (단일/완전/평균 연결)
- 외부 평가 — **자카드 지수**
- sklearn 모델들

---

## 1. 지도학습 vs 비지도학습 — 다시 정리

> 강의 슬라이드 p2~p6

| 측면 | 지도학습 (분류) | 비지도학습 (군집) |
| --- | --- | --- |
| 데이터 | 입력 + **정답 라벨** | 입력만 |
| 학습 | 입출력 관계 | 데이터 패턴, 상관관계 |
| 비용 | 라벨링 비용 (시간/금전) ↑ | 라벨링 비용 X |
| 결과 | 정해진 클래스에 매핑 | **알고리즘이 임의 그룹** 생성 |

> Ch03에서 이미 다룬 "분류 vs 군집" 차이의 심화.

---

## 2. K-Means Clustering — 가장 유명한 군집 알고리즘

> 강의 슬라이드 p7~p18

### 정의

> **K**는 클러스터 개수, **Means**는 데이터들의 좌표 평균.

거리 기반 군집:
- 데이터를 K개 그룹으로 나눔.
- 각 그룹은 **중심점(centroid)** 으로 대표.
- 데이터는 가장 가까운 중심점의 그룹에 속함.

### 목적 함수

$$\min \sum_{k=1}^{K} \sum_{x \in C_k} \|x - \mu_k\|^2$$

- $\mu_k$: 클러스터 $k$의 중심점.
- **클러스터 내 제곱거리합(SSE/Inertia) 최소화**.

### 학습 과정 — 3단계 반복

> 강의 슬라이드 p9~p15

```mermaid
flowchart TD
  S([학습 시작]):::ai
  S ==> I([초기화<br/>Initialization]):::ml
  I ==> A([할당<br/>Assignment]):::ml
  A ==> U([갱신<br/>Update]):::ml
  U ==> C{수렴?}:::dl
  C -- No --> A
  C -- Yes --> END([학습 완료]):::ai

  classDef ai fill:#EFF6FF,stroke:#2563EB,color:#172554,stroke-width:2px;
  classDef ml fill:#FEF3C7,stroke:#D97706,color:#422006,stroke-width:2px;
  classDef dl fill:#FEE2E2,stroke:#DC2626,color:#450A0A,stroke-width:2px;
```

#### 1) 초기화 (Initialization)

- **클러스터 개수 K** 결정 (사람이 정함, 하이퍼파라미터).
- **초기 중심점 위치** 결정:
  - 일정 범위 내 무작위, 또는
  - 데이터 포인트 중 무작위로 선택.

> ⚠️ **초기화가 가장 중요한 단계**. 결과를 크게 좌우.

#### 2) 할당 (Assignment)

- 모든 데이터 포인트와 모든 중심점 사이 **거리 계산** (보통 유클리드 거리).
- 각 데이터를 **가장 가까운 중심점**의 클러스터에 할당.

#### 3) 갱신 (Update)

- 각 클러스터에 할당된 데이터들의 **평균 위치**를 새 중심점으로.

#### 예시 (강의 슬라이드 p14)

- 기존 중심점: (8, 12)
- 할당된 데이터: (4, 7), (8, 5), (-2, 15), (2, 10)
- 새 중심점:
  - $x = (4 + 8 + (-2) + 2)/4 = 3$
  - $y = (7 + 5 + 15 + 10)/4 = 8.5$
- 새 중심점: (3, 8.5)

#### 수렴 조건

- 정해진 반복 횟수 도달, 또는
- 중심점의 이동 거리가 임계값 미만.

### K-Means의 단점

> 강의 슬라이드 p17~p18

| 단점 | 설명 |
| --- | --- |
| **국소 최적해(local minimum)** | 초기화에 따라 결과가 달라짐 |
| **구형 분포 가정** | 클러스터가 구 모양이 아니면 잘 못 잡음 |
| **K 사전 지정 필요** | 적절한 K를 모르면 사용 곤란 |
| **이상치 약함** | 평균 기반이라 outlier가 중심을 끌어당김 |
| **거리 기반** | 특성 스케일에 민감 → 스케일링 필요 |

---

## 3. K-Means++ — 안정적인 초기화

> 강의 슬라이드 p19~p20

### 문제

무작위 초기 중심점 → **초기 중심점들이 가까이 모일 수 있음** → 학습 불안정.

### 해결

> **서로 멀리 떨어진 점들이 초기 중심으로 선택되도록 유도**.

#### 알고리즘 개요

1. 첫 중심점: 무작위 선택.
2. 그 다음 중심점: 기존 중심점들과 **거리가 멀수록** 높은 확률로 선택.
3. K개가 될 때까지 반복.

→ sklearn `KMeans`의 기본 초기화 방법 (`init='k-means++'`).

---

## 4. 최적 K 찾기

> 강의 슬라이드 p21~p24

라벨이 없으니 K를 사전에 알 수 없는 경우가 많음. 두 가지 방법.

### 4-1. 엘보우 방법 (Elbow Method)

> 강의 슬라이드 p22

#### Inertia (이너셔)

> 각 클러스터 중심점과 그 클러스터 데이터들 사이 **제곱거리 합**.

K가 커지면 inertia는 일반적으로 감소.

#### 엘보우 포인트

- K vs Inertia 그래프를 그림.
- **감소가 급격하게 줄어드는 지점** = "팔꿈치(elbow)" → 최적 K.

```mermaid
flowchart LR
  K1[K=1<br/>Inertia 매우 큼]:::sub
  K2[K=2<br/>큰 폭 감소]:::ml
  K3[K=3<br/>큰 폭 감소]:::ml
  K4[K=4<br/>elbow!]:::dl
  K5[K=5+<br/>완만 감소]:::sub

  K1 ==> K2 ==> K3 ==> K4 ==> K5

  classDef ml fill:#FEF3C7,stroke:#D97706,color:#422006,stroke-width:2px;
  classDef dl fill:#FEE2E2,stroke:#DC2626,color:#450A0A,stroke-width:2px;
  classDef sub fill:#F8FAFC,stroke:#94A3B8,color:#334155,stroke-width:1px;
```

### 4-2. 실루엣 분석 (Silhouette Analysis)

> 강의 슬라이드 p23~p24

#### 실루엣 계수 정의

$$s = \frac{b - a}{\max(a, b)}$$

- $a$ = 같은 클러스터 내 다른 점들과의 평균 거리 (**작을수록 좋음**).
- $b$ = 가장 가까운 다른 클러스터의 점들과의 평균 거리 (**클수록 좋음**).

#### 해석

| $s$ 값 | 의미 |
| --- | --- |
| **1에 가까움** | 클러스터 내 안정적으로 속함 (잘 분리됨) |
| 0 근처 | 클러스터 경계에 있음 |
| -1에 가까움 | 잘못된 클러스터에 할당됨 |

#### 최적 K

- 여러 K 값으로 클러스터링 → 모든 데이터의 실루엣 계수 평균 계산.
- **평균이 가장 큰 K**가 최적.

---

## 5. DBSCAN — 밀도 기반 클러스터링

> 강의 슬라이드 p25~p34

K-Means의 한계(구형 가정, K 지정)를 보완.

### 핵심 아이디어

> **밀도가 높은 곳을 클러스터로**, **밀도가 낮은 곳은 노이즈**로.

### 세 가지 포인트 종류

> 강의 슬라이드 p26~p28

```mermaid
flowchart TD
  P([포인트]):::ai
  P ==> CORE([Core Point<br/>핵심 포인트]):::ml
  P ==> BOR([Border Point<br/>경계 포인트]):::dl
  P ==> NOI([Noise Point<br/>노이즈]):::sub

  CORE -.-> CORE1[반경 ε 내 m개 이상]:::sub
  BOR -.-> BOR1[Core의 이웃이지만<br/>본인은 Core 아님]:::sub
  NOI -.-> NOI1[Core도 Border도 아님<br/>= 이상치]:::sub

  classDef ai fill:#EFF6FF,stroke:#2563EB,color:#172554,stroke-width:2px;
  classDef ml fill:#FEF3C7,stroke:#D97706,color:#422006,stroke-width:2px;
  classDef dl fill:#FEE2E2,stroke:#DC2626,color:#450A0A,stroke-width:2px;
  classDef sub fill:#F8FAFC,stroke:#94A3B8,color:#334155,stroke-width:1px;
```

| 포인트 | 조건 |
| --- | --- |
| **Core (핵심)** | 반경 $\varepsilon$ 이내에 **minPts개 이상**의 이웃이 있음 |
| **Border (경계)** | Core의 이웃이지만 본인은 Core가 아님 (클러스터 경계) |
| **Noise (노이즈)** | Core도 Border도 아님 → **이상치** |

### 학습 과정

> 강의 슬라이드 p29~p33

1. **초기 포인트 선택** (임의).
2. **Core 확인**: 반경 $\varepsilon$ 내 minPts 이상이면 Core.
3. **밀도 연결성 확장**: Core 주변 포인트들을 같은 클러스터로 묶고, 그들도 Core인지 확인 반복.
4. 클러스터 내 더 확장할 Core가 없으면 종료.
5. 포함 안 된 포인트가 있으면 새 초기 포인트 선택, 반복.

### 하이퍼파라미터

> 강의 슬라이드 p34

| 파라미터 | 의미 | 너무 작으면 | 너무 크면 |
| --- | --- | --- | --- |
| **$\varepsilon$ (eps)** | Core 판단 반경 | 클러스터가 작게 잘게 쪼개짐 | 모든 점이 한 클러스터 |
| **minPts** | Core 기준 최소 이웃 수 | 노이즈에 약함 | 클러스터 못 만듦 |

### DBSCAN의 강점

- **클러스터 개수 사전 지정 불필요**.
- **임의 모양**의 클러스터 (구가 아닌, 길쭉한, 곡선 등) 처리.
- **이상치 자동 식별** (Noise Point).

---

## 6. K-Means vs DBSCAN 비교

> 강의 슬라이드 p35

| 항목 | K-Means | DBSCAN |
| --- | --- | --- |
| 기반 | 거리 (중심점) | 밀도 |
| 클러스터 수 | 사전 지정 필요 | 불필요 |
| 클러스터 형태 | 구형에 적합 | **임의 모양** |
| 이상치 처리 | 약함 (평균 끌림) | **노이즈로 자동 분류** |
| 약점 | 초기 중심점 영향 | **밀도 차이**에 약함 |

---

## 7. 계층적 클러스터링 (Hierarchical Clustering)

> 강의 슬라이드 p36~p44

> 데이터를 **계층 구조**로 점진적으로 묶거나 나눔.

### 두 가지 방식

> 강의 슬라이드 p37

| 방식 | 출발 | 진행 |
| --- | --- | --- |
| **병합적 (Agglomerative)** | 각 데이터 = 개별 클러스터 | 가까운 클러스터끼리 **합치기** |
| **분할적 (Divisive)** | 모든 데이터 = 한 클러스터 | 점차 **나누기** |

→ **병합적이 일반적이고 자주 쓰임**.

### 병합적 클러스터링 학습 과정

> 강의 슬라이드 p38~p41

1. **초기화**: 각 데이터를 개별 클러스터로.
2. **클러스터 간 거리(유사도) 측정**.
3. **가장 가까운 두 클러스터 병합**.
4. 하나의 클러스터가 남을 때까지 반복.

### 클러스터 간 거리 측정 방법

> 강의 슬라이드 p40

| 연결 방식 | 거리 정의 |
| --- | --- |
| **단일 연결 (Single)** | 두 클러스터의 **가장 가까운 두 점** 거리 |
| **완전 연결 (Complete)** | 두 클러스터의 **가장 먼 두 점** 거리 |
| **평균 연결 (Average)** | 두 클러스터 모든 점 쌍의 **평균 거리** |

### 덴드로그램 (Dendrogram)

> 강의 슬라이드 p43

> 계층적 클러스터링 결과를 **트리 형태**로 표현.

- 아래: 개별 데이터 포인트.
- 위로 갈수록: 클러스터 병합.
- **어느 높이에서 자르느냐**에 따라 클러스터 개수가 결정됨.

### 클러스터 구성 기준

> 강의 슬라이드 p44

| 기준 | 방법 |
| --- | --- |
| **거리 기준** | 클러스터 간 거리의 threshold 설정. 그보다 멀면 분리 |
| **개수 기준** | 원하는 클러스터 개수를 정해놓고 그 수에 맞는 거리에서 자름 |

---

## 8. 거리 기반 클러스터링과 전처리

> 강의 슬라이드 p45

- K-Means, 계층적, DBSCAN 모두 **거리** 사용.
- 특성 스케일이 다르면 → **큰 값 특성이 거리 계산을 지배**.
- → **반드시 StandardScaler 또는 MinMaxScaler로 스케일링**.

---

## 9. 성능 평가 — 자카드 지수

> 강의 슬라이드 p46~p47

### 내부 평가 vs 외부 평가

| 종류 | 정답 사용 | 예 |
| --- | --- | --- |
| **내부 평가** | ❌ | 엘보우 방법, 실루엣 분석 |
| **외부 평가** | ✅ (정답 라벨) | **자카드 지수** |

### 자카드 지수 (Jaccard Index)

> 두 집합의 **교집합 / 합집합** = 유사도.

$$J(A, B) = \frac{|A \cap B|}{|A \cup B|}$$

### 클러스터 평가에 적용

- 각 클러스터 = 집합 $A$.
- 정답 클래스 = 집합 $B$.
- 클러스터별 자카드 지수 계산 → 평균.

| 값 | 의미 |
| --- | --- |
| 1에 가까움 | 클러스터가 정답과 잘 일치 |
| 0 | 전혀 안 맞음 |

---

## 10. sklearn 모델들

> 강의 슬라이드 p48~p49

### KMeans

```python
from sklearn.cluster import KMeans

model = KMeans(
    n_clusters=3,
    init='k-means++',    # 'k-means++' 또는 'random'
    n_init=10,           # 반복 시도 횟수
    random_state=42
)
model.fit(X)
labels = model.labels_
centers = model.cluster_centers_
```

### DBSCAN

```python
from sklearn.cluster import DBSCAN

model = DBSCAN(
    eps=0.5,              # 반경 ε
    min_samples=5,        # minPts
    metric='euclidean'    # 'euclidean', 'manhattan', 'cosine', ...
)
labels = model.fit_predict(X)
# 노이즈 = label -1
```

### AgglomerativeClustering

```python
from sklearn.cluster import AgglomerativeClustering

model = AgglomerativeClustering(
    n_clusters=3,
    linkage='ward'    # 'ward', 'single', 'complete', 'average'
)
labels = model.fit_predict(X)
```

---

## 11. 다음 챕터로 가기 전에 정리

이 챕터의 핵심을 한 줄씩 다시 짚는다.

- **클러스터링** = 정답 없이 비슷한 데이터끼리 묶기 (비지도).
- **K-Means**: 거리 기반. **초기화 → 할당 → 갱신** 반복.
- 단점: **국소 최적**, **구형 분포 가정**, **K 사전 지정**.
- **K-Means++**: 서로 멀리 떨어진 초기 중심점 선택 → 안정.
- 최적 K: **엘보우 방법** (inertia), **실루엣 분석** (계수 평균).
- **DBSCAN**: 밀도 기반. **Core/Border/Noise** 포인트. K 지정 불필요, 임의 모양 처리.
- DBSCAN 약점: **밀도 차이**에 약함. eps와 minPts 튜닝 어려움.
- **계층적 클러스터링**: 병합적/분할적. 거리 측정(단일/완전/평균).
- **덴드로그램**으로 시각화 → 어디서 자르냐로 클러스터 수 결정.
- 모든 거리 기반 군집 → **스케일링 필수**.
- 평가: 내부(엘보우, 실루엣) vs 외부(**자카드 지수**).

다음 챕터는 비지도학습의 또 다른 큰 갈래 — **차원 축소(PCA)**.

→ [[../13_dimensionality_reduction/detailed|Ch13. 차원 축소]]
