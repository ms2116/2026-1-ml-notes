---
chapter: 10
title: 앙상블 — 요약
tags:
  - 기말대비
  - 요약
detailed: "[[detailed]]"
up: "[[../_MOC|ML 기말 MOC]]"
---

# Ch10. 앙상블 — 요약

> 자세한 흐름은 [[detailed]]. 여기는 시험 직전 빠르게 훑는 용도.

---

## 30초 요약

- **콩도르세**: 평범한 다수가 한 명의 전문가를 이긴다.
- 조건: **독립성** + 무작위보다는 나은 정확도.
- **Bagging** (복원추출 → 병렬, 독립적): Variance ↓.
- **Pasting** (비복원추출): OOB 불가.
- **OOB**: Bagging의 자연 검증셋 (37%).
- **Random Forest** = Bagging + 결정 트리 + 특성 무작위 선택.
- **Boosting** (순차, 의존): Bias ↓.
- **AdaBoost**: 틀린 데이터 가중치 ↑.
- **Gradient Boosting**: 잔차를 다음 모델이 학습.
- **Voting** (Hard 다수결 / Soft 확률 평균).
- **Stacking**: 메타 모델로 결합.

---

## 한 장 정리

```mermaid
mindmap
  root((Ch10 앙상블))
    이론 기반
      콩도르세 배심원
      독립성 조건
      집단 지성
    Bagging 병렬
      Bootstrap 복원추출
      OOB 평가
      Random Forest
    Pasting
      비복원추출
      OOB 불가
    Boosting 순차
      AdaBoost 가중치
      Gradient Boosting 잔차
    결합 방법
      Hard Voting
      Soft Voting
      Stacking
    특성 샘플링
      Random Subspace
      Random Patches
```

---

## 핵심 표 1 — Bagging vs Boosting (시험 핵심!)

| 측면 | **Bagging** | **Boosting** |
| --- | --- | --- |
| 학습 방식 | **병렬, 독립적** | **순차적, 의존적** |
| 효과 | **Variance ↓** | **Bias ↓** |
| 과적합 | 약함 | 강함 (주의) |
| 대표 | Random Forest | AdaBoost, GBM |
| 다양성 출처 | 다른 데이터 | 이전 모델 보완 |

---

## 핵심 표 2 — Bagging vs Pasting

| 측면 | Bagging | Pasting |
| --- | --- | --- |
| 추출 | **복원추출** (중복 O) | 비복원추출 |
| OOB | ✅ | ❌ |
| sklearn | `bootstrap=True` | `bootstrap=False` |

---

## 핵심 표 3 — OOB (Out-of-Bag)

- 정의: Bootstrap 시 **선택 안 된 데이터** (평균 ~37%).
- 활용: 각 샘플을 안 본 모델들의 예측만 결합 → 자연스러운 **검증 셋**.
- sklearn: `oob_score=True`.

---

## 핵심 표 4 — Random Forest

| 구성 | 효과 |
| --- | --- |
| Bagging + 결정 트리 | Variance ↓ |
| + 특성 무작위 선택 | 다양성 ↑ |

- 거의 모든 상황의 강력한 베이스라인.
- 결정 트리의 회전 민감/과적합 단점 보완.
- `feature_importances_` 제공.

---

## 핵심 표 5 — AdaBoost vs Gradient Boosting (시험 단골)

| 측면 | **AdaBoost** | **Gradient Boosting** |
| --- | --- | --- |
| 핵심 | 틀린 데이터에 **가중치 ↑** | **잔차**를 다음 모델이 학습 |
| 학습 대상 | 같은 task (가중치만 다름) | **각 모델 다른 대상** |
| 약한 학습자 | 결정 그루터기 (얕은 트리) | 결정 트리 |
| 일반화 | 안정 | 강력, 과적합 주의 |
| 현대 응용 | — | XGBoost, LightGBM, CatBoost |

---

## 핵심 표 6 — Voting (Hard vs Soft)

| 종류 | 방식 |
| --- | --- |
| **Hard** | 예측 클래스의 **다수결** |
| **Soft** | 예측 **확률의 평균** → 최고 클래스 |

> Soft가 보통 더 좋음 — 확률 정보까지 활용.

#### 예: 4 모델, 4 클래스

| Hard 예측 | 2, 2, 0, 3 → **2** (다수) |
| Soft 평균 | [0.44, 0.06, 0.35, 0.15] → **0** |

→ Hard와 Soft 결과가 **다를 수 있음** (시험 단골).

---

## 핵심 표 7 — sklearn 모델

| 모델 | 핵심 파라미터 |
| --- | --- |
| `VotingClassifier` | `estimators`, `voting` ('hard'/'soft') |
| `BaggingClassifier` | `estimator`, `n_estimators`, `bootstrap`, `oob_score` |
| `RandomForestClassifier` | `n_estimators`, `max_depth`, `max_features`, `oob_score` |
| `AdaBoostClassifier` | `estimator`, `n_estimators`, `learning_rate` |
| `GradientBoostingClassifier` | `n_estimators`, `max_depth`, `learning_rate` |

---

## 핵심 개념 Q&A

> 시험 중요도 높은 순.

**Q. 앙상블의 이론적 근거?**
A. **콩도르세 배심원 정리**. 평범한 다수가 한 명의 전문가를 이길 수 있음. 단, **독립성**과 **무작위보다 나은 정확도**가 조건.

**Q. Bagging과 Boosting의 본질적 차이?**
A. **Bagging** = 병렬, 독립 학습, Variance 감소. **Boosting** = 순차, 이전 모델 오류 보완, Bias 감소.

**Q. Random Forest의 구성은?**
A. **Bagging + 결정 트리 + 특성 무작위 선택**.

**Q. OOB가 뭔가?**
A. Bagging의 **복원추출에서 선택되지 않은 데이터** (~37%). 별도 validation 없이 일반화 평가 가능.

**Q. Bagging과 Pasting의 차이?**
A. Bagging = **복원추출 (중복 허용)**, Pasting = 비복원추출. **Pasting은 OOB 불가**.

**Q. AdaBoost의 핵심 아이디어?**
A. 이전 모델이 **틀린 데이터에 가중치를 더 부여** → 다음 모델이 그 어려운 샘플에 더 집중.

**Q. Gradient Boosting의 핵심 아이디어?**
A. 이전 모델이 줄이지 못한 **잔차(residual)를 다음 모델이 학습**.

**Q. AdaBoost와 GBM의 결정적 차이?**
A. AdaBoost는 같은 task에서 가중치만 다름. **GBM은 각 모델의 학습 대상(잔차)이 다름**.

**Q. Hard Voting과 Soft Voting?**
A. **Hard** = 예측 클래스 다수결. **Soft** = 예측 확률 평균.

**Q. Hard와 Soft 결과가 항상 같은가?**
A. **다를 수 있음**. 확률은 낮지만 다수가 같은 클래스를 예측하는 경우 vs 한 모델이 강한 확신을 가질 때.

**Q. Stacking과 Voting의 차이?**
A. Voting = 단순 평균/다수결. **Stacking** = 각 모델 출력을 입력으로 받는 **메타 모델 학습**.

**Q. Random Subspace와 Random Patches의 차이?**
A. **Subspace** = 데이터 전체 + 특성 일부. **Patches** = 데이터 일부 + 특성 일부.

**Q. Random Forest가 결정 트리의 어떤 단점을 보완?**
A. **회전 민감**, **과적합**, **데이터 변화 민감**.

**Q. sklearn `oob_score`는 어디서 사용 가능?**
A. **Bagging (bootstrap=True)** 일 때만. Pasting에서는 불가.

---

## 흔한 함정

| 함정 | 정답 |
| --- | --- |
| "Bagging과 Boosting은 같은 효과" | ❌ Bagging은 Variance ↓, Boosting은 Bias ↓ |
| "Boosting은 병렬 학습" | ❌ **순차** 학습 |
| "Random Forest는 Boosting" | ❌ **Bagging** 기반 |
| "AdaBoost는 잔차를 학습" | ❌ Gradient Boosting이 잔차 학습 |
| "OOB는 Pasting에서도 사용" | ❌ **Bagging에서만** |
| "Hard와 Soft Voting 결과 같음" | ❌ 다를 수 있음 |
| "Soft Voting은 Hard보다 항상 좋음" | △ 보통은 그렇지만 모델이 확률 출력 못 하면 사용 X |
| "Boosting은 과적합에 강함" | ❌ 강력하지만 과적합 위험도 큼 |
| "Stacking = Voting" | ❌ Stacking은 메타 모델 학습, Voting은 단순 결합 |
| "sklearn GBM은 결정 트리 아닌 다른 모델" | ❌ **결정 트리 기반** |

---

## 자세히 보기

- [[detailed#1. 왜 앙상블인가? — 콩도르세 배심원 정리|콩도르세 정리]]
- [[detailed#4. Bagging (Bootstrap Aggregating)|Bagging]]
- [[detailed#5. OOB (Out-of-Bag) 평가|OOB]]
- [[detailed#6. Pasting|Pasting]]
- [[detailed#7. Random Forest|Random Forest]]
- [[detailed#8. Boosting — 순차 학습|Boosting]]
- [[detailed#9. AdaBoost (Adaptive Boosting)|AdaBoost]]
- [[detailed#10. Gradient Boosting|Gradient Boosting]]
- [[detailed#11. Voting — 모델 결합|Voting]]
- [[detailed#12. Stacking|Stacking]]
- [[detailed#14. sklearn 모델들|sklearn]]

→ 다음 챕터: [[../11_SVM/summary|Ch11. SVM]]
