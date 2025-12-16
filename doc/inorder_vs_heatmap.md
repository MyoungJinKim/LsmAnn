# Sampling vs Static Scoring

이 두 방식의 핵심 차이는 **"누가 나의 부모(Predecessor)인가?"**를 정의하는 집합($P$)의 구성 원리에 있습니다. 이를 통해 목적 함수(Objective Function)가 어떻게 달라지는지 설명해 드리겠습니다.

## 기본 정의 (Definitions)

우리는 두 노드 $u$와 $v$를 물리적으로 가깝게 배치했을 때의 이득(Score)을 **공통 부모의 수(Shared Predecessors)**로 정의합니다

$$S(u, v) = |P(u) \cap P(v)|$$

여기서 $P(x)$는 노드 $x$를 가리키는 **진입 이웃 집합(Set of In-neighbors)**입니다.

## 수학적 모델 비교

### 인-오더 방식 (In-Order: Static Structural Model)

이 방식은 그래프의 정적 위상(Static Topology) 전체를 진실(Ground Truth)로 간주합니다

* 집합 정의 ($P_{static}$): 그래프 $G=(V, E)$에 존재하는 모든 에지를 포함합니다.

$$P_{static}(u) = \{ k \in V \mid (k, u) \in E \}$$

* 구성 요소 분해: 실제 에지 집합 $E$는 **활성 에지(Active, $E_{act}$)**와 **죽은 에지(Dead/Noise, $E_{dead}$)**의 합집합입니다.

$$P_{static}(u) = P_{act}(u) \cup P_{dead}(u)$$

* 점수 함수 ($S_{struct}$):

$$S_{struct}(u, v) = |(P_{act}(u) \cup P_{dead}(u)) \cap (P_{act}(v) \cup P_{dead}(v))|$$

* 문제점 (Mathematical Error): 우리가 원하는 것은 실제 쿼리 성능 향상이므로, $P_{act}$의 교집합만이 유의미합니다. 하지만 위 식은 **$P_{dead}$ 간의 교집합(Noise Term)**을 점수에 포함시킵니다.

$$S_{struct} \approx S_{real} + \underbrace{|P_{dead}(u) \cap P_{dead}(v)|}_{\text{Noise Error}}$$

* $\rightarrow$ 결과: 실제로는 같이 조회되지 않는 노드들을 "구조적으로 닮았다"는 이유로 잘못 묶게 됩니다.

### 히트맵 방식 (Heatmap: Dynamic Workload Model)

이 방식은 **쿼리 샘플링(Query Sampling)**을 통해 수집된 트래픽만을 유효한 연결로 간주합니다 

* 집합 정의 ($P_{dynamic}$): 샘플링된 쿼리 집합 $Q$에서 관측된 경로($E_{sampled}$)만을 포함합니다.

$$P_{dynamic}(u) = \{ k \in V \mid (k, u) \in E_{sampled} \}$$$$\text{where } E_{sampled} \approx E_{act} \quad (\text{if sampling is sufficient})$$

* 특징:죽은 에지($E_{dead}$)는 쿼리 경로에 나타나지 않으므로 자연스럽게 배제됩니다.

$$P_{dynamic}(u) \approx P_{act}(u)$$점수 함수 ($S_{heat}$):$$S_{heat}(u, v) \approx |P_{act}(u) \cap P_{act}(v)|$$

* 결과: 노이즈 항(Noise Error)이 제거된 순수한 쿼리 연관성만을 측정합니다.

## 확률적 해석 (Probabilistic Interpretation)

이 차이를 조건부 확률로 설명하면 더욱 명확합니다. 재정렬의 목표는 **"노드 $u$를 읽었을 때, 곧이어 노드 $v$를 읽을 확률"**을 최대화하는 것입니다.

* 목표 함수: Maximize $P(\text{Access}(v) \mid \text{Access}(u))$

1. 인-오더 방식의 가정: 모든 에지의 선택 확률이 균등(Uniform)하다고 가정합니다.

$$P(u \to v) = \frac{1}{\text{degree}(u)}$$

* 따라서, 구조적으로 연결만 되어 있다면 $u$ 다음에 $v$가 올 확률이 높다고 오판합니다.

2. 히트맵 방식의 가정: 실제 워크로드 빈도($f$)에 비례하는 확률을 사용합니다.

$$P(u \to v) \approx \frac{f(u, v)}{\sum_{w} f(u, w)}$$

* 만약 $f(u, v) = 0$ (죽은 에지)이라면, 구조적으로 연결되어 있어도 확률은 0입니다.
* 따라서 히트맵 방식은 **실제 전이 확률(Transition Probability)**이 높은 순서대로 노드를 배치하게 됩니다.

## 요약

| 특징 | 인-오더 (Structure) | 히트맵 (Heatmap) |
| --- | --- | --- |
| Predecessor 집합 | $P_{act} \cup P_{dead}$ | $P_{act}$ |
| 점수 수식 | $S_{real} + \text{Noise}$ | $S_{real}$ |
| 에지 가중치 | $w_{uv} = 1$ (모두 평등) | $w_{uv} \propto \text{Frequency}$ (차등) |
| 최적화 목표 | 그래프 위상(Topology) 보존 | 디스크 I/O (Workload) 최소화 |
| 단점 | 구조적으로 연결되어 있어도 노이즈 항이 큰 노드가 함께 배치될 수 있음 | query에 overfitting 될 수 있음. 새로운 패터의 쿼리에 성능 저하 가능 |