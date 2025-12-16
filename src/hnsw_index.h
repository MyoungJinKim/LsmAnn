#ifndef LSM_ANN_HNSW_INDEX_H
#define LSM_ANN_HNSW_INDEX_H

#include <atomic>
#include <cassert>
#include <mutex>

#include <parallel_hashmap/phmap.h>

#include "hnsw_options.h"
#include "hnsw_session.h"
#include "hnsw_types.h"
#include "result.h"

// References:
//
// [1] Y. A. Malkov and D. A. Yashunin, "Efficient and robust approximate
// nearest neighbor search using Hierarchical Navigable Small World graphs,"
// IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 42, no.
// 4, pp. 824–836, April 2020.
//
// [2] Shurui Zhong, Dingheng Mo, and Siqiang Luo. 2025. "LSM-VEC: A Large-Scale
// Disk-Based System for Dynamic Vector Search. arXiv preprint arXiv:2505.17152.

namespace lsmann {

class DataStore;
class LshSampler;
class HnswDebugger;

class HnswIndex {
public:
  struct Candidate {
    NodeId node_id;
    float dist;

    bool operator<(const Candidate &other) const { return dist < other.dist; }
    bool operator>(const Candidate &other) const { return dist > other.dist; }
  };

public:
  explicit HnswIndex(const HnswOptions &options,
                     std::shared_ptr<DataStore> data_store,
                     std::shared_ptr<LshSampler> lsh_sampler);
  ~HnswIndex();

  HnswIndex(const HnswIndex &other) = delete;
  HnswIndex &operator=(const HnswIndex &other) = delete;

  HnswIndex(HnswIndex &&other) = delete;
  HnswIndex &operator=(HnswIndex &&other) = delete;

  // HNSW 그래프에 새 포인트를 삽입한다.
  //
  // 이 작업은 포인트를 나타내는 새 노드를 그래프에 추가하고, HNSW 알고리즘에
  // 따라 기존 노드에 연결한다.
  //
  // Args:
  //   point: 삽입할 포인트를 나타내는 벡터.
  //
  // Returns:
  //   성공 시 새로 삽입된 노드의 NodeId를 포함하는 Result 객체를 반환하거나,
  //   삽입 실패 시 (예: 메모리 할당 문제 또는 유효하지 않은 입력) 오류를
  //   반환한다.
  //
  // [1] algorithm 1
  // [2] algorithm 1
  // [1] algorithm 1
  // [2] algorithm 1
  Result<NodeId> Insert(const Point &point);

  // Explicit ID Insertions for batch loading or parallel building
  // where ID alignment with dataset index is required.
  Result<NodeId> Insert(NodeId id, const Point &point);

  // HNSW 그래프에서 주어진 쿼리 포인트에 대한 K개의 가장 가까운 이웃을
  // 검색한다.
  //
  // 이 함수는 HNSW 탐색 알고리즘을 사용하여 쿼리 포인트와 가장 가까운 K개의
  // 노드를 효율적으로 찾는다. `ef_search` 매개변수는 탐색 중 유지되는 동적
  // 후보 목록의 크기를 제어하여 탐색의 정확도와 속도 간의 균형을 조절한다.
  //
  // Args:
  //   query: 검색할 쿼리 포인트를 나타내는 벡터.
  //   K: 반환할 가장 가까운 이웃의 수.
  //   ef_search: 탐색 중 유지할 동적 후보 목록의 크기. 값이 클수록 정확도가
  //              높아지지만 탐색 시간이 길어진다. 기본값은 100이다.
  //
  // Returns:
  //   성공 시 쿼리 포인트에 대한 K개의 가장 가까운 이웃(NodeId 및 거리)을
  //   포함하는 Result 객체를 반환하거나, 탐색 실패 시 오류를 반환한다.
  //
  // [1] algorithm 5
  Result<std::vector<Candidate>> Search(const Point &query, int K,
                                        int ef_search = 100);

  void SetSamplingOptions(bool use_sampling, int sampling_threshold) {
    options_.use_sampling = use_sampling;
    options_.sampling_threshold = sampling_threshold;
  }

  size_t Size() const { return nodes_count_.load(std::memory_order_relaxed); }

private:
  std::optional<Point> GetPoint(NodeId id);

  // 레벨 level에서 entry_point에서 출발해 point와 가장 가까운 노드를 찾는다.
  // [1] algorithm 1: 6-7.
  Result<NodeId> FindClosestNodeInLevel(HnswSession &session,
                                        const Point &point, NodeId entry_point,
                                        int level);

  // 주어진 level에서 entry_point에서 출발해 query와 가장 가까운 ef개 노드를
  // 찾는다.
  // [1] algorithm 2
  Result<void> SearchLayer(HnswSession &session, const Point &query,
                           NodeId entry_point, int ef, int level,
                           std::vector<Candidate> &candidates,
                           bool in_search = false);

  // 이웃 후보 candidates를 이용해 query에 mmax개의 이웃을 선택한다.
  // 이 때 단순 거리 기반 선택이 아닌, 다양성을 고려한 선택 알고리즘 적용한다.
  // RNG(Relative Neighborhood Graph) 규칙에 따라
  // 후보 노드 `C`가 기준 노드 `S`보다 기존 이웃 `N`에 더 가깝다면, `C`는 `N`에
  // 의해 가려진(Shadowed) 것으로 간주하여 버린다."
  // [1] algorithm 4
  Result<void> SelectNeighbors(HnswSession &session, const Point &query,
                               std::vector<Candidate> &candidates, int mmax,
                               int level, std::vector<NodeId> &neighbors);

  // 이웃 후보 candidates를 이용해 query에 mmax개의 이웃을 선택한다.
  // Prune path에서는 거리 계산이 완료된 리스트가 아닌 이웃 리스트만을 가지고
  // 있으므로 이를 이용해 Candidate 리스트를 생성한 후 SelectNeighbors를
  // 호출한다.
  // [1] algorithm 1: line 15
  Result<void> SelectNeighbors(HnswSession &session, const Point &query,
                               const std::vector<NodeId> &candidates, int mmax,
                               int level, std::vector<NodeId> &neighbors);

  Result<float> GetDistance(HnswSession &session, const Point &query,
                            NodeId node_id) const;

  // general node accessor

  // Route GetNeighbors call to upper levels (nodes_) or Disk/Cache (session)
  Result<const std::vector<NodeId> *> GetNeighbors(HnswSession &session,
                                                   NodeId id, int level);

  // Route GetNeighbors call to upper levels (nodes_) or Disk/Cache (session)
  Result<void> PutNeighbors(HnswSession &session, NodeId id, int level,
                            const std::vector<NodeId> &neighbors);

  auto GetNeighbors(NodeId id, int level) -> const std::vector<NodeId> &;
  auto GetLevel(NodeId id) -> int; // helper for debugger

public:
  // --- Persistence ---
  auto Save(const std::string &index_file_path) -> Result<void>;
  auto Load(const std::string &index_file_path) -> Result<void>;

private:
  Result<void> SaveMetadata();
  Result<void> LoadMetadata();

private:
  // 메모리 상에 저장된 HNSW 그래프의 구조를 나타낸다.
  struct MemoryNode {
    // node_level이 1이면, level 0를 DataStore에 저장하므로 메모리에는 이웃 벡터
    // 하나만 가지고 있으면된다. 이제 levels[0]는 논리적인 level 1의 이웃 노드
    // 리스트를 저장한다.
    explicit MemoryNode(int lvl) : level{lvl} {
      assert(level > 0);
      levels.resize(level);
    }

    // level: 노드의 레벨. 당장 필요는 없지만, 나중에 필요할지 몰라 저장해 둔다.
    int level;
    // levels[i]: level (i+1)의 이웃 노드 리스트
    std::vector<std::vector<NodeId>> levels;
  };

private:
  HnswOptions options_;

  std::shared_ptr<DataStore> data_store_;
  std::shared_ptr<LshSampler> lsh_sampler_;

  // The entry point of the hnsw graph and its level.
  std::atomic<NodeId> entry_point_{kInvalidNodeId};
  std::atomic<int> max_level_{-1};
  std::mutex entry_point_mutex_;

  // HnswIndex가 처리하는 벡터의 차원
  // 처음에는 결정되어 있지 않다 (0). 첫 포인트가 들어오면 결정된다.
  std::atomic<int> dimension_{0};

  // LSH 샘플러의 seed
  std::atomic<uint64_t> seed_{0};
  std::mutex sampler_mutex_;

  std::atomic<NodeId> next_node_id_{0};
  std::atomic<size_t> nodes_count_{0};

  // --- level generation ---

  // 논문 [1]에서는 mL을 옵션으로 따로 두었으나, 이 구현에서는 constructor에서
  // 논문에서 제시한 이론적 최적값인 1/ln(M)으로 설정한다.
  double const mL;

  // 최고 레벨을 30정도로 설정하면 10억개 노드에서도 적절한 성능을 낸다.
  static constexpr int kMaxLevel = 30;

  // 랜덤 레벨을 생성한다. 논문 [1]에서는 mL로 정규화된 exponentially decaying
  // 확률 분포에 따라 레벨을 생성하되, 최대값을 kMaxLevel로 제한한다.

  // [1] algorithm 1: line 4.
  int RandomLevel() const;

  //
  // --- 메모리 그래프 구조 ---
  //

private:
  // HNSW 그래프의 위쪽 노드 (level > 0)을 담고 있는 Hash Map
  phmap::parallel_flat_hash_map<NodeId, std::unique_ptr<MemoryNode>> nodes_;

  // 노드의 이웃 리스트를 바꿀 때는 노드에 락을 걸어야 한다. 하지만 노드마다
  // 뮤텍스를 가지는 것은 메모리 낭비가 심하다.  mL = 0.5일 때 약 1000000개
  // 노드를 삽입하면, 상위 레이어야 약 13만개의 노드가 배치되는데 뮤텍스 하나가
  // 40~80 바이트를 차지하기 때문에 10MB 이상의 메모리를 락을 위해 사용하게
  // 된다. HNSW 그래프 탐색의 특성상 무작위의 NodeId를 탐색하게 되므로, 실제로
  // 수천개의 뮤텍스를 사용하고 NodeId에 따라 적절한 뮤텍스를 락하는 방식을
  // 이용하면 많은 메모리를 낭비하지 않고도 효율적으로 락을 구현할 수 있다.
  static constexpr size_t kNumNodeLocks = 4096;
  std::vector<std::mutex> node_locks_{kNumNodeLocks};

  std::lock_guard<std::mutex> LockNode(NodeId id);

  //
  // --- direct access from benchmark ---
  //

public:
  // Search에서 탐색된 level 0 노드 수
  std::atomic<size_t> nodes_searched_{0};
  // Search에서 필터링된 level 0 노드 수
  std::atomic<size_t> nodes_filtered_{0};

  //
  // --- 디버깅 유틸리티 ---
  //

private:
  // Debugger 클래스가 private 멤버에 접근할 수 있도록 허용
  friend class HnswDebugger;
};

} // namespace lsmann

#endif // LSM_ANN_HNSW_INDEX_H
