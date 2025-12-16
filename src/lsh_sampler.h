#ifndef LSM_ANN_LSH_SAMPLER_H
#define LSM_ANN_LSH_SAMPLER_H

#include "hnsw_types.h"

#include <atomic>
#include <cstdint>
#include <optional>
#include <vector>

#include <parallel_hashmap/phmap.h>

namespace lsmann {

class LshSampler {
public:
  LshSampler() = default;
  ~LshSampler() = default;

  // disable copy and move
  LshSampler(const LshSampler &) = delete;
  LshSampler &operator=(const LshSampler &) = delete;
  LshSampler(LshSampler &&) = delete;
  LshSampler &operator=(LshSampler &&) = delete;

  // Initializes the LSH sampler
  //
  // hash_bits number of bits per hash. 논몬 [2]의  공식 (4)의 m에 해당한다.
  // 64를 기본값으로 설정하였다. 현재 하드웨어의 레지스터에 딱 들어가는 크기여서
  // popcount 연산이 1사이클에 처리되어 빠르나 이를 초과하게 되면 bitset<128>
  // 또는 uint64_t의 배열을 사용해야 하는데 메모리 사용량과 비용면에서
  // 비효율적인다. 또한 10억개의 노드를 구분하는데 32비트는 비슷하지 않은데
  // 해시가 겹치는 출동 확률 (false positive)이 너무 높다. 64비트를 사용하면
  // 10억개 노드를 처리할 때 메모리 사용량이 7.45GB 정도로 수용할 수 있는
  // 수준이다.
  void Initialize(size_t dimension, uint64_t seed, size_t hash_bits = 64);

  //
  // --- LSH Sampling ---
  //

  // Encode a point into a binary signed hash code.
  // [2] equation (4)
  HashCode ComputeHash(const Point &point);

  void AddNodeHash(NodeId id, const HashCode &hash);

  void LoadNodeHash(NodeId id, const HashCode &hash);

  // Counts the number of matching hash bits (collisions)
  // [2] equation (5)
  int ComputeCollisions(HashCode hash1, HashCode hash2);

  int ComputeCollisionsOfNode(NodeId u, HashCode hash);

  int ComputeCollisionsBetweenNodes(NodeId u, NodeId v);

  //
  // --- Heatmap ---
  //

  // Record the access from node u to node v
  void RecordAccess(NodeId u, NodeId v);

  uint32_t GetFrequency(NodeId u, NodeId v) const;

  std::vector<NodeId> GetActiveInNeighbors(NodeId v) const;

  std::optional<HashCode> GetHash(NodeId id) const;

  std::vector<NodeId> GetActiveNodes() const;

private:
  size_t dimension_{0};
  size_t hash_bits_{0};

  std::vector<std::vector<float>> projection_vectors_;
  phmap::parallel_flat_hash_map<NodeId, HashCode> hashes_;

  // for heatmap
  phmap::parallel_flat_hash_map<std::pair<NodeId, NodeId>, uint32_t>
      edge_access_count_;

  phmap::parallel_flat_hash_map<NodeId, std::vector<NodeId>>
      active_in_neighbors_;

  mutable std::shared_mutex mutex_;
};

} // namespace lsmann

#endif // LSM_ANN_LSH_SAMPLER_H
