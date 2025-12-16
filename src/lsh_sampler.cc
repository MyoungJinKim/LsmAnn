#include "lsh_sampler.h"

#include <bit>
#include <bitset>
#include <cassert>
#include <mutex>
#include <random>

namespace lsmann {

// hash_bits number of bits per hash. 논몬 [2]의  공식 (4)의 m에 해당한다.
void LshSampler::Initialize(size_t dimension, uint64_t seed, size_t hash_bits) {
  std::unique_lock lock(mutex_);
  assert(dimension > 0 && hash_bits > 0 && hash_bits <= 64);
  // initialize LshSampler only once
  if (dimension_ != 0 || hash_bits_ != 0) {
    return;
  }
  dimension_ = dimension;
  hash_bits_ = hash_bits;

  projection_vectors_.resize(hash_bits_);
  for (auto &vec : projection_vectors_) {
    vec.resize(dimension_);
  }
  // generate m random projection vectors of N(0, Id)
  thread_local std::mt19937 gen(seed);
  std::normal_distribution<> dist(0, 1);
  for (size_t i = 0; i < hash_bits_; ++i) {
    for (size_t j = 0; j < dimension_; ++j) {
      projection_vectors_[i][j] = dist(gen);
    }
  }
}

HashCode LshSampler::ComputeHash(const Point &point) {
  std::bitset<64> hash;

  // 논문 공식 (4)에서는 프로젝션 벡터와의 내적에 때라 1또는 -1로 각 해쉬 비트를
  // 결정한다. 하지만 이 방식을 사용할 경우 비트 계산이 느려지므로 우리는 1 또는
  // 0으로 해쉬 비트를 결정한다. 이에 따라 충돌을 재는 방식도 변경하여야 한다.
  for (size_t i = 0; i < hash_bits_; ++i) {
    float dot_product = 0.0f;
    for (size_t j = 0; j < dimension_; ++j) {
      dot_product += projection_vectors_[i][j] * point[j];
    }
    hash[i] = (dot_product >= 0) ? 1 : 0;
  }
  return hash.to_ullong();
}

void LshSampler::AddNodeHash(NodeId id, const HashCode &hash) {
  std::unique_lock lock(mutex_);
  hashes_.emplace(id, hash);
}

void LshSampler::LoadNodeHash(NodeId id, const HashCode &hash) {
  hashes_.emplace(id, hash);
}

int LshSampler::ComputeCollisions(HashCode hash1, HashCode hash2) {
  // 논문의 공식 (5)는 해쉬의 각 비트가 1 또는 -1일 때 내적을 매칭 갯수로 변환할
  // 때 사용하는 공식이다. 그러나 우리는 해쉬의 각 비트가 0 또는 1로 구성되어
  // 있으므로, 논문의 공식 (5)와 다르게 충돌의 갯수를 구한다.
  return hash_bits_ - std::popcount(hash1 ^ hash2);
}

int LshSampler::ComputeCollisionsOfNode(NodeId id, HashCode hash) {
  std::shared_lock lock(mutex_);

  if (auto it = hashes_.find(id); it != hashes_.end()) {
    return ComputeCollisions(it->second, hash);
  }
  // if hash is not found, return max collisions then include node `id` in
  // search traversal.
  return hash_bits_;
}

int LshSampler::ComputeCollisionsBetweenNodes(NodeId u, NodeId v) {
  std::shared_lock lock(mutex_);
  if (hashes_.contains(u) && hashes_.contains(v)) {
    return ComputeCollisions(hashes_[u], hashes_[v]);
  }
  return 0;
}

void LshSampler::RecordAccess(NodeId u, NodeId v) {
  std::unique_lock lock(mutex_);
  // if edge_access_count_ already has the edge, increment the count
  if (auto it = edge_access_count_.find(std::make_pair(u, v));
      it != edge_access_count_.end()) {
    it->second++;
    return;
  }
  edge_access_count_.emplace(std::make_pair(u, v), 1);

  // active_in_neighbors_[v]에  u가 들어 있지 않으면 u를 추가한다.
  auto &pred = active_in_neighbors_[v];
  if (std::find(pred.begin(), pred.end(), u) == pred.end()) {
    pred.push_back(u);
  }
}

uint32_t LshSampler::GetFrequency(NodeId u, NodeId v) const {
  std::shared_lock lock(mutex_);
  if (auto it = edge_access_count_.find(std::make_pair(u, v));
      it != edge_access_count_.end()) {
    return it->second;
  }
  return 0;
}

std::vector<NodeId> LshSampler::GetActiveInNeighbors(NodeId v) const {
  std::shared_lock lock(mutex_);
  if (auto it = active_in_neighbors_.find(v);
      it != active_in_neighbors_.end()) {
    return it->second;
  }
  return {};
}

std::optional<HashCode> LshSampler::GetHash(NodeId id) const {
  std::shared_lock lock(mutex_);
  if (auto it = hashes_.find(id); it != hashes_.end()) {
    return it->second;
  }
  return std::nullopt;
}

std::vector<NodeId> LshSampler::GetActiveNodes() const {
  std::shared_lock lock(mutex_);
  std::vector<NodeId> active_nodes;
  for (const auto &[id, _] : active_in_neighbors_) {
    active_nodes.push_back(id);
  }
  return active_nodes;
}

} // namespace lsmann