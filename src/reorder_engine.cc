#include "reorder_engine.h"
#include "result.h"

namespace lsmann {

ReorderEngine::ReorderEngine(std::shared_ptr<DataStore> data_store,
                             std::shared_ptr<LshSampler> lsh_sampler)
    : data_store_(data_store), lsh_sampler_(lsh_sampler) {}

double ReorderEngine::GetStructureScore(NodeId u, NodeId v,
                                        double lambda) const {
  if (!reverse_graph_.contains(u) || !reverse_graph_.contains(v)) {
    return 0.0;
  }
  double S_s = 0;
  const auto &u_in_neighbors = reverse_graph_.at(u);
  const auto &v_in_neighbors = reverse_graph_.at(v);

  for (NodeId pred : u_in_neighbors) {
    if (std::find(v_in_neighbors.begin(), v_in_neighbors.end(), pred) !=
        v_in_neighbors.end()) {
      S_s += 1.0;
    }
  }

  // check we have direct connection
  std::vector<NodeId> neighbors;
  LOG_IF_ERROR(data_store_->GetNeighbors(u, neighbors));

  double S_n = 0.0;
  if (std::find(neighbors.begin(), neighbors.end(), v) != neighbors.end()) {
    S_n = 1.0;
  }

  double S_dynamic = lsh_sampler_->ComputeCollisionsBetweenNodes(u, v);

  return S_s + S_n * (1 + lambda) * S_dynamic;
}

// [2] equation (5): collisions = m - hamming_dist
int ReorderEngine::ComputeCollisions(HashCode hash1, HashCode hash2) const {
  return hash_bits_ - std::popcount(hash1 ^ hash2);
}

void ReorderEngine::BuildHeatMapIndex() {
  hashes_snapshot_.clear();
  active_in_neighbors_snapshot_.clear();

  // Snapshot LshSampler state
  auto active_nodes = lsh_sampler_->GetActiveNodes();
  for (NodeId u : active_nodes) {
    if (auto hashes = lsh_sampler_->GetHash(u); hashes.has_value()) {
      hashes_snapshot_[u] = hashes.value();
    }
    // We need "in-neighbors" for scoring: S_s count common in-neighbors
    active_in_neighbors_snapshot_[u] = lsh_sampler_->GetActiveInNeighbors(u);
  }

  // Also need partial check for nodes involved in edges that might not be in
  // active_nodes list? But GetActiveNodes returns keys of active_in_neighbors
  // map, so it covers all v where u->v exists.

  // We need hash_bits to compute collisions
  hash_bits_ = 64; // Default implementation detail of LshSampler, hardcoded
                   // here or need Getter
}

double ReorderEngine::GetHeatMapScore(NodeId u, NodeId v, double lambda) const {
  // Use snapshot data
  if (!active_in_neighbors_snapshot_.contains(u) ||
      !active_in_neighbors_snapshot_.contains(v)) {
    return 0.0;
  }

  const auto &u_in = active_in_neighbors_snapshot_.at(u);
  const auto &v_in = active_in_neighbors_snapshot_.at(v);

  double S_s = 0.0;
  // Intersection size
  for (NodeId pred : u_in) {
    if (std::find(v_in.begin(), v_in.end(), pred) != v_in.end()) {
      S_s += 1.0;
    }
  }

  // check direct connection
  std::vector<NodeId> neighbors;
  LOG_IF_ERROR(data_store_->GetNeighbors(u, neighbors));
  double S_n = 0.0;
  if (std::find(neighbors.begin(), neighbors.end(), v) != neighbors.end()) {
    S_n = 1.0;
  }

  // Collision
  double S_dynamic = 0.0;
  if (hashes_snapshot_.contains(u) && hashes_snapshot_.contains(v)) {
    S_dynamic =
        ComputeCollisions(hashes_snapshot_.at(u), hashes_snapshot_.at(v));
  }

  return S_s + S_n * (1 + lambda) * S_dynamic;
}

void ReorderEngine::BuildReverseGraph() {
  LOG_IF_ERROR(data_store_->IterateEdges(
      [this](NodeId id, const std::vector<NodeId> &neighbors) {
        for (NodeId neighbor : neighbors) {
          reverse_graph_[neighbor].push_back(id);
        }
      }));
}

void ReorderEngine::ClearRank() { rank_table.clear(); }

void ReorderEngine::SetRank(NodeId vid, Rank rank) {
  if (vid > rank_table.size()) {
    rank_table.resize(vid + 1);
  }
  rank_table[vid] = rank;
}

bool ReorderEngine::GetNewKey(NodeId vid, std::string &key) const {
  if (rank_table.size() <= vid) {
    return false;
  }
  Rank rank = rank_table[vid];
  if (rank == 0 || rank == kInvalidRank) {
    return false;
  }
  key = std::format("Hot_{:010d}_VID_{}", rank, vid);
  return true;
}

} // namespace lsmann