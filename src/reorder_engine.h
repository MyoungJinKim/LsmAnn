#ifndef LSM_ANN_REORDER_ENGINE_H
#define LSM_ANN_REORDER_ENGINE_H

#include <algorithm>
#include <unordered_map>
#include <vector>

#include "data_store.h"
#include "lsh_sampler.h"

namespace lsmann {

using Rank = uint32_t;
static constexpr Rank kInvalidRank = std::numeric_limits<Rank>::max();

class ReorderEngine {
public:
  ReorderEngine(std::shared_ptr<DataStore> data_store,
                std::shared_ptr<LshSampler> lsh_sampler);
  ~ReorderEngine() = default;

  // disable copy and move
  ReorderEngine(const ReorderEngine &) = delete;
  ReorderEngine &operator=(const ReorderEngine &) = delete;
  ReorderEngine(ReorderEngine &&) = delete;
  ReorderEngine &operator=(ReorderEngine &&) = delete;

  // score
  double GetStructureScore(NodeId u, NodeId v, double lambda = 1.0) const;
  double GetHeatMapScore(NodeId u, NodeId v, double lambda = 1.0) const;
  void BuildReverseGraph();

  // permuatation
  template <typename ScoreFunc>
  std::vector<NodeId> ComputePermutation(const std::vector<NodeId> &hot_nodes,
                                         int window_size,
                                         ScoreFunc score_func) {
    if (hot_nodes.empty())
      return {};

    std::vector<NodeId> permuation;
    std::unordered_map<NodeId, bool> visited;
    permuation.reserve(hot_nodes.size());

    // greedy algorithm
    permuation.push_back(hot_nodes[0]);
    visited[hot_nodes[0]] = true;

    for (size_t i = 1; i < hot_nodes.size(); ++i) {
      int start_index = std::max(0, (int)permuation.size() - window_size);

      double best_score = -1.0;
      NodeId best_node = 0;
      bool found = false;

      for (NodeId cand : hot_nodes) {
        if (visited[cand])
          continue;
        double current_score = 0.0;
        for (int w = start_index; w < permuation.size(); ++w) {
          current_score += score_func(cand, permuation[w]);
        }
        if (current_score > best_score) {
          best_score = current_score;
          best_node = cand;
          found = true;
        }
      }
      if (!found)
        break;
      permuation.push_back(best_node);
      visited[best_node] = true;

      // Log progress
      if (permuation.size() % 100 == 0) {
        std::cout << "\r[Reorder] Computed " << permuation.size() << "/"
                  << hot_nodes.size() << " ("
                  << (int)(permuation.size() * 100.0 / hot_nodes.size()) << "%)"
                  << std::flush;
      }
    }
    std::cout << std::endl;

    return permuation;
  }

  // mapping table
  void ClearRank();
  void SetRank(NodeId vid, Rank rank);
  bool GetNewKey(NodeId vid, std::string &key) const;

  // Optimized Heatmap: load data into local memory to avoid locking/copying
  // during scoring
  void BuildHeatMapIndex();

private:
  int ComputeCollisions(HashCode hash1, HashCode hash2) const;

  std::shared_ptr<DataStore> data_store_;
  std::shared_ptr<LshSampler> lsh_sampler_;

  std::unordered_map<NodeId, std::vector<NodeId>> reverse_graph_;

  // Snapshots for Heatmap score
  std::unordered_map<NodeId, std::vector<NodeId>> active_in_neighbors_snapshot_;
  std::unordered_map<NodeId, HashCode> hashes_snapshot_;
  size_t hash_bits_{0};

  std::vector<Rank> rank_table;
};

} // namespace lsmann

#endif // LSM_ANN_REORDER_ENGINE_H