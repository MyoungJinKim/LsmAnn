#ifndef HNSW_LSM_HNSW_DEBUGGER_H
#define HNSW_LSM_HNSW_DEBUGGER_H

#include <chrono>
#include <iomanip>
#include <iostream>
#include <map>
#include <queue>
#include <set>

#include "L2_distance.h"
#include "hnsw_index.h"

namespace lsmann {

/**
 * HnswDebugger.hpp
 * HNSW 그래프의 구조적 무결성과 성능을 진단하는 도구
 */

// ANSI Color Codes for Report
const std::string RESET = "\033[0m";
const std::string RED = "\033[31m";
const std::string GREEN = "\033[32m";
const std::string YELLOW = "\033[33m";
const std::string BOLD = "\033[1m";

class HnswDebugger {
private:
  HnswIndex &index_;

public:
  explicit HnswDebugger(HnswIndex &index) : index_(index) {}

  void RunHealthCheck(int recall_sample_size = 100) {
    std::cout << BOLD << "\n=== HNSW Index Health Report ===\n" << RESET;

    PrintMetadata();
    CheckLayerDistribution();
    CheckConnectivity();
    CheckRecall(recall_sample_size);

    std::cout << BOLD << "================================\n" << RESET;
  }

private:
  // 1. 기본 메타데이터 출력
  void PrintMetadata() {
    std::cout << "\n[1] Metadata" << "\n";
    std::cout << "  - Total Nodes: " << index_.next_node_id_ << "\n";
    std::cout << "  - Dimensions:  " << index_.dimension_ << "\n";
    std::cout << "  - Max Level:   " << index_.max_level_.load() << "\n";
    std::cout << "  - Entry Point: " << index_.entry_point_.load() << "\n";
  }

  // 2. 계층(Layer) 분포 확인
  void CheckLayerDistribution() {
    std::cout << "\n[2] Layer Distribution" << "\n";
    std::map<int, int> layer_counts;

    for (int i{0}; i < index_.nodes_.size(); ++i) {
      // levels_ size가 1이면 level 0, size가 2면 level 0,1 ...
      auto it = index_.nodes_.find(i);
      if (it == index_.nodes_.end())
        continue;
      auto &node = it->second;
      // levels has size 'level', implying max_level = size
      int max_lvl = static_cast<int>(node->levels.size());
      layer_counts[max_lvl]++;
    }

    // Count nodes strictly at Level 0 (not in RAM)
    size_t in_ram_count = 0;
    for (auto &[lvl, c] : layer_counts)
      in_ram_count += c;
    size_t level_0_only_count = index_.next_node_id_ - in_ram_count;
    if (level_0_only_count > 0) {
      layer_counts[0] = level_0_only_count;
    }

    std::cout << "  Level | Count  | Ratio \n";
    std::cout << "  ------+--------+-------\n";

    size_t total = index_.next_node_id_;
    for (const auto &[lvl, count] : layer_counts) {
      double ratio = (static_cast<double>(count) / total) * 100.0;
      std::cout << "  " << std::setw(5) << lvl << " | " << std::setw(6) << count
                << " | " << std::fixed << std::setprecision(2) << ratio
                << "%\n";
    }
  }

  // 3. 연결성(Connectivity) 검사 (BFS)
  void CheckConnectivity() {
    std::cout << "\n[3] Connectivity Check (Layer 0)" << "\n";

    size_t total_nodes = index_.next_node_id_;
    if (total_nodes == 0) {
      std::cout << YELLOW << "  -> Empty Graph.\n" << RESET;
      return;
    }

    NodeId start_node = index_.entry_point_.load();
    std::vector<bool> visited(total_nodes, false);
    std::queue<NodeId> q;

    q.push(start_node);
    visited[start_node] = true;
    size_t visited_count = 0;

    // BFS Traversal on Layer 0
    while (!q.empty()) {
      NodeId u = q.front();
      q.pop();
      visited_count++;

      // Access neighbors via DataStore for Level 0
      std::vector<NodeId> neighbors;
      if (!index_.data_store_->GetNeighbors(u, neighbors) ||
          neighbors.empty()) {
        // If fail or empty, just continue
      }

      for (const auto &id : neighbors) {
        if (!visited[id]) {
          visited[id] = true;
          q.push(id);
        }
      }
    }

    double coverage =
        (static_cast<double>(visited_count) / total_nodes) * 100.0;

    std::cout << "  - Reachable Nodes: " << visited_count << " / "
              << total_nodes << "\n";
    std::cout << "  - Coverage: ";

    if (coverage >= 99.9)
      std::cout << GREEN << coverage << "% (Excellent)" << RESET << "\n";
    else if (coverage > 90.0)
      std::cout << YELLOW << coverage << "% (Warning: Islands Detected)"
                << RESET << "\n";
    else
      std::cout << RED << coverage << "% (Critical: Fragmented Graph)" << RESET
                << "\n";
  }

  // 4. 리콜(Recall) 및 성능 테스트
  void CheckRecall(int sample_size) {
    std::cout << "\n[4] Recall & Performance Test (Sample: " << sample_size
              << ")" << "\n";

    if (index_.next_node_id_ == 0)
      return;

    // 랜덤 쿼리 생성을 위해 데이터셋에서 샘플링하거나 노이즈 추가
    // 여기서는 데이터셋 내의 벡터를 그대로 쿼리로 사용 (Self-Recall check)
    // 실제로는 별도의 Test Set을 쓰는 것이 정확함.

    int k = 10;
    int ef = 100;
    double total_recall = 0.0;
    long long total_latency_us = 0;

    // 샘플링 간격
    size_t step =
        std::max((size_t)1, (size_t)(index_.next_node_id_ / sample_size));
    int tested_count = 0;

    for (size_t i = 0; i < index_.next_node_id_ && tested_count < sample_size;
         i += step) {
      Point query;
      if (!index_.data_store_->GetPoint(i, query).has_value()) {
        continue;
      }

      // A. Ground Truth (Brute Force)
      auto ground_truth = BruteForceSearch(query, k);

      // B. HNSW Search
      auto start = std::chrono::high_resolution_clock::now();
      auto result_exp = index_.Search(query, k, ef);
      auto end = std::chrono::high_resolution_clock::now();

      if (!result_exp)
        continue;
      auto hnsw_result = result_exp.value();

      total_latency_us +=
          std::chrono::duration_cast<std::chrono::microseconds>(end - start)
              .count();

      // C. Intersection
      std::set<NodeId> truth_set(ground_truth.begin(), ground_truth.end());
      int matches = 0;
      for (const auto &res : hnsw_result) {
        if (truth_set.contains(res.node_id))
          matches++;
      }
      total_recall += (double)matches / k;
      tested_count++;
    }

    double avg_recall = total_recall / tested_count;
    double avg_latency = (double)total_latency_us / tested_count;

    std::cout << "  - Parameters: k=" << k << ", ef_search=" << ef << "\n";
    std::cout << "  - Avg Latency: " << avg_latency << " us\n";
    std::cout << "  - Avg Recall:  ";

    if (avg_recall >= 0.95)
      std::cout << GREEN << std::fixed << std::setprecision(4) << avg_recall
                << " (Excellent)" << RESET << "\n";
    else if (avg_recall >= 0.90)
      std::cout << YELLOW << std::fixed << std::setprecision(4) << avg_recall
                << " (Good)" << RESET << "\n";
    else
      std::cout << RED << std::fixed << std::setprecision(4) << avg_recall
                << " (Poor - Check Algorithm)" << RESET << "\n";
  }

  // Helper: Brute Force Search (Private Access 활용)
  std::vector<NodeId> BruteForceSearch(const Point &query, int k) {
    using Pair = std::pair<float, NodeId>;
    std::priority_queue<Pair> pq; // Max heap

    Point point;
    for (size_t i = 0; i < index_.next_node_id_; ++i) {
      if (!index_.data_store_->GetPoint(i, point).has_value())
        continue;
      float dist = lsmann::L2Distance(query, point);
      pq.push({dist, static_cast<NodeId>(i)});
      if (pq.size() > static_cast<size_t>(k))
        pq.pop();
    }

    std::vector<NodeId> res;
    while (!pq.empty()) {
      res.push_back(pq.top().second);
      pq.pop();
    }
    std::reverse(res.begin(), res.end());
    return res;
  }
};

} // namespace lsmann

#endif // HNSW_LSM_HNSW_DEBUGGER_H