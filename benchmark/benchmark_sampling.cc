#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include "hnsw_index.h"
#include "lsh_sampler.h"
#include "rocksdb_context.h"
#include <rocksdb/options.h>

using namespace lsmann;

struct Config {
  std::string db_path;
  std::string query_path;
  std::string gt_path;
  bool use_multiget = false;
  int start = 45;
  int end = 53;
  int step = 1;
};

// ... Helper functions ...

namespace {
std::vector<std::vector<float>> ReadFvecs(const std::string &filename) {
  std::ifstream input(filename, std::ios::binary);
  if (!input.is_open()) {
    std::cerr << "Error: Could not open file " << filename << std::endl;
    exit(1);
  }
  std::vector<std::vector<float>> data;
  while (!input.eof()) {
    int dim;
    input.read(reinterpret_cast<char *>(&dim), sizeof(int));
    if (input.gcount() != sizeof(int))
      break;
    std::vector<float> vec(dim);
    input.read(reinterpret_cast<char *>(vec.data()), dim * sizeof(float));
    if (input.gcount() != static_cast<std::streamsize>(dim * sizeof(float)))
      break;
    data.push_back(std::move(vec));
  }
  return data;
}

std::vector<std::vector<int>> ReadIvecs(const std::string &filename) {
  std::ifstream input(filename, std::ios::binary);
  if (!input.is_open()) {
    std::cerr << "Error: Could not open file " << filename << std::endl;
    exit(1);
  }
  std::vector<std::vector<int>> data;
  while (!input.eof()) {
    int dim;
    input.read(reinterpret_cast<char *>(&dim), sizeof(int));
    if (input.gcount() != sizeof(int))
      break;
    std::vector<int> vec(dim);
    input.read(reinterpret_cast<char *>(vec.data()), dim * sizeof(int));
    if (input.gcount() != static_cast<std::streamsize>(dim * sizeof(int)))
      break;
    data.push_back(std::move(vec));
  }
  return data;
}

std::shared_ptr<RocksDbContext> InitDB(const std::string &path) {
  rocksdb::Options options;
  auto res = RocksDbContext::Open(options, path);
  if (!res) {
    std::cerr << "DB Open Failed: " << res.error().message << std::endl;
    exit(1);
  }
  return *res;
}
} // namespace

void PrintUsage() {
  std::cerr << "Usage: ./benchmark_sampling --db <path> --query <fvecs> --gt "
               "<ivecs> [--range <start> <end> <step>] [--use-multiget]\n";
}

int main(int argc, char **argv) {
  Config config;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--db" && i + 1 < argc) {
      config.db_path = argv[++i];
    } else if (arg == "--query" && i + 1 < argc) {
      config.query_path = argv[++i];
    } else if (arg == "--gt" && i + 1 < argc) {
      config.gt_path = argv[++i];
    } else if (arg == "--range" && i + 3 < argc) {
      config.start = std::stoi(argv[++i]);
      config.end = std::stoi(argv[++i]);
      config.step = std::stoi(argv[++i]);
    } else if (arg == "--use-multiget") {
      config.use_multiget = true;
    }
  }

  if (config.db_path.empty() || config.query_path.empty() ||
      config.gt_path.empty()) {
    PrintUsage();
    return 1;
  }

  // Load Data
  std::cerr << "Loading Data...\n";
  auto queries = ReadFvecs(config.query_path);
  auto ground_truth = ReadIvecs(config.gt_path);

  // Init DB and Index
  auto ctx = InitDB(config.db_path);
  HnswOptions options;
  options.use_multiget = config.use_multiget;

  auto sampler = std::make_shared<LshSampler>();

  std::filesystem::path db_path(config.db_path);
  std::string index_path = (db_path / "hnsw.index").string();

  // Create Index object ONCE
  HnswIndex index(options, ctx->datastore(), sampler);
  auto load_res = index.Load(index_path);
  if (!load_res) {
    std::cerr << "Failed to load index: " << load_res.error().message << "\n";
    return 1;
  }
  std::cerr << "Index Loaded. Nodes: " << index.Size() << "\n";
  std::cout << "Threshold,QPS,Recall,NodesSearched,NodesFiltered\n";
  // Loop thresholds
  for (int t = config.start; t <= config.end; t += config.step) {
    index.SetSamplingOptions(true, t);

    index.nodes_searched_ = 0;
    index.nodes_filtered_ = 0;

    auto start = std::chrono::high_resolution_clock::now();
    double total_recall = 0;
    int k = 10;
    int ef = 100;

    for (size_t i = 0; i < queries.size(); ++i) {
      auto result = index.Search(queries[i], k, ef);
      if (!result)
        continue;

      const auto &gt_vec = ground_truth[i];
      // Simple Recall@K
      std::unordered_set<int> gt_set;
      for (int j = 0; j < k && j < (int)gt_vec.size(); ++j) {
        gt_set.insert(gt_vec[j]);
      }
      int hits = 0;
      for (const auto &cand : *result) {
        if (gt_set.count(static_cast<int>(cand.node_id))) {
          hits++;
        }
      }
      total_recall += (double)hits / k;
    }

    auto end = std::chrono::high_resolution_clock::now();
    double duration_sec = std::chrono::duration<double>(end - start).count();
    double qps = queries.size() / duration_sec;
    double avg_recall = total_recall / queries.size();
    size_t node_sarched = index.nodes_searched_;
    size_t node_filtered = index.nodes_filtered_;

    std::cout << t << "," << qps << "," << avg_recall << "," << node_sarched
              << "," << node_filtered << std::endl;
  }

  return 0;
}
