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

// Configuration
struct Config {
  std::string db_path;
  std::string query_path;
  std::string gt_path;
  int K = 10;
  int ef_search = 100;
  bool use_sampling = false;
  int sampling_threshold = 32;
  bool use_multiget = false;
};

void PrintUsage() {
  std::cout
      << "Usage: ./query_hnsw_graph [options]\n"
      << "Options:\n"
      << "  --db <path>        (required) RocksDB path\n"
      << "  --query <path>     (required) Query fvecs file\n"
      << "  --gt <path>        (required) Ground truth ivecs file\n"
      << "  --k <int>          (default: 10) Neighbors to search\n"
      << "  --ef <int>         (default: 100) Search Candidate List size\n"
      << "  --use-sampling <n> (default: false) Enable LSH sampling with "
         "threshold n\n"
      << "  --use-multiget     (default: false) Enable MultiGet\n";
}

Config ParseArgs(int argc, char **argv) {
  Config config;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--db" && i + 1 < argc) {
      config.db_path = argv[++i];
    } else if (arg == "--query" && i + 1 < argc) {
      config.query_path = argv[++i];
    } else if (arg == "--gt" && i + 1 < argc) {
      config.gt_path = argv[++i];
    } else if (arg == "--k" && i + 1 < argc) {
      config.K = std::stoi(argv[++i]);
    } else if (arg == "--ef" && i + 1 < argc) {
      config.ef_search = std::stoi(argv[++i]);
    } else if (arg == "--use-sampling") {
      if (i + 1 < argc) {
        config.use_sampling = true;
        config.sampling_threshold = std::stoi(argv[++i]);
      } else {
        std::cerr << "Error: --use-sampling requires an argument <n>\n";
        exit(1);
      }
    } else if (arg == "--use-multiget") {
      config.use_multiget = true;
    }
  }
  return config;
}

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
  // Read-only logic is handled by RocksDbDataStore usually opening in RW mode,
  // but we can just open it normally.
  auto res = RocksDbContext::Open(options, path);
  if (!res) {
    std::cerr << "DB Open Failed: " << res.error().message << std::endl;
    exit(1);
  }
  return *res;
}

int main(int argc, char **argv) {
  Config config = ParseArgs(argc, argv);
  if (config.db_path.empty() || config.query_path.empty() ||
      config.gt_path.empty()) {
    PrintUsage();
    return 1;
  }

  std::cout << "Loading Data...\n";
  auto queries = ReadFvecs(config.query_path);
  auto ground_truth = ReadIvecs(config.gt_path);

  if (queries.size() != ground_truth.size()) {
    std::cerr << "Error: Mismatch in query and ground truth size.\n";
    return 1;
  }

  std::cout << "Opening DB: " << config.db_path << "\n";
  auto ctx = InitDB(config.db_path);

  // Setup Options
  HnswOptions options;
  options.use_sampling = config.use_sampling;
  options.sampling_threshold = config.sampling_threshold;
  options.use_multiget = config.use_multiget;

  auto sampler = std::make_shared<LshSampler>();

  std::filesystem::path db_path(config.db_path);
  std::string index_path = (db_path / "hnsw.index").string();

  HnswIndex index(options, ctx->datastore(), sampler);
  auto load_res = index.Load(index_path);
  if (!load_res) {
    std::cerr << "Failed to load index: " << load_res.error().message << "\n";
    return 1;
  }
  std::cout << "Index Loaded from " << index_path << ". Nodes: " << index.Size()
            << "\n";

  std::cout << "Running " << queries.size() << " queries...\n";
  std::cout << "Config: K=" << config.K << ", ef=" << config.ef_search
            << ", Sampling=" << config.use_sampling
            << " (Th=" << config.sampling_threshold << ")"
            << ", MultiGet=" << config.use_multiget << "\n";

  std::vector<double> latencies;
  latencies.reserve(queries.size());
  double total_recall = 0;

  for (size_t i = 0; i < queries.size(); ++i) {
    auto start = std::chrono::high_resolution_clock::now();
    auto result = index.Search(queries[i], config.K, config.ef_search);
    auto end = std::chrono::high_resolution_clock::now();

    if (!result) {
      std::cerr << "Query " << i << " failed: " << result.error().message
                << "\n";
      continue;
    }

    double latency_us =
        std::chrono::duration<double, std::micro>(end - start).count();
    latencies.push_back(latency_us);

    // Calculate Recall
    const auto &gt_vec = ground_truth[i];

    std::unordered_set<int> gt_set;
    for (int j = 0; j < config.K && j < (int)gt_vec.size(); ++j) {
      gt_set.insert(gt_vec[j]);
    }

    int hits = 0;
    const auto &candidates = *result;
    for (const auto &cand : candidates) {
      if (gt_set.count(static_cast<int>(cand.node_id))) {
        hits++;
      }
    }
    total_recall += (double)hits / config.K;

    if (i == 0) {
      std::cout << "DEBUG: Query[0] (first 5 dims): ";
      for (size_t d = 0; d < std::min((size_t)5, queries[i].size()); ++d) {
        std::cout << queries[i][d] << " ";
      }
      std::cout << "\nDEBUG: GT[0] (first 5 IDs): ";
      for (size_t d = 0; d < std::min((size_t)5, gt_vec.size()); ++d) {
        std::cout << gt_vec[d] << " ";
      }
      std::cout << "\nDEBUG: Search Result[0] (first 5 output): ";
      const auto &res_cand = *result;
      for (size_t d = 0; d < std::min((size_t)5, res_cand.size()); ++d) {
        std::cout << "{" << res_cand[d].node_id << ", " << res_cand[d].dist
                  << "} ";
      }
      std::cout << "\n";
    }

    if (i > 0 && i % 1000 == 0) {
      std::cout << "." << std::flush;
    }
  }
  std::cout << "\n";

  // Statistics
  std::sort(latencies.begin(), latencies.end());
  double avg_latency =
      std::accumulate(latencies.begin(), latencies.end(), 0.0) /
      latencies.size();
  double p50 = latencies[latencies.size() * 0.50];
  double p90 = latencies[latencies.size() * 0.90];
  double p99 = latencies[latencies.size() * 0.99];
  double p999 = latencies[latencies.size() * 0.999];
  double max_lat = latencies.back();

  double avg_recall = total_recall / queries.size();

  std::cout << "========================================\n";
  std::cout << "Queries: " << queries.size() << "\n";
  std::cout << "Avg Recall@" << config.K << ": " << avg_recall * 100.0
            << " %\n";
  std::cout << "Latency (us):\n";
  std::cout << "  Avg:   " << avg_latency << "\n";
  std::cout << "  P50:   " << p50 << "\n";
  std::cout << "  P90:   " << p90 << "\n";
  std::cout << "  P99:   " << p99 << "\n";
  std::cout << "  P99.9: " << p999 << "\n";
  std::cout << "  Max:   " << max_lat << "\n";
  std::cout << "========================================\n";

  return 0;
}
