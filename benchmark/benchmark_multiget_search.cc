
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <unordered_set>
#include <vector>

#include "hnsw_index.h"
#include "lsh_sampler.h"
#include "rocksdb_context.h"
#include "rocksdb_data_store.h"
#include <rocksdb/statistics.h>

using namespace lsmann;

// Helper to read ivecs (integer vectors) for ground truth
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
  std::cout << "-> Loaded " << data.size() << " ground truth vectors from "
            << filename << "\n";
  return data;
}

// Helper to read fvecs (float vectors) for queries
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
  std::cout << "-> Loaded " << data.size() << " query vectors from " << filename
            << "\n";
  return data;
}

std::shared_ptr<RocksDbContext>
InitDB(const std::string &db_path, std::shared_ptr<rocksdb::Statistics> stats) {
  rocksdb::Options options;
  if (stats)
    options.statistics = stats;
  // Read-only logic? No, just open normally
  options.create_if_missing = false; // Must exist
  options.max_open_files = -1;

  auto res = RocksDbContext::Open(options, db_path);
  if (!res) {
    std::cerr << "DB Open Failed: " << res.error().message << std::endl;
    exit(1);
  }
  return *res;
}

// Compute Recall@K
double ComputeRecall(const std::vector<HnswIndex::Candidate> &result,
                     const std::vector<int> &ground_truth, int K) {
  if (result.empty())
    return 0.0;

  std::unordered_set<int> gt_set;
  for (int i = 0; i < K && i < ground_truth.size(); ++i) {
    gt_set.insert(ground_truth[i]);
  }

  int matched = 0;
  for (const auto &cand : result) {
    if (gt_set.count(cand.node_id)) { // Assuming node_id maps 1:1 to index
                                      // if built sequentially from 0
      matched++;
    }
  }
  return static_cast<double>(matched) / gt_set.size();
}

struct SearchMetricPoint {
  std::string scenario;
  std::string label;
  double elapsed_ms;
  double qps;
  double avg_lat;
  double p99;
  double recall;
  uint64_t multiget_calls;
  uint64_t multiget_keys;
  uint64_t cache_hits;
  uint64_t cache_misses;
};

void PrintMetrics(const SearchMetricPoint &m) {
  std::cout << "\n[Progress: " << m.label << "]\n";
  std::cout << "-> Time:    " << m.elapsed_ms << " ms\n";
  std::cout << "-> QPS:     " << m.qps << "\n";
  std::cout << "-> Latency: Avg=" << m.avg_lat << " us, P99=" << m.p99
            << " us\n";
  std::cout << "-> Recall:  " << m.recall * 100.0 << " %\n";
  std::cout << "-> RocksDB Stats:\n";
  std::cout << "   MultiGet Calls: " << m.multiget_calls << "\n";
  std::cout << "   MultiGet Keys:  " << m.multiget_keys << "\n";
  std::cout << "   Cache Hits:     " << m.cache_hits << "\n";
  std::cout << "   Cache Misses:   " << m.cache_misses << "\n";

  std::cout << "JSON_METRIC: {";
  std::cout << "\"scenario\": \"" << m.scenario << "\", ";
  std::cout << "\"label\": \"" << m.label << "\", ";
  std::cout << "\"elapsed_ms\": " << m.elapsed_ms << ", ";
  std::cout << "\"qps\": " << m.qps << ", ";
  std::cout << "\"avg_lat\": " << m.avg_lat << ", ";
  std::cout << "\"p99\": " << m.p99 << ", ";
  std::cout << "\"recall\": " << m.recall << ", ";
  std::cout << "\"multiget_calls\": " << m.multiget_calls << ", ";
  std::cout << "\"multiget_keys\": " << m.multiget_keys << ", ";
  std::cout << "\"cache_hits\": " << m.cache_hits << ", ";
  std::cout << "\"cache_misses\": " << m.cache_misses;
  std::cout << "}" << std::endl;
}

int main(int argc, char **argv) {
  if (argc < 4) {
    std::cout << "Usage: ./benchmark_multiget_search <db_path> <query_fvecs> "
                 "<ground_truth_ivecs> [K] [ef_search]\n";
    return 1;
  }

  std::string db_path = argv[1];
  std::string query_path = argv[2];
  std::string gt_path = argv[3];
  int K = 10;
  if (argc > 4)
    K = std::stoi(argv[4]);
  int ef_search = 100;
  if (argc > 5)
    ef_search = std::stoi(argv[5]);

  auto queries = ReadFvecs(query_path);
  auto ground_truth = ReadIvecs(gt_path);

  if (queries.empty() || ground_truth.empty()) {
    std::cerr << "Empty queries or ground truth.\n";
    return 1;
  }

  size_t num_queries = std::min(queries.size(), ground_truth.size());
  auto stats = rocksdb::CreateDBStatistics();
  auto ctx = InitDB(db_path, stats);

  auto run_test = [&](const std::string &scenario_name, bool use_multiget) {
    if (stats)
      stats->Reset();

    HnswOptions opts;
    opts.use_multiget = use_multiget;
    HnswIndex index(opts, ctx->datastore(), std::make_shared<LshSampler>());

    std::filesystem::path db_path_fs(db_path);
    std::string index_path = (db_path_fs / "hnsw.index").string();
    auto load_res = index.Load(index_path);
    if (!load_res) {
      std::cerr << "Failed to load index: " << load_res.error().message << "\n";
      exit(1);
    }

    auto start_total = std::chrono::high_resolution_clock::now();

    double total_recall_sum = 0;
    std::vector<double> latencies;
    latencies.reserve(num_queries);

    size_t step = std::max((size_t)1, num_queries / 10);

    for (size_t i = 0; i < num_queries; ++i) {
      auto t1 = std::chrono::high_resolution_clock::now();
      auto result = index.Search(queries[i], K, ef_search);
      auto t2 = std::chrono::high_resolution_clock::now();

      double lat = std::chrono::duration<double, std::micro>(t2 - t1).count();
      latencies.push_back(lat);

      if (result) {
        total_recall_sum += ComputeRecall(*result, ground_truth[i], K);
      }

      if ((i + 1) % step == 0 || (i + 1) == num_queries) {
        auto now = std::chrono::high_resolution_clock::now();
        double elapsed_ms =
            std::chrono::duration<double, std::milli>(now - start_total)
                .count();
        size_t count = i + 1;

        double qps = count * 1000.0 / elapsed_ms;
        double avg_lat =
            std::accumulate(latencies.begin(), latencies.end(), 0.0) / count;
        double current_recall = total_recall_sum / count;

        // P99 calculation on partial data (expensive sort?)
        // Optimization: keep separate sorted vector or just sort on demand for
        // benchmark
        std::vector<double> sorted_lat = latencies;
        std::sort(sorted_lat.begin(), sorted_lat.end());
        double p99 = sorted_lat[static_cast<size_t>(count * 0.99)];

        std::string label = std::to_string(count * 100 / num_queries) + "%";
        if (count == num_queries)
          label = "Finish"; // consistent with previous scripts? or keep 100%

        SearchMetricPoint m;
        m.scenario = scenario_name;
        m.label = label;
        m.elapsed_ms = elapsed_ms;
        m.qps = qps;
        m.avg_lat = avg_lat;
        m.p99 = p99;
        m.recall = current_recall;

        if (stats) {
          m.multiget_calls =
              stats->getTickerCount(rocksdb::NUMBER_MULTIGET_CALLS);
          m.multiget_keys =
              stats->getTickerCount(rocksdb::NUMBER_MULTIGET_KEYS_READ);
          m.cache_hits = stats->getTickerCount(rocksdb::BLOCK_CACHE_HIT);
          m.cache_misses = stats->getTickerCount(rocksdb::BLOCK_CACHE_MISS);
        }
        PrintMetrics(m);
      }
    }
  };

  std::cout << "Starting Search Benchmark...\n";
  run_test("SingleGet", false);
  run_test("MultiGet", true);

  return 0;
}
