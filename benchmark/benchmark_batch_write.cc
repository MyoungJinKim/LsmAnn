
#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "hnsw_index.h"
#include "lsh_sampler.h"
#include "rocksdb_context.h"
#include "rocksdb_data_store.h"
#include <rocksdb/statistics.h>

using namespace lsmann;

// Configuration
const std::string kDbPath = "/tmp/hnsw_benchmark_db";

void CleanDB() { std::filesystem::remove_all(kDbPath); }

std::shared_ptr<RocksDbContext>
InitDB(std::shared_ptr<rocksdb::Statistics> stats) {
  CleanDB();
  rocksdb::Options options;
  if (stats)
    options.statistics = stats;
  options.create_if_missing = true;
  options.create_missing_column_families = true;

  auto res = RocksDbContext::Open(options, kDbPath);
  if (!res) {
    std::cerr << "DB Open Failed: " << res.error().message << std::endl;
    exit(1);
  }
  return *res;
}

// [A] Read fvecs file
auto ReadFvecs(const std::string &filename, size_t max_elements = 0)
    -> std::vector<std::vector<float>> {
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

    if (max_elements > 0 && data.size() >= max_elements)
      break;
  }
  std::cout << "-> Loaded " << data.size() << " vectors from " << filename
            << "\n";
  return data;
}

// [B] Generate Random Data
auto GenerateData(size_t n, int d) -> std::vector<std::vector<float>> {
  std::vector<std::vector<float>> data;
  data.reserve(n);
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(0.0f, 1.0f);
  for (size_t i = 0; i < n; ++i) {
    std::vector<float> vec(d);
    for (int j = 0; j < d; ++j) {
      vec[j] = dist(rng);
    }
    data.push_back(vec);
  }
  return data;
}

struct MetricPoint {
  std::string scenario;
  std::string label;
  double elapsed_ms;
  double qps;
  double avg_lat;
  double p50;
  double p99;
  double p999;
  uint64_t stalls;
  uint64_t wal_writes;
  uint64_t compaction_writes;
  uint64_t cache_misses;
  uint64_t flush_bytes;
};

// Helper to calculate metrics
MetricPoint CalculateMetrics(const std::string &scenario,
                             const std::string &label, size_t completed,
                             double elapsed_ms, std::vector<double> &latencies,
                             std::shared_ptr<rocksdb::Statistics> stats) {

  double avg_lat = 0;
  double p50 = 0;
  double p99 = 0;
  double p999 = 0;

  if (!latencies.empty()) {
    std::sort(latencies.begin(), latencies.end());
    avg_lat = std::accumulate(latencies.begin(), latencies.end(), 0.0) /
              latencies.size();
    p50 = latencies[static_cast<size_t>(latencies.size() * 0.50)];
    p99 = latencies[static_cast<size_t>(latencies.size() * 0.99)];
    p999 = latencies[static_cast<size_t>(latencies.size() * 0.999)];
  }

  uint64_t stalls = stats->getTickerCount(rocksdb::STALL_MICROS);
  uint64_t wal_writes = stats->getTickerCount(rocksdb::WAL_FILE_BYTES);
  uint64_t compaction_writes =
      stats->getTickerCount(rocksdb::COMPACT_WRITE_BYTES);
  uint64_t cache_misses = stats->getTickerCount(rocksdb::BLOCK_CACHE_MISS);
  uint64_t flush_bytes = stats->getTickerCount(rocksdb::FLUSH_WRITE_BYTES);

  return MetricPoint{scenario,
                     label,
                     elapsed_ms,
                     (completed * 1000.0 / elapsed_ms),
                     avg_lat,
                     p50,
                     p99,
                     p999,
                     stalls,
                     wal_writes,
                     compaction_writes,
                     cache_misses,
                     flush_bytes};
}

void PrintMetrics(const MetricPoint &m, size_t completed, size_t total) {
  std::cout << "\n[Progress: " << m.label << " (" << completed << "/" << total
            << ")]\n";
  std::cout << "-> Time: " << m.elapsed_ms << " ms\n";
  std::cout << "-> QPS:  " << m.qps << "\n";
  std::cout << std::fixed << std::setprecision(2);
  std::cout << "-> Latency (us): Avg=" << m.avg_lat << ", p50=" << m.p50
            << ", p99=" << m.p99 << ", p99.9=" << m.p999 << "\n";

  std::cout << "-> RocksDB Stats:\n";
  std::cout << "   Stall Duration (us): " << m.stalls << "\n";
  std::cout << "   WAL Written (bytes): " << m.wal_writes << "\n";
  std::cout << "   Compaction (bytes):  " << m.compaction_writes << "\n";
  std::cout << "   Cache Misses:        " << m.cache_misses << "\n";
  std::cout << "   Flush (bytes):       " << m.flush_bytes << "\n";
  std::cout << "--------------------------------------" << std::endl;

  // JSON Output for plotting
  std::cout << "JSON_METRIC: {";
  std::cout << "\"scenario\": \"" << m.scenario << "\", ";
  std::cout << "\"label\": \"" << m.label << "\", ";
  std::cout << "\"elapsed_ms\": " << m.elapsed_ms << ", ";
  std::cout << "\"qps\": " << m.qps << ", ";
  std::cout << "\"avg_lat\": " << m.avg_lat << ", ";
  std::cout << "\"p99\": " << m.p99 << ", ";
  std::cout << "\"stalls\": " << m.stalls << ", ";
  std::cout << "\"wal_writes\": " << m.wal_writes << ", ";
  std::cout << "\"compaction\": " << m.compaction_writes << ", ";
  std::cout << "\"cache_misses\": " << m.cache_misses << ", ";
  std::cout << "\"flush_bytes\": " << m.flush_bytes;
  std::cout << "}" << std::endl;
}

std::vector<MetricPoint> RunTest(const std::string &scenario_name,
                                 bool use_batch, bool disable_wal,
                                 int num_threads,
                                 const std::vector<std::vector<float>> &dataset,
                                 int M, int ef_construction) {
  auto stats = rocksdb::CreateDBStatistics();
  auto ctx = InitDB(stats);
  int dimension = dataset[0].size();

  // Set write options if DataStore supports it
  if (auto *rds =
          dynamic_cast<lsmann::RocksDbDataStore *>(ctx->datastore().get())) {
    rocksdb::WriteOptions opts;
    opts.disableWAL = disable_wal;
    rds->SetWriteOptions(opts);
  }

  HnswOptions options;
  options.M = M;
  options.ef_construction = ef_construction;
  options.use_batch = use_batch;

  std::cout << "Starting " << (use_batch ? "BATCH" : "SEQUENTIAL")
            << " Insert Benchmark (Threads=" << num_threads << ")..."
            << std::endl;
  std::cout << "Config: N=" << dataset.size() << ", D=" << dimension
            << ", M=" << M << ", ef=" << ef_construction << "\n";

  HnswIndex index(options, ctx->datastore(), std::make_shared<LshSampler>());

  std::vector<double> latencies_us;
  latencies_us.reserve(dataset.size());
  std::vector<MetricPoint> results;

  auto start_total = std::chrono::high_resolution_clock::now();

  size_t total = dataset.size();
  size_t step = std::max((size_t)1, total / 10);
  // size_t p_count = 0; // Removed duplicate

  std::atomic<size_t> p_count{0};
  std::mutex lat_mutex;

  auto worker = [&](size_t start_idx, size_t end_idx) {
    std::vector<double> local_latencies;
    local_latencies.reserve(1024); // Buffer size

    for (size_t i = start_idx; i < end_idx; ++i) {
      auto t1 = std::chrono::high_resolution_clock::now();
      auto res = index.Insert(i, dataset[i]);
      auto t2 = std::chrono::high_resolution_clock::now();

      if (!res) {
        std::cerr << "Insert failed! Error: " << res.error().message << "\n";
        exit(1);
      }
      double lat = std::chrono::duration<double, std::micro>(t2 - t1).count();
      local_latencies.push_back(lat);

      // Periodically merge latencies to global vector
      if (local_latencies.size() >= 1024) {
        std::lock_guard<std::mutex> lock(lat_mutex);
        latencies_us.insert(latencies_us.end(), local_latencies.begin(),
                            local_latencies.end());
        local_latencies.clear();
      }

      size_t c = p_count.fetch_add(1, std::memory_order_relaxed) + 1;
      if (c % step == 0) {
        auto now = std::chrono::high_resolution_clock::now();
        double current_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(now -
                                                                  start_total)
                .count();

        // Snapshot latencies for reporting
        std::vector<double> snapshot_lat;
        {
          std::lock_guard<std::mutex> lock(lat_mutex);
          snapshot_lat = latencies_us;
          // Also include current local latencies to be more accurate
          snapshot_lat.insert(snapshot_lat.end(), local_latencies.begin(),
                              local_latencies.end());
        }

        std::string label = std::to_string(c * 100 / total) + "%";
        auto m = CalculateMetrics(scenario_name, label, c, current_ms,
                                  snapshot_lat, stats);
        PrintMetrics(m, c, total);
      }
    }

    // Final merge
    std::lock_guard<std::mutex> lock(lat_mutex);
    latencies_us.insert(latencies_us.end(), local_latencies.begin(),
                        local_latencies.end());
  };

  std::vector<std::thread> threads;
  size_t chunk_size = total / num_threads;
  for (int i = 0; i < num_threads; ++i) {
    size_t start = i * chunk_size;
    size_t end = (i == num_threads - 1) ? total : start + chunk_size;
    threads.emplace_back(worker, start, end);
  }

  for (auto &t : threads) {
    t.join();
  }
  std::cout << "\n"; // Newline after progress
  std::cout << " Done!\n";

  auto end_total = std::chrono::high_resolution_clock::now();
  auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        end_total - start_total)
                        .count();

  // Ensure final metrics are captured
  auto m = CalculateMetrics(scenario_name, "Finish", total, elapsed_ms,
                            latencies_us, stats);
  results.push_back(m);
  PrintMetrics(m, total, total);

  return results;
}

void PrintComparison(const std::vector<MetricPoint> &results) {
  std::cout << "\n\n================ CHECKPOINT COMPARISON ================\n";

  auto print_row = [](const std::string &title,
                      const std::vector<MetricPoint> &pts,
                      auto value_extractor) {
    std::cout << "\n" << title << "\n";
    const int w = 18;
    std::cout << std::left << std::setw(w) << "Scenario";
    for (const auto &m : pts) {
      std::cout << std::setw(12) << value_extractor(m);
    }
    std::cout << "\n";
  };

  // Headers
  const int w = 18;
  std::cout << std::left << std::setw(w) << "Metric";
  for (const auto &m : results) {
    std::cout << std::setw(12) << m.label;
  }
  std::cout << "\n";

  std::cout << std::fixed << std::setprecision(0);
  print_row("Time (ms)", results,
            [](const MetricPoint &m) { return m.elapsed_ms; });

  std::cout << std::fixed << std::setprecision(1);
  print_row("QPS", results, [](const MetricPoint &m) { return m.qps; });

  std::cout << std::fixed << std::setprecision(1);
  print_row("Latency Avg(us)", results,
            [](const MetricPoint &m) { return m.avg_lat; });
  print_row("Latency p99(us)", results,
            [](const MetricPoint &m) { return m.p99; });

  std::cout << std::fixed << std::setprecision(0);
  print_row("Stalls (us)", results,
            [](const MetricPoint &m) { return m.stalls; });
}

void PrintUsage() {
  std::cout << "Usage:\n"
            << "  ./benchmark_batching --random <count> <dimension> [M] "
               "[ef_construction]\n"
            << "  ./benchmark_batching --file <fvecs_path> [max_elements] [M] "
               "[ef_construction]\n";
}

int main(int argc, char **argv) {
  if (argc < 2) {
    PrintUsage();
    return 1;
  }

  std::string mode = argv[1];
  std::vector<std::vector<float>> dataset;
  int M = 16;
  int ef_construction = 100;

  if (mode == "--random") {
    if (argc < 4) {
      std::cout << "Error: --random requires count and dimension\n";
      PrintUsage();
      return 1;
    }
    int count = std::stoi(argv[2]);
    int dim = std::stoi(argv[3]);
    if (argc > 4)
      M = std::stoi(argv[4]);
    if (argc > 5)
      ef_construction = std::stoi(argv[5]);

    dataset = GenerateData(count, dim);

  } else if (mode == "--file") {
    if (argc < 3) {
      std::cout << "Error: --file requires fvecs path\n";
      PrintUsage();
      return 1;
    }
    std::string path = argv[2];
    size_t max_elements = 0;
    if (argc > 3)
      max_elements = std::stoull(argv[3]);
    if (argc > 4)
      M = std::stoi(argv[4]);
    if (argc > 5)
      ef_construction = std::stoi(argv[5]);

    dataset = ReadFvecs(path, max_elements);
    if (dataset.empty())
      return 1;

  } else {
    PrintUsage();
    return 1;
  }

  // Assuming `data_store` is a global or static variable, or accessible here.
  // If not, this code snippet would require `data_store` to be passed around
  // or initialized differently. For the purpose of this edit, we assume it's
  // accessible as per the provided snippet.
  std::shared_ptr<lsmann::DataStore> data_store =
      nullptr; // Placeholder if not globally defined

  std::vector<MetricPoint> all_results;

  // 1. Seq 1T
  {
    auto res = RunTest("Seq-1T", false, false, 1, dataset, M, ef_construction);
    res.back().label = "Seq-1T";
    all_results.push_back(res.back());
  }
  // 2. Batch 1T (Disable WAL for performance)
  {
    auto res = RunTest("Batch-1T", true, false, 1, dataset, M, ef_construction);
    res.back().label = "Batch-1T";
    all_results.push_back(res.back());
  }
  // 3. Seq 4T
  {
    auto res = RunTest("Seq-4T", false, false, 4, dataset, M, ef_construction);
    res.back().label = "Seq-4T";
    all_results.push_back(res.back());
  }
  // 4. Batch 4T (Disable WAL)
  {
    auto res = RunTest("Batch-4T", true, false, 4, dataset, M, ef_construction);
    res.back().label = "Batch-4T";
    all_results.push_back(res.back());
  }

  PrintComparison(all_results);

  CleanDB();
  return 0;
}
