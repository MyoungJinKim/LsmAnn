
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <thread>
#include <vector>

#include "hnsw_index.h"
#include "lsh_sampler.h"
#include "rocksdb_context.h"
#include "rocksdb_data_store.h"
#include <random>
#include <rocksdb/options.h>

using namespace lsmann;

// Simple argument parser
struct Config {
  std::string fvecs_path;
  std::string db_path = "/tmp/hnsw_offline_build";
  int M = 16;
  int ef_construction = 100;
  int num_threads = 4;
  size_t max_elements = 0;
  bool use_random = false;
  int random_count = 0;
  int random_dim = 0;
};

void PrintUsage() {
  std::cout << "Usage: ./build_hnsw_graph [options]\n"
            << "Options:\n"
            << "  --file <path>     (read vectors from fvecs file)\n"
            << "  --limit <n>       (limit number of vectors, 0 for all, "
               "default: 0)\n"
            << "  --random <d> <n>  (generate n random vectors of dim d)\n"
            << "  --db <path>       (default: /tmp/hnsw_offline_build)\n"
            << "  --M <int>         (default: 16)\n"
            << "  --ef <int>        (default: 100)\n"
            << "  --threads <int>   (default: 4)\n";
}

Config ParseArgs(int argc, char **argv) {
  Config config;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--file" && i + 1 < argc) {
      config.fvecs_path = argv[++i];
    } else if (arg == "--limit" && i + 1 < argc) {
      config.max_elements = std::stoull(argv[++i]);
    } else if (arg == "--db" && i + 1 < argc) {
      config.db_path = argv[++i];
    } else if (arg == "--M" && i + 1 < argc) {
      config.M = std::stoi(argv[++i]);
    } else if (arg == "--ef" && i + 1 < argc) {
      config.ef_construction = std::stoi(argv[++i]);
    } else if (arg == "--threads" && i + 1 < argc) {
      config.num_threads = std::stoi(argv[++i]);
    } else if (arg == "--random" && i + 2 < argc) {
      config.use_random = true;
      config.random_dim = std::stoi(argv[++i]);
      config.random_count = std::stoi(argv[++i]);
      config.max_elements = config.random_count;
    }
  }
  return config;
}

std::vector<std::vector<float>> ReadFvecs(const std::string &filename,
                                          size_t max_elements) {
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

// Generate Random Data
std::vector<std::vector<float>> GenerateData(size_t n, int d) {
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

std::shared_ptr<RocksDbContext> InitDB(const std::string &path) {
  // Clean existing DB
  if (std::filesystem::exists(path)) {
    std::filesystem::remove_all(path);
  }

  rocksdb::Options options;
  options.create_if_missing = true;
  options.create_missing_column_families = true;

  // Optimize for Bulk Loading
  options.write_buffer_size = 64 * 1024 * 1024; // 64MB Memtable
  options.max_write_buffer_number = 4;
  options.target_file_size_base = 64 * 1024 * 1024;
  options.min_write_buffer_number_to_merge = 2;
  options.level0_file_num_compaction_trigger = 8;
  options.level0_slowdown_writes_trigger = 16;
  options.level0_stop_writes_trigger = 24;

  // Compression? ZSTD is often good compromise. Snappy is fast.
  options.compression = rocksdb::kNoCompression; // Fastest for build

  auto res = RocksDbContext::Open(options, path);
  if (!res) {
    std::cerr << "DB Open Failed: " << res.error().message << std::endl;
    exit(1);
  }
  return *res;
}

int main(int argc, char **argv) {
  Config config = ParseArgs(argc, argv);
  std::vector<std::vector<float>> dataset;
  if (config.use_random) {
    dataset = GenerateData(config.random_count, config.random_dim);
    // If -N is specified with random, we can either ignore it or crop it.
    // Usually --random N D implies N is the count. -N might be redundant or
    // override. Let's assume --random defines the count.
    if (config.max_elements > 0 && config.max_elements < dataset.size()) {
      dataset.resize(config.max_elements);
    }
  } else if (!config.fvecs_path.empty()) {
    dataset = ReadFvecs(config.fvecs_path, config.max_elements);
  } else {
    PrintUsage();
    return 1;
  }

  if (dataset.empty()) {
    std::cerr << "No data loaded.\n";
    return 1;
  }

  auto ctx = InitDB(config.db_path);

  // Configure disableWAL for maximum throughput
  if (auto *rds = dynamic_cast<RocksDbDataStore *>(ctx->datastore().get())) {
    rocksdb::WriteOptions wopts;
    wopts.disableWAL = true;
    rds->SetWriteOptions(wopts);
    std::cout << "-> Configured RocksDB with disableWAL=true\n";
  }

  HnswOptions options;
  options.M = config.M;
  options.ef_construction = config.ef_construction;
  options.use_batch = true; // Always use batch for offline build

  std::cout << "Starting Offline Builder...\n"
            << "  Threads: " << config.num_threads << "\n"
            << "  DB Path: " << config.db_path << "\n";

  HnswIndex index(options, ctx->datastore(), std::make_shared<LshSampler>());

  auto start_time = std::chrono::high_resolution_clock::now();

  // Parallel Insert Logic
  size_t total = dataset.size();
  std::atomic<size_t> completed{0};
  std::vector<std::thread> threads;

  auto worker = [&](size_t start, size_t end) {
    for (size_t i = start; i < end; ++i) {
      auto result = index.Insert(i, dataset[i]);
      if (!result) {
        std::cerr << "Insert failed: " << result.error().message << "\n";
        exit(1);
      }
      size_t c = completed.fetch_add(1, std::memory_order_relaxed) + 1;
      if (c % 1000 == 0) {
        std::cout << "\rProgress: " << c << "/" << total << " ("
                  << (c * 100 / total) << "%)" << std::flush;
      }
    }
  };

  size_t chunk_size = total / config.num_threads;
  for (int i = 0; i < config.num_threads; ++i) {
    size_t start = i * chunk_size;
    size_t end = (i == config.num_threads - 1) ? total : start + chunk_size;
    threads.emplace_back(worker, start, end);
  }

  for (auto &t : threads)
    t.join();

  auto end_time = std::chrono::high_resolution_clock::now();
  auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        end_time - start_time)
                        .count();

  std::cout << "\nBuild Complete!\n";
  std::cout << "-> Time: " << elapsed_ms << " ms\n";
  std::cout << "-> Throughput: " << (total * 1000.0 / elapsed_ms)
            << " vectors/sec\n";

  std::string index_path =
      (std::filesystem::path(config.db_path) / "hnsw.index").string();
  std::cout << "Saving index to " << index_path << "..." << std::endl;
  auto save_res = index.Save(index_path);
  if (!save_res) {
    std::cerr << "Save failed: " << save_res.error().message << "\n";
    return 1;
  }

  // Explicitly flush to ensure data persistence, especially if disableWAL is
  // used.
  std::cout << "Flushing DB..." << std::endl;
  rocksdb::FlushOptions flush_options;
  flush_options.wait = true;
  ctx->db()->Flush(flush_options);

  // Optional: CompactRange for better read performance
  // ctx->db()->CompactRange(rocksdb::CompactRangeOptions(), nullptr, nullptr);

  return 0;
}
