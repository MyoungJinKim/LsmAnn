#include <filesystem>
#include <iostream>
#include <memory>
#include <string>

#include "hnsw_debugger.h"
#include "hnsw_index.h"
#include "lsh_sampler.h"
#include "rocksdb_context.h"
#include <rocksdb/options.h>

using namespace lsmann;

void PrintUsage() {
  std::cout << "Usage: ./print_hnsw_graph --db <db_path> [sample_size]\n";
}

int main(int argc, char **argv) {
  if (argc < 3) {
    PrintUsage();
    return 1;
  }

  std::string db_path;
  int sample_size = 100; // Default sample size for recall test

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--db" && i + 1 < argc) {
      db_path = argv[++i];
    } else if (i == argc - 1 && arg.find("--") == std::string::npos) {
      // Assume last arg is sample size if not --flag
      try {
        sample_size = std::stoi(arg);
      } catch (...) {
      }
    }
  }

  if (db_path.empty()) {
    std::cerr << "Error: --db <path> is required.\n";
    PrintUsage();
    return 1;
  }

  // Open RocksDB
  rocksdb::Options options;
  // We open in RW mode as usual, though we treat it as RO for inspection
  auto ctx_res = RocksDbContext::Open(options, db_path);
  if (!ctx_res) {
    std::cerr << "Failed to open DB: " << ctx_res.error().message << "\n";
    return 1;
  }
  auto ctx = *ctx_res;

  // Setup HNSW Index
  // We don't know the exact options used during build, but for inspection:
  // - M, ef_construction are irrelevant for loading the structure (metadata has
  // max_level)
  // - LshSampler needs to be initialized if we want to support sampling
  // features or if Load expects it.

  HnswOptions opts;
  // We can try to guess or just use defaults. The graph structure is loaded
  // from file/DB.

  auto sampler = std::make_shared<LshSampler>();
  HnswIndex index(opts, ctx->datastore(), sampler);

  // Load the index
  std::filesystem::path path(db_path);
  std::string index_path = (path / "hnsw.index").string();

  std::cout << "Loading index from " << index_path << "...\n";
  auto load_res = index.Load(index_path);
  if (!load_res) {
    std::cerr << "Failed to load index: " << load_res.error().message << "\n";
    return 1;
  }

  std::cout << "Index loaded successfully.\n";

  // Run Debugger
  HnswDebugger debugger(index);
  debugger.RunHealthCheck(sample_size);

  return 0;
}
