#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <random>
#include <vector>

#include <rocksdb/db.h>
#include <rocksdb/perf_context.h>
#include <rocksdb/statistics.h>
#include <rocksdb/table.h>

#include "hnsw_index.h"
#include "hnsw_options.h"
#include "lsh_sampler.h"
#include "reorder_engine.h"
#include "rocksdb_context.h"
#include "rocksdb_data_store.h"

// If rocksdb_coding.h is available in include path
#include "rocksdb_coding.h"

using namespace lsmann;

// Local helper to ensure we can encode keys even if library access is
// restricted
std::string EncodeKeyLocal(NodeId id) {
  std::string dst;
  dst.resize(sizeof(NodeId));
  uint64_t v = __builtin_bswap64(id); // Big Endian
  std::memcpy(dst.data(), &v, sizeof(uint64_t));
  return dst;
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

// --- Zipfian Distribution Generator ---
// Adapted from YCSB
class ZipfianGenerator {
public:
  ZipfianGenerator(int items, double zipfian_constant = 0.99)
      : items_(items), base_(0), zipfian_constant_(zipfian_constant),
        alpha_(1.0 / (1.0 - zipfian_constant_)), zetan_(0), eta_(0), theta_(0),
        countforzeta_(items) {
    zetan_ = Zeta(countforzeta_, zipfian_constant_);
    theta_ = zipfian_constant_;
    eta_ = (1 - std::pow(2.0 / items, 1 - theta_)) /
           (1 - Zeta(2, theta_) / zetan_);

    std::random_device rd;
    generator_.seed(rd());
    distribution_ = std::uniform_real_distribution<double>(0.0, 1.0);
  }

  int Next() {
    double u = distribution_(generator_);
    double uz = u * zetan_;

    if (uz < 1.0) {
      return base_;
    }

    if (uz < 1.0 + std::pow(0.5, theta_)) {
      return base_ + 1;
    }

    return base_ + (int)((items_)*std::pow(eta_ * u - eta_ + 1, alpha_));
  }

private:
  double Zeta(long n, double theta) {
    double sum = 0;
    for (long i = 0; i < n; i++) {
      sum += 1 / std::pow(i + 1, theta);
    }
    return sum;
  }

  int items_;
  int base_;
  double zipfian_constant_;
  double alpha_;
  double zetan_;
  double eta_;
  double theta_;
  int countforzeta_;
  std::mt19937 generator_;
  std::uniform_real_distribution<double> distribution_;
};

std::vector<Point> GenerateZipfianQueries(std::shared_ptr<DataStore> data_store,
                                          int count, size_t num_nodes) {
  std::cout << "Generating " << count << " Zipfian queries over " << num_nodes
            << " items..." << std::endl;
  std::vector<Point> queries;
  queries.reserve(count);
  ZipfianGenerator zipf(num_nodes);

  for (int i = 0; i < count; ++i) {
    NodeId id = zipf.Next() + 1; // 1-based IDs usually
    if (id > num_nodes)
      id = num_nodes;
    if (id < 1)
      id = 1;

    Point p;
    data_store->GetPoint(id, p);
    if (!p.empty()) {
      queries.push_back(p);
    } else {
      queries.push_back(Point(128, 0.1)); // dummy
    }
  }

  size_t valid_count = 0;
  for (const auto &q : queries) {
    if (q.size() > 0 && q[0] != 0.1f)
      valid_count++; // approximate check
  }
  std::cout << "Generated " << queries.size()
            << " queries. Valid points found: " << valid_count
            << " (if low, DB read failed)" << std::endl;

  return queries;
}

void RunTraining(HnswIndex &index, const std::vector<Point> &queries) {
  std::cout << "Running training with " << queries.size() << " queries..."
            << std::endl;
  int i = 0;
  for (const auto &q : queries) {
    index.Search(q, 10);
    if (++i % 10000 == 0)
      std::cout << "Processed " << i << " queries" << std::endl;
  }
}

void MigrateToOptimizedDB(std::shared_ptr<DataStore> data_store,
                          const std::string &dest_path,
                          const ReorderEngine &reorder_engine) {
  std::filesystem::remove_all(dest_path);

  rocksdb::DB *dest_db;
  rocksdb::Options options;
  options.create_if_missing = true;
  options.error_if_exists = true;
  auto s = rocksdb::DB::Open(options, dest_path, &dest_db);
  if (!s.ok()) {
    std::cerr << "Failed to open dest DB: " << s.ToString() << std::endl;
    return;
  }

  std::cout << "[migration] Reading from source and writing to Optimized..."
            << std::endl;

  rocksdb::WriteOptions write_options;
  write_options.disableWAL = true;

  int count = 0;
  LOG_IF_ERROR(data_store->IteratePoints([&](NodeId id, const Point &point) {
    // We assume point encoding logic is same or we can get raw value if needed.
    // Here we re-encode, assuming EncodePoint is available or equivalent.
    // If not available, we might need EncodePointLocal.
    // rocksdb_coding.h is included, assuming it links correctly.
    std::string value = EncodePoint(point);

    std::string key;
    if (reorder_engine.GetNewKey(id, key)) {
      // Hot Key: "Hot_..."
    } else {
      // Cold Key: Binary
      key = EncodeKeyLocal(id);
    }

    dest_db->Put(write_options, key, value);

    if (++count % 10000 == 0)
      std::cout << "Migrated " << count << " records..." << std::endl;
  }));

  std::cout << "[Migration] Total migrated records: " << count << std::endl;
  std::cout << "[Migration] Forcing Compaction..." << std::endl;
  rocksdb::FlushOptions flush_options;
  flush_options.wait = true;
  dest_db->Flush(flush_options);
  dest_db->CompactRange(rocksdb::CompactRangeOptions(), nullptr, nullptr);
  delete dest_db;
  std::cout << "[Migration] Done." << std::endl;
}

void MeasureIoPerformance(const std::string &db_path,
                          const std::vector<NodeId> &query_nodes,
                          const ReorderEngine *reorder_engine = nullptr) {

  rocksdb::DB *db;
  rocksdb::Options options;
  options.table_factory.reset(rocksdb::NewBlockBasedTableFactory());
  rocksdb::BlockBasedTableOptions table_options;
  table_options.no_block_cache = true;
  options.table_factory.reset(
      rocksdb::NewBlockBasedTableFactory(table_options));

  rocksdb::Status s = rocksdb::DB::Open(options, db_path, &db);
  if (!s.ok()) {
    std::cerr << "Failed to open DB for measurement: " << s.ToString()
              << std::endl;
    return;
  }

  rocksdb::SetPerfLevel(rocksdb::PerfLevel::kEnableCount);
  rocksdb::get_perf_context()->Reset();

  long total_block_reads = 0;
  long total_hits = 0;
  rocksdb::ReadOptions ro;
  ro.fill_cache = false;
  std::string val;

  for (NodeId start_node : query_nodes) {
    std::string key;
    if (reorder_engine && reorder_engine->GetNewKey(start_node, key)) {
      // Hot Key
    } else {
      key = EncodeKeyLocal(start_node);
    }
    rocksdb::Status s = db->Get(ro, key, &val);
    if (s.ok()) {
      total_hits++;
    }
  }

  total_block_reads = rocksdb::get_perf_context()->block_read_count;
  std::cout << "DB [" << db_path << "] Total Block Reads: " << total_block_reads
            << " for " << query_nodes.size()
            << " node lookups. (Found: " << total_hits << "/"
            << query_nodes.size() << ")" << std::endl;

  delete db;
}

int main(int argc, char **argv) {
  if (argc < 3) {
    std::cerr << "Usage: " << argv[0]
              << " <db_path> <num_samples> [window_size] [gamma]" << std::endl;
    return 1;
  }

  std::string db_path = argv[1];
  int num_samples = std::stoi(argv[2]);
  int window_size = 8;
  if (argc >= 4) {
    window_size = std::stoi(argv[3]);
  }
  double gamma = 1.0;
  if (argc >= 5) {
    gamma = std::stod(argv[4]);
  }

  // Declare test_nodes outside the scope so it can be used for baseline
  // measurement
  std::vector<NodeId> test_nodes;

  {
    auto stats = rocksdb::CreateDBStatistics();
    auto ctx = InitDB(db_path, stats);

    std::cout << "Checking DB stats..." << std::endl;
    std::string val;
    if (ctx->db()->GetProperty(ctx->handles()[1], "rocksdb.estimate-num-keys",
                               &val)) {
      std::cout << "Nodes CF Estimate Keys: " << val << std::endl;
    }
    if (ctx->db()->GetProperty(ctx->handles()[0], "rocksdb.estimate-num-keys",
                               &val)) {
      std::cout << "Default CF Estimate Keys: " << val << std::endl;
    }

    auto sampler = std::make_shared<LshSampler>();

    // Enable sampling
    HnswOptions opts;
    opts.use_sampling = true;
    opts.sampling_threshold = 0; // Sample everything for training

    HnswIndex index(opts, ctx->datastore(), sampler);
    std::filesystem::path db_path_fs(db_path);
    std::string index_path = (db_path_fs / "hnsw.index").string();

    std::cout << "Loading Index from " << index_path << std::endl;
    auto load_res = index.Load(index_path);
    if (!load_res) {
      std::cerr << "Failed to load index: " << load_res.error().message << "\n";
      exit(1);
    }

    size_t N = index.Size();
    auto training_queries =
        GenerateZipfianQueries(ctx->datastore(), num_samples, N);

    std::cout << "--- Step 1: Training (Sampling Access) ---" << std::endl;
    RunTraining(index, training_queries);

    // Measure Structure Score immediately while ranks are set

    ZipfianGenerator test_gen(N);
    auto num_tests = num_samples / 10;
    for (int i = 0; i < num_tests; ++i)
      test_nodes.push_back(test_gen.Next() + 1);

    {
      ReorderEngine reorder_engine(ctx->datastore(), sampler);
      reorder_engine.BuildReverseGraph();
      std::cout
          << "--- Step 2: Analyzing & reordering based on Structure Score ---"
          << std::endl;

      auto hot_nodes = sampler->GetActiveNodes();
      std::cout << "Identified " << hot_nodes.size() << " active nodes."
                << std::endl;

      auto perm = reorder_engine.ComputePermutation(
          hot_nodes, window_size, [&](NodeId u, NodeId v) {
            return reorder_engine.GetStructureScore(u, v, gamma);
          });

      for (size_t i = 0; i < perm.size(); ++i) {
        reorder_engine.SetRank(perm[i], i + 1);
      }

      std::cout
          << "--- Step 3: Creating Optimized DB based on Structure Score ---"
          << std::endl;
      std::string structure_db_path = db_path + "_structure";
      MigrateToOptimizedDB(ctx->datastore(), structure_db_path, reorder_engine);

      std::cout << ">> Measuring Optimized by Structure Score DB...\n";
      MeasureIoPerformance(structure_db_path, test_nodes, &reorder_engine);

      reorder_engine.ClearRank();
    }

    {
      ReorderEngine reorder_engine(ctx->datastore(), sampler);
      reorder_engine.BuildHeatMapIndex();

      std::cout
          << "--- Step 4: Analyzing & reordering based on Heat Map Score ---"
          << std::endl;

      auto hot_nodes = sampler->GetActiveNodes();
      std::cout << "Identified " << hot_nodes.size() << " active nodes."
                << std::endl;

      auto perm = reorder_engine.ComputePermutation(
          hot_nodes, window_size, [&](NodeId u, NodeId v) {
            return reorder_engine.GetHeatMapScore(u, v, gamma);
          });

      for (size_t i = 0; i < perm.size(); ++i) {
        reorder_engine.SetRank(perm[i], i + 1);
      }

      std::cout
          << "--- Step 5: Creating Optimized DB based on HeatMap Score ---"
          << std::endl;
      std::string heatmap_db_path = db_path + "_heatmap";
      MigrateToOptimizedDB(ctx->datastore(), heatmap_db_path, reorder_engine);

      std::cout << ">> Measuring Optimized by HeatMap Score DB...\n";
      MeasureIoPerformance(heatmap_db_path, test_nodes, &reorder_engine);
    }
  } // Scope ends: ctx, index, sampler destroyed. DB Lock released.

  std::cout << "--- Step 6: Measuring IO performance ---" << std::endl;
  std::cout << ">> Measuring source DB (Baseline)...\n";
  MeasureIoPerformance(db_path, test_nodes, nullptr);

  return 0;
}