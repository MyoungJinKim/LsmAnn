#include <filesystem>
#include <gtest/gtest.h>
#include <vector>

#include "hnsw_index.h"
#include "lsh_sampler.h"
#include "rocksdb_context.h"
#include "rocksdb_data_store.h"

namespace lsmann {

class PersistenceTest : public ::testing::Test {
protected:
  std::string test_dir_ = "test_persistence_data";
  std::string index_file_ = "test_persistence_data/hnsw.index";

  void SetUp() override { std::filesystem::create_directory(test_dir_); }

  void TearDown() override { std::filesystem::remove_all(test_dir_); }
};

TEST_F(PersistenceTest, SaveAndLoad) {
  HnswOptions options;
  options.M = 16;
  options.ef_construction = 100;

  std::string db_path = test_dir_ + "/rocksdb";

  // Shared Helper to open/create store
  auto open_store = [&](std::string path) -> std::shared_ptr<DataStore> {
    rocksdb::Options rocks_options;
    rocks_options.create_if_missing = true;
    rocks_options.create_missing_column_families = true;
    auto ctx_res = RocksDbContext::Open(rocks_options, path);
    if (!ctx_res)
      throw std::runtime_error(ctx_res.error().message);
    return (*ctx_res)->datastore();
  };

  // 1. Build Index
  {
    auto store = open_store(db_path);
    auto sampler = std::make_shared<LshSampler>();
    HnswIndex index(options, store, sampler);
    for (int i = 0; i < 100; ++i) {
      Point p(4, static_cast<float>(i)); // 4D point
      ASSERT_TRUE(index.Insert(p).has_value());
    }
    // Save
    ASSERT_TRUE(index.Save(index_file_).has_value());
  }

  // 2. Load Index
  {
    auto store = open_store(db_path);
    auto sampler = std::make_shared<LshSampler>();
    HnswIndex index(options, store, sampler);
    ASSERT_TRUE(index.Load(index_file_).has_value());

    // Verify properties
    EXPECT_EQ(index.Size(), 100);

    // Verify LSH Persistence
    Point p0(4, 0.0f); // Point used for ID 0
    HashCode h0 = sampler->ComputeHash(p0);
    // Because seed is persisted, ComputeHash should yield the same value as
    // insertion time And LoadNodeHash should have populated the map. We check
    // this by calling ComputeCollisionsOfNode with the same hash. If it's in
    // the map, collision count should be hash_bits (64).
    int collisions = sampler->ComputeCollisionsOfNode(0, h0);
    EXPECT_EQ(collisions, 64)
        << "LSH Hash should be recovered and match exactly";

    // Verify Graph Structure (Search)
    auto res = index.Search(p0, 1, 10);
    ASSERT_TRUE(res.has_value());
    EXPECT_EQ((*res)[0].node_id, 0);

    // Search for existing point
    Point query(4, 50.0f);
    auto res_orig = index.Search(query, 1, 100);
    ASSERT_TRUE(res_orig.has_value());
    ASSERT_EQ(res_orig->size(), 1);
    EXPECT_EQ((*res_orig)[0].node_id, 50);
  }
}

} // namespace lsmann
