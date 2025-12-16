#include <gtest/gtest.h>
#include <iostream>
#include <random>
#include <thread>
#include <vector>

#include "hnsw_index.h"
#include "lsh_sampler.h"
#include "memory_data_store.h"

namespace lsmann {

class HnswIndexTest : public ::testing::Test {
protected:
  void SetUp() override {
    // Default options
    options_.M = 16;
    options_.ef_construction = 200;
  }

  HnswOptions options_;

  // Helper to generate a random point
  Point GenerateRandomPoint(int dim, int seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    Point p(dim);
    for (int i = 0; i < dim; ++i) {
      p[i] = dist(rng);
    }
    return p;
  }
};

// 1. Initialization & Empty Graph
TEST_F(HnswIndexTest, EmptyGraphSearch) {
  auto store = std::make_shared<MemoryDataStore>();
  auto sampler = std::make_shared<LshSampler>();
  HnswIndex index(options_, store, sampler);
  Point query = {1.0, 2.0, 3.0}; // 3D point

  // Search on empty index
  auto result = index.Search(query, 10, 100);
  ASSERT_TRUE(result.has_value());
  EXPECT_TRUE(result->empty());
}

// 2. Single Point Insertion
TEST_F(HnswIndexTest, SinglePointInsertAndSearch) {
  auto store = std::make_shared<MemoryDataStore>();
  auto sampler = std::make_shared<LshSampler>();
  HnswIndex index(options_, store, sampler);
  Point p1 = {1.0, 0.0, 0.0};

  auto id_res = index.Insert(p1);
  ASSERT_TRUE(id_res.has_value());
  NodeId id = *id_res;

  // Search exact point
  auto search_res = index.Search(p1, 1, 100);
  ASSERT_TRUE(search_res.has_value());
  ASSERT_EQ(search_res->size(), 1);
  EXPECT_EQ((*search_res)[0].node_id, id);
  EXPECT_NEAR((*search_res)[0].dist, 0.0f, 1e-5f);
}

// 3. Dimensionality Consistency
TEST_F(HnswIndexTest, DimensionalityCheck) {
  auto store = std::make_shared<MemoryDataStore>();
  auto sampler = std::make_shared<LshSampler>();
  HnswIndex index(options_, store, sampler);
  Point p2d = {1.0, 2.0};
  Point p3d = {1.0, 2.0, 3.0};

  // First insert sets dimension to 2
  ASSERT_TRUE(index.Insert(p2d).has_value());

  auto res = index.Insert(p3d);
  ASSERT_FALSE(res.has_value());
  ASSERT_EQ(res.error().code, Error::Code::IllegalArgument);

  Point p2d_2 = {3.0, 4.0};
  ASSERT_TRUE(index.Insert(p2d_2).has_value());
}

// 4. K > N Handling
TEST_F(HnswIndexTest, RequestMoreThanExist) {
  auto store = std::make_shared<MemoryDataStore>();
  auto sampler = std::make_shared<LshSampler>();
  HnswIndex index(options_, store, sampler);
  for (int i = 0; i < 5; ++i) {
    index.Insert({(float)i});
  }

  Point query = {0.0};
  int K = 10; // Request 10, but only 5 exist

  auto res = index.Search(query, K, 20);
  ASSERT_TRUE(res.has_value());
  EXPECT_EQ(res->size(), 5); // Should return all 5
}

// 5. Basic Recall & Connectivity
TEST_F(HnswIndexTest, RecallSanityCheck) {
  auto store = std::make_shared<MemoryDataStore>();
  auto sampler = std::make_shared<LshSampler>();
  HnswIndex index(options_, store, sampler);
  int N = 100;
  int dim = 8;
  std::vector<Point> data;
  for (int i = 0; i < N; ++i) {
    data.push_back(GenerateRandomPoint(dim, i));
    ASSERT_TRUE(index.Insert(data.back()).has_value());
  }

  // Query with points that exist in graph
  for (int i = 0; i < 10; ++i) {
    auto res = index.Search(data[i], 1, 50);
    ASSERT_TRUE(res.has_value());
    ASSERT_FALSE(res->empty());
    EXPECT_EQ((*res)[0].node_id, static_cast<NodeId>(i));
    EXPECT_NEAR((*res)[0].dist, 0.0f, 1e-5f);
  }
}

// 6. Concurrency Test (Insertions)
TEST_F(HnswIndexTest, ConcurrentInsertions) {
  auto store = std::make_shared<MemoryDataStore>();
  auto sampler = std::make_shared<LshSampler>();
  HnswIndex index(options_, store, sampler);
  int num_threads = 4;
  int points_per_thread = 100;
  int dim = 4;

  std::vector<std::thread> threads;
  std::atomic<int> success_count{0};

  for (int i = 0; i < num_threads; ++i) {
    threads.emplace_back([&, i]() {
      for (int j = 0; j < points_per_thread; ++j) {
        // Use deterministic seed for reproducibility
        Point p = GenerateRandomPoint(dim, i * points_per_thread + j);
        auto res = index.Insert(p);
        if (res.has_value()) {
          success_count++;
        } else {
          std::cerr << "Insertion Error: " << res.error().message << std::endl;
        }
      }
    });
  }

  for (auto &t : threads)
    t.join();

  EXPECT_EQ(success_count, num_threads * points_per_thread);

  // Verify graph is traversable
  Point query = GenerateRandomPoint(dim, 0);
  auto res = index.Search(query, 10, 100);
  ASSERT_TRUE(res.has_value());
  EXPECT_EQ(res->size(), 10);
}

} // namespace lsmann
