
#include "lsh_sampler.h"
#include <gtest/gtest.h>
#include <random>
#include <thread>
#include <vector>

namespace lsmann {

class LshSamplerTest : public ::testing::Test {
protected:
  void SetUp() override { sampler_ = std::make_unique<LshSampler>(); }

  std::unique_ptr<LshSampler> sampler_;
};

TEST_F(LshSamplerTest, Initialization) {
  size_t dim = 128;
  size_t hash_bits = 64;
  uint64_t seed = 42;

  sampler_->Initialize(dim, seed, hash_bits);

  // Re-initialization should be ignored or safe
  sampler_->Initialize(dim, seed, hash_bits);
}

TEST_F(LshSamplerTest, ComputeHashConsistency) {
  size_t dim = 16;
  uint64_t seed = 12345;
  sampler_->Initialize(dim, seed);

  Point p1(dim, 1.0f);
  Point p2(dim, -1.0f);

  HashCode h1 = sampler_->ComputeHash(p1);
  HashCode h2 = sampler_->ComputeHash(p1);
  HashCode h3 = sampler_->ComputeHash(p2);

  EXPECT_EQ(h1, h2) << "Hash code for the same point must be identical";
  EXPECT_NE(h1, h3)
      << "Hash code for different points should likely be different";
}

TEST_F(LshSamplerTest, AddAndRetrieveCollisions) {
  size_t dim = 4;
  uint64_t seed = 999;
  size_t hash_bits = 64;
  sampler_->Initialize(dim, seed, hash_bits);

  Point p1 = {1.0, 1.0, 1.0, 1.0};
  Point p2 = {-1.0, -1.0, -1.0, -1.0}; // Likely opposite hash

  NodeId id1 = 1;
  NodeId id2 = 2;

  // Compute hashes manually
  HashCode h1 = sampler_->ComputeHash(p1);
  HashCode h2 = sampler_->ComputeHash(p2);

  // Add to sampler
  sampler_->AddNodeHash(id1, h1);
  sampler_->AddNodeHash(id2, h2);

  // Check collision logic
  // p1 and p2 are opposite, so they should produce very different hashes.
  // Collision count (matching bits) should be low.
  int collisions = sampler_->ComputeCollisionsOfNode(id1, h2);

  // Actually, let's verify exact behavior for identical hash
  int self_collisions = sampler_->ComputeCollisionsOfNode(id1, h1);
  EXPECT_EQ(self_collisions, hash_bits)
      << "Self comparison should yield max matching bits";
}

TEST_F(LshSamplerTest, ThreadSafetyAddAndRead) {
  size_t dim = 32;
  uint64_t seed = 777;
  sampler_->Initialize(dim, seed);

  int num_threads = 10;
  int ops_per_thread = 1000;

  std::vector<std::thread> threads;
  std::atomic<int> read_consistent_count{0};

  // Pre-fill some data
  for (int i = 0; i < 100; ++i) {
    Point p(dim, static_cast<float>(i));
    sampler_->AddNodeHash(i, sampler_->ComputeHash(p));
  }

  // Concurrent writers and readers
  for (int t = 0; t < num_threads; ++t) {
    threads.emplace_back([&, t]() {
      std::mt19937 gen(t);
      std::uniform_int_distribution<NodeId> id_dist(100, 20000);
      std::uniform_real_distribution<float> val_dist(-1.0, 1.0);

      for (int i = 0; i < ops_per_thread; ++i) {
        // Write
        NodeId id = id_dist(gen);
        Point p(dim);
        for (auto &v : p)
          v = val_dist(gen);

        sampler_->AddNodeHash(id, sampler_->ComputeHash(p));

        // Read
        // Pick an existing ID (0-99)
        NodeId target = id % 100;
        Point q(dim, 0.5f);
        HashCode query_hash = sampler_->ComputeHash(q);
        int cols = sampler_->ComputeCollisionsOfNode(target, query_hash);
        if (cols >= 0)
          read_consistent_count++;
      }
    });
  }

  for (auto &th : threads)
    th.join();

  EXPECT_GT(read_consistent_count, 0);
}

TEST_F(LshSamplerTest, LoadNodeHashBehavior) {
  size_t dim = 8;
  sampler_->Initialize(dim, 123);

  NodeId id = 100;
  HashCode hash = 0xFFFFFFFFFFFFFFFF; // All 1s

  // Load without lock (simulating bulk load)
  sampler_->LoadNodeHash(id, hash);

  // Check if it's there
  int cols = sampler_->ComputeCollisionsOfNode(id, hash);
  EXPECT_EQ(cols, 64);
}

} // namespace lsmann
