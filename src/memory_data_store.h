#ifndef LSM_ANN_MEMORY_DATA_STORE_H
#define LSM_ANN_MEMORY_DATA_STORE_H

#include <parallel_hashmap/phmap.h>
#include <shared_mutex>
#include <vector>

#include "data_store.h"

namespace lsmann {

class MemoryDataStore : public DataStore {
public:
  MemoryDataStore() = default;
  ~MemoryDataStore() override = default;

  // --- meta data operations ---

  Result<uint64_t> GetMeta(const std::string &key) override;
  Result<void> PutMeta(const std::string &key, uint64_t value) override;

  // --- point operations ---
  Result<void> GetPoint(NodeId id, Point &point) override;
  Result<void> PutPoint(NodeId id, const Point &point) override;

  Result<void>
  IteratePoints(std::function<void(NodeId, const Point &)> callback) override;

  Result<void> MultiGetPoints(const std::vector<NodeId> &ids,
                              std::vector<Point> &points) override;

  // --- neighbor operations ---
  Result<void> GetNeighbors(NodeId id, std::vector<NodeId> &neighbors) override;
  Result<void> PutNeighbors(NodeId id,
                            const std::vector<NodeId> &neighbors) override;
  Result<void> IterateEdges(
      std::function<void(NodeId, const std::vector<NodeId> &)>) override;

  // --- hash operations ---
  Result<HashCode> GetHash(NodeId id) override;
  Result<void> PutHash(NodeId id, const HashCode &hash) override;
  Result<void>
  IterateHashes(std::function<void(NodeId, HashCode)> callback) override;

  // --- batch interface ---
  std::unique_ptr<DataStore::Batch> CreateBatch() override;
  Result<void> WriteBatch(Batch &batch) override;

private:
  phmap::parallel_flat_hash_map<NodeId, Point> points_;
  phmap::parallel_flat_hash_map<NodeId, std::vector<NodeId>> neighbors_;
  phmap::parallel_flat_hash_map<std::string, uint64_t> meta_;
  phmap::parallel_flat_hash_map<NodeId, HashCode> hashes_;
  mutable std::shared_mutex mutex_;
};

} // namespace lsmann

#endif // LSM_ANN_MEMORY_DATA_STORE_H