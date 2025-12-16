#ifndef LSM_ANN_HNSW_SESSION_H
#define LSM_ANN_HNSW_SESSION_H

#include "data_store.h"
#include "hnsw_options.h"
#include "hnsw_types.h"
#include <memory>
#include <unordered_map>
#include <vector>

namespace lsmann {

class HnswSession {
public:
  explicit HnswSession(const HnswOptions *options,
                       std::shared_ptr<DataStore> data_store);

  // disable copy
  HnswSession(const HnswSession &) = delete;
  HnswSession &operator=(const HnswSession &) = delete;

  // move allowed
  HnswSession(HnswSession &&) = default;
  HnswSession &operator=(HnswSession &&) = default;

  Result<void> PutMeta(std::string key, uint64_t value);
  Result<uint64_t> GetMeta(std::string key);

  Result<const Point *> GetPoint(NodeId id);
  Result<void> PutPoint(NodeId id, const Point &point);

  Result<void> PrefetchPoints(const std::vector<NodeId> &ids);

  // Returns pointer to cached neighbors. nullptr if not found.
  std::vector<NodeId> *GetNeighbors(NodeId id, int level);

  Result<void> PutNeighbors(NodeId id, int level,
                            const std::vector<NodeId> &neighbors);

  void CacheNeighbors(NodeId id, int level,
                      const std::vector<NodeId> &neighbors);

  Result<void> PutHash(NodeId id, HashCode hash);

  Result<void> Commit();

private:
  std::shared_ptr<DataStore> data_store_;
  const HnswOptions *options_;

  std::unique_ptr<DataStore::Batch> batch_;

  std::unordered_map<NodeId, Point> point_cache_;
  // Cache for generic levels. Key is (NodeId << 8) | level.
  // For level 0, it acts as the DB cache.
  // For level > 0, it acts as a thread-local snapshot of the global graph.
  std::unordered_map<uint64_t, std::vector<NodeId>> neighbor_cache_;
};

} // namespace lsmann

#endif // LSM_ANN_HNSW_SESSION_H