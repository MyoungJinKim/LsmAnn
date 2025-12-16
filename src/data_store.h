#ifndef LSM_ANN_DATA_STORE_H
#define LSM_ANN_DATA_STORE_H

#include "hnsw_types.h"
#include "result.h"
#include <functional>

namespace lsmann {

// abstract base class for storage backend
class DataStore {
public:
  virtual ~DataStore() = default;

  // --- meta data operations ---

  virtual Result<uint64_t> GetMeta(const std::string &key) = 0;

  virtual Result<void> PutMeta(const std::string &key, uint64_t value) = 0;

  // --- point operations ---

  virtual Result<void> GetPoint(NodeId id, Point &point) = 0;

  virtual Result<void> PutPoint(NodeId id, const Point &point) = 0;

  virtual Result<void>
  IteratePoints(std::function<void(NodeId, const Point &)> callback) = 0;

  // ids에 해당하는 포인트 데이터를 points에 저장한다. 만약 어떤 id에 해당하는
  // 포인트가 없으면 해당 위치에 빈 포인트 데이터를 저장한다.
  virtual Result<void> MultiGetPoints(const std::vector<NodeId> &ids,
                                      std::vector<Point> &points) = 0;

  // --- neighbor operations ---
  virtual Result<void> GetNeighbors(NodeId id,
                                    std::vector<NodeId> &neighbors) = 0;

  virtual Result<void> PutNeighbors(NodeId id,
                                    const std::vector<NodeId> &neighbors) = 0;

  virtual Result<void> IterateEdges(
      std::function<void(NodeId, const std::vector<NodeId> &)>) = 0;

  // --- hash operations ---
  virtual Result<HashCode> GetHash(NodeId id) = 0;

  virtual Result<void> PutHash(NodeId id, const HashCode &hash) = 0;

  virtual Result<void>
  IterateHashes(std::function<void(NodeId, HashCode)> callback) = 0;

  // --- Batch interface ---
  class Batch {
  public:
    virtual ~Batch() = default;
    virtual Result<void> PutHash(NodeId id, HashCode hash) = 0;
    virtual Result<void> PutPoint(NodeId id, const Point &point) = 0;
    virtual Result<void> PutNeighbors(NodeId id,
                                      const std::vector<NodeId> &neighbors) = 0;
    virtual Result<void> PutMeta(const std::string &key, uint64_t value) = 0;
    virtual void Clear() = 0;
  };

  virtual std::unique_ptr<Batch> CreateBatch() = 0;
  virtual Result<void> WriteBatch(Batch &batch) = 0;
};

} // namespace lsmann

#endif // LSM_ANN_DATA_STORE_H
