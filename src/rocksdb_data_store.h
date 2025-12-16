#ifndef LSM_ANN_ROCKSDB_DATA_STORE_H
#define LSM_ANN_ROCKSDB_DATA_STORE_H

#include "data_store.h"
#include <rocksdb/db.h>

namespace lsmann {

class RocksDbContext; // Forward declaration

class RocksDbDataStore : public DataStore {
public:
  explicit RocksDbDataStore(std::shared_ptr<RocksDbContext> context,
                            rocksdb::ColumnFamilyHandle *default_cf,
                            rocksdb::ColumnFamilyHandle *nodes_cf,
                            rocksdb::ColumnFamilyHandle *edges_cf,
                            rocksdb::ColumnFamilyHandle *hashes_cf);
  ~RocksDbDataStore() override = default;

  // --- meta data operations ---

  // Sets RocksDB write options (e.g. for disableWAL)
  void SetWriteOptions(const rocksdb::WriteOptions &opts) {
    write_opts_ = opts;
  }

  // Gets current write option
  rocksdb::WriteOptions GetWriteOptions() const { return write_opts_; }

  Result<uint64_t> GetMeta(const std::string &key) override;
  Result<void> PutMeta(const std::string &key, uint64_t value) override;

  // --- Point Operations ---
  Result<void> GetPoint(NodeId id, Point &point) override;
  Result<void> PutPoint(NodeId id, const Point &point) override;

  Result<void>
  IteratePoints(std::function<void(NodeId, const Point &)> callback) override;

  Result<void> MultiGetPoints(const std::vector<NodeId> &ids,
                              std::vector<Point> &out_points) override;

  // --- Neighbor Operations ---

  Result<void> GetNeighbors(NodeId id, std::vector<NodeId> &neighbors) override;
  Result<void> PutNeighbors(NodeId id,
                            const std::vector<NodeId> &neighbors) override;

  Result<void> IterateEdges(
      std::function<void(NodeId, const std::vector<NodeId> &)> callback)
      override;

  // --- Batch Interface ---
  std::unique_ptr<Batch> CreateBatch() override;
  Result<void> WriteBatch(Batch &batch) override;

  // --- Hash Operations ---

  Result<HashCode> GetHash(NodeId id) override;

  Result<void> PutHash(NodeId id, const HashCode &hash) override;

  Result<void>
  IterateHashes(std::function<void(NodeId, HashCode)> callback) override;

private:
  std::shared_ptr<RocksDbContext> context_;
  rocksdb::ColumnFamilyHandle *default_cf_;
  rocksdb::ColumnFamilyHandle *nodes_cf_;
  rocksdb::ColumnFamilyHandle *edges_cf_;
  rocksdb::ColumnFamilyHandle *hashes_cf_;

  rocksdb::WriteOptions write_opts_;
};

} // namespace lsmann

#endif // LSM_ANN_ROCKSDB_DATA_STORE_H
