#include "rocksdb_data_store.h"

#include "result.h"
#include "rocksdb_coding.h"
#include "rocksdb_context.h"

#include <cstring>

namespace lsmann {

RocksDbDataStore::RocksDbDataStore(std::shared_ptr<RocksDbContext> context,
                                   rocksdb::ColumnFamilyHandle *default_cf,
                                   rocksdb::ColumnFamilyHandle *nodes_cf,
                                   rocksdb::ColumnFamilyHandle *edges_cf,
                                   rocksdb::ColumnFamilyHandle *hashes_cf)
    : context_(context), default_cf_(default_cf), nodes_cf_(nodes_cf),
      edges_cf_(edges_cf), hashes_cf_(hashes_cf) {}

Result<uint64_t> RocksDbDataStore::GetMeta(const std::string &key) {
  std::string value;
  ROCKSDB_RETURN_IF_ERROR(context_->db()->Get(
      rocksdb::ReadOptions(), default_cf_, "meta:" + key, &value));
  if (value.size() != sizeof(uint64_t)) {
    return Corrupted("Invalid meta value size");
  }
  return DecodeUint64(value);
}

Result<void> RocksDbDataStore::PutMeta(const std::string &key, uint64_t value) {
  ROCKSDB_RETURN_IF_ERROR(context_->db()->Put(rocksdb::WriteOptions(),
                                              default_cf_, "meta:" + key,
                                              EncodeUint64(value)));
  return {};
}
Result<void> RocksDbDataStore::GetPoint(NodeId id, Point &point) {
  std::string value;
  ROCKSDB_RETURN_IF_ERROR(context_->db()->Get(rocksdb::ReadOptions(), nodes_cf_,
                                              EncodeKey(id), &value));
  DecodePoint(value, point);
  return {};
}

Result<void> RocksDbDataStore::PutPoint(NodeId id, const Point &point) {
  ROCKSDB_RETURN_IF_ERROR(context_->db()->Put(
      write_opts_, nodes_cf_, EncodeKey(id), EncodePoint(point)));
  return {};
}

Result<void> RocksDbDataStore::IteratePoints(
    std::function<void(NodeId, const Point &)> callback) {
  rocksdb::ReadOptions read_options;
  read_options.fill_cache = false;

  std::unique_ptr<rocksdb::Iterator> it(
      context_->db()->NewIterator(read_options, nodes_cf_));

  for (it->SeekToFirst(); it->Valid(); it->Next()) {
    rocksdb::Slice key = it->key();
    if (key.size() != sizeof(NodeId)) {
      std::cout << "Skipping key size " << key.size() << std::endl;
      continue;
    }
    NodeId id = DecodeKey(key.ToString());

    rocksdb::Slice value = it->value();
    if (value.size() % sizeof(float) != 0) {
      continue;
    }
    Point point;
    DecodePoint(value.ToString(), point);

    callback(id, point);
  }
  return {};
}

Result<void> RocksDbDataStore::GetNeighbors(NodeId id,
                                            std::vector<NodeId> &neighbors) {
  std::string value;
  ROCKSDB_RETURN_IF_ERROR(context_->db()->Get(rocksdb::ReadOptions(), edges_cf_,
                                              EncodeKey(id), &value));
  DecodeNeighbors(value, neighbors);
  return {};
}

Result<void> RocksDbDataStore::MultiGetPoints(const std::vector<NodeId> &ids,
                                              std::vector<Point> &points) {
  if (ids.empty())
    return {};

  std::vector<rocksdb::Slice> keys;
  std::vector<std::string> key_strings;
  key_strings.reserve(ids.size());

  // We need persisting strings for Slices
  for (auto id : ids) {
    key_strings.push_back(EncodeKey(id));
  }
  for (const auto &s : key_strings) {
    keys.emplace_back(s);
  }

  // Use Points CF (handles_[1])
  std::vector<rocksdb::ColumnFamilyHandle *> cf_handles(keys.size(), nodes_cf_);
  std::vector<std::string> values;
  std::vector<rocksdb::Status> statuses;

  values.resize(keys.size());
  statuses.resize(keys.size());

  statuses = context_->db()->MultiGet(rocksdb::ReadOptions(), cf_handles, keys,
                                      &values);

  points.clear();
  points.reserve(ids.size());

  // Iterate results. If found, deserialize. If not found, add empty point (or
  // handle error).
  // Current semantic: try to fill output. Map 1:1.
  for (size_t i = 0; i < ids.size(); ++i) {
    if (statuses[i].ok()) {
      Point p;
      DecodePoint(values[i], p);
      points.push_back(std::move(p));
    } else {
      points.emplace_back();
    }
  }

  return {};
}

Result<void>
RocksDbDataStore::PutNeighbors(NodeId id,
                               const std::vector<NodeId> &neighbors) {
  ROCKSDB_RETURN_IF_ERROR(context_->db()->Put(
      write_opts_, edges_cf_, EncodeKey(id), EncodeNeighbors(neighbors)));
  return {};
}

Result<void> RocksDbDataStore::IterateEdges(
    std::function<void(NodeId, const std::vector<NodeId> &)> callback) {
  rocksdb::ReadOptions read_options;
  read_options.fill_cache = false;

  std::unique_ptr<rocksdb::Iterator> it(
      context_->db()->NewIterator(read_options, edges_cf_));

  for (it->SeekToFirst(); it->Valid(); it->Next()) {
    rocksdb::Slice key = it->key();
    if (key.size() != sizeof(NodeId)) {
      continue;
    }
    NodeId id = DecodeKey(key.ToString());

    rocksdb::Slice value = it->value();
    if (value.size() % sizeof(NodeId) != 0) {
      continue;
    }
    std::vector<NodeId> neighbors;
    DecodeNeighbors(value.ToString(), neighbors);

    callback(id, neighbors);
  }
  return {};
}

Result<HashCode> RocksDbDataStore::GetHash(NodeId id) {
  std::string value;
  ROCKSDB_RETURN_IF_ERROR(context_->db()->Get(
      rocksdb::ReadOptions(), hashes_cf_, EncodeKey(id), &value));
  if (value.size() != sizeof(HashCode)) {
    return Corrupted("Invalid hash value size");
  }
  return DecodeHashCode(value);
}

Result<void> RocksDbDataStore::PutHash(NodeId id, const HashCode &hash) {
  ROCKSDB_RETURN_IF_ERROR(context_->db()->Put(
      write_opts_, hashes_cf_, EncodeKey(id), EncodeHashCode(hash)));
  return {};
}

Result<void> RocksDbDataStore::IterateHashes(
    std::function<void(NodeId, HashCode)> callback) {
  rocksdb::ReadOptions read_options;
  read_options.fill_cache = false;

  std::unique_ptr<rocksdb::Iterator> it(
      context_->db()->NewIterator(read_options, hashes_cf_));

  for (it->SeekToFirst(); it->Valid(); it->Next()) {
    rocksdb::Slice key = it->key();
    if (key.size() != sizeof(NodeId)) {
      continue;
    }
    NodeId id = DecodeKey(key.ToString());

    rocksdb::Slice value = it->value();
    if (value.size() != sizeof(HashCode)) {
      continue;
    }
    HashCode hash = DecodeHashCode(value.ToString());

    callback(id, hash);
  }
  return {};
}

class RocksDbBatch : public DataStore::Batch {
public:
  explicit RocksDbBatch(rocksdb::DB *db,
                        rocksdb::ColumnFamilyHandle *default_cf,
                        rocksdb::ColumnFamilyHandle *nodes_cf,
                        rocksdb::ColumnFamilyHandle *edges_cf,
                        rocksdb::ColumnFamilyHandle *hashes_cf)
      : db_(db), default_cf_(default_cf), nodes_cf_(nodes_cf),
        edges_cf_(edges_cf), hashes_cf_(hashes_cf) {}

  Result<void> PutPoint(NodeId id, const Point &point) override {
    ROCKSDB_RETURN_IF_ERROR(
        batch_.Put(nodes_cf_, EncodeKey(id), EncodePoint(point)));
    return {};
  }
  Result<void> PutNeighbors(NodeId id,
                            const std::vector<NodeId> &neighbors) override {
    ROCKSDB_RETURN_IF_ERROR(
        batch_.Put(edges_cf_, EncodeKey(id), EncodeNeighbors(neighbors)));
    return {};
  }

  Result<void> PutMeta(const std::string &key, uint64_t value) override {
    ROCKSDB_RETURN_IF_ERROR(
        batch_.Put(default_cf_, "meta:" + key, EncodeUint64(value)));
    return {};
  }

  Result<void> PutHash(NodeId id, HashCode hash) override {
    ROCKSDB_RETURN_IF_ERROR(
        batch_.Put(hashes_cf_, EncodeKey(id), EncodeHashCode(hash)));
    return {};
  }

  void Clear() override { batch_.Clear(); }

  rocksdb::WriteBatch &GetNativeBatch() { return batch_; }

private:
  rocksdb::DB *db_;
  rocksdb::ColumnFamilyHandle *default_cf_;
  rocksdb::ColumnFamilyHandle *nodes_cf_;
  rocksdb::ColumnFamilyHandle *edges_cf_;
  rocksdb::ColumnFamilyHandle *hashes_cf_;
  rocksdb::WriteBatch batch_;
};

std::unique_ptr<DataStore::Batch> RocksDbDataStore::CreateBatch() {
  return std::unique_ptr<DataStore::Batch>(new RocksDbBatch(
      context_->db(), default_cf_, nodes_cf_, edges_cf_, hashes_cf_));
}

Result<void> RocksDbDataStore::WriteBatch(DataStore::Batch &batch) {
  auto *rocks_batch = dynamic_cast<RocksDbBatch *>(&batch);
  if (!rocks_batch) {
    return IllegalArgument("Invalid batch type for RocksDB");
  }

  ROCKSDB_RETURN_IF_ERROR(
      context_->db()->Write(write_opts_, &rocks_batch->GetNativeBatch()));
  return {};
}

} // namespace lsmann
