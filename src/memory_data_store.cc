#include "memory_data_store.h"
#include "result.h"

#include <format>
#include <memory>

namespace lsmann {

// --- meta data operations ---

Result<uint64_t> MemoryDataStore::GetMeta(const std::string &key) {
  std::shared_lock lock(mutex_);
  auto it = meta_.find(key);
  if (it == meta_.end()) {
    return NotFound(std::format("Meta {} not found", key));
  }
  return it->second;
}

Result<void> MemoryDataStore::PutMeta(const std::string &key, uint64_t value) {
  std::unique_lock lock(mutex_);
  meta_[key] = value;
  return {};
}

// --- point operations ---

Result<void> MemoryDataStore::GetPoint(NodeId id, Point &point) {
  std::shared_lock lock(mutex_);
  auto it = points_.find(id);
  if (it == points_.end()) {
    return NotFound(std::format("Point {} not found", id));
  }
  point = it->second;
  return {};
}

Result<void> MemoryDataStore::PutPoint(NodeId id, const Point &point) {
  std::unique_lock lock(mutex_);
  points_[id] = point;
  return {};
}

Result<void> MemoryDataStore::IteratePoints(
    std::function<void(NodeId, const Point &)> callback) {
  std::shared_lock lock(mutex_);
  for (const auto &entry : points_) {
    callback(entry.first, entry.second);
  }
  return {};
}

Result<void> MemoryDataStore::MultiGetPoints(const std::vector<NodeId> &ids,
                                             std::vector<Point> &points) {
  std::shared_lock lock(mutex_);
  points.clear();
  points.reserve(ids.size());

  for (const auto &id : ids) {
    auto it = points_.find(id);
    if (it == points_.end()) {
      points.push_back(Point());
    } else {
      points.push_back(it->second);
    }
  }

  return {};
}

// --- neighbor operations ---

Result<void> MemoryDataStore::GetNeighbors(NodeId id,
                                           std::vector<NodeId> &neighbors) {
  std::shared_lock lock(mutex_);
  auto it = neighbors_.find(id);
  if (it == neighbors_.end()) {
    std::string msg = std::format(
        "MemoryDataStore::GetNeighbors: Node {} not found in memory data store",
        id);
    std::cerr << msg << std::endl;
    return NotFound(msg);
  }
  neighbors = it->second;
  return {};
}

Result<void>
MemoryDataStore::PutNeighbors(NodeId id, const std::vector<NodeId> &neighbors) {
  std::unique_lock lock(mutex_);
  neighbors_[id] = neighbors;
  return {};
}

Result<void> MemoryDataStore::IterateEdges(
    std::function<void(NodeId, const std::vector<NodeId> &)> callback) {
  std::shared_lock lock(mutex_);
  for (const auto &entry : neighbors_) {
    callback(entry.first, entry.second);
  }
  return {};
}

// --- hash operations ---

Result<HashCode> MemoryDataStore::GetHash(NodeId id) {
  std::shared_lock lock(mutex_);
  auto it = hashes_.find(id);
  if (it == hashes_.end()) {
    return NotFound(std::format("Hash {} not found", id));
  }
  return it->second;
}

Result<void> MemoryDataStore::PutHash(NodeId id, const HashCode &hash) {
  std::unique_lock lock(mutex_);
  hashes_[id] = hash;
  return {};
}

Result<void>
MemoryDataStore::IterateHashes(std::function<void(NodeId, HashCode)> callback) {
  std::shared_lock lock(mutex_);
  for (const auto &entry : hashes_) {
    callback(entry.first, entry.second);
  }
  return {};
}

// --- batch interface ---

class MemoryBatch : public DataStore::Batch {
public:
  virtual Result<void> PutHash(NodeId id, HashCode hash) override {
    hashes_[id] = hash;
    return {};
  }

  Result<void> PutPoint(NodeId id, const Point &point) override {
    points_[id] = point;
    return {};
  }
  Result<void> PutNeighbors(NodeId id,
                            const std::vector<NodeId> &neighbors) override {
    neighbors_[id] = neighbors;
    return {};
  }
  Result<void> PutMeta(const std::string &key, uint64_t value) override {
    meta_[key] = value;
    return {};
  }
  void Clear() override {
    points_.clear();
    neighbors_.clear();
    meta_.clear();
    hashes_.clear();
  }

  auto &GetPoints() { return points_; }
  auto &GetNeighbors() { return neighbors_; }
  auto &GetMeta() { return meta_; }
  auto &GetHashes() { return hashes_; }

private:
  phmap::parallel_flat_hash_map<NodeId, HashCode> hashes_;
  phmap::parallel_flat_hash_map<NodeId, Point> points_;
  phmap::parallel_flat_hash_map<NodeId, std::vector<NodeId>> neighbors_;
  phmap::parallel_flat_hash_map<std::string, uint64_t> meta_;
};

std::unique_ptr<DataStore::Batch> MemoryDataStore::CreateBatch() {
  return std::unique_ptr<DataStore::Batch>(new MemoryBatch());
}

Result<void> MemoryDataStore::WriteBatch(Batch &batch) {
  std::unique_lock lock(mutex_);
  auto *mem_batch = dynamic_cast<MemoryBatch *>(&batch);
  if (!mem_batch) {
    return IllegalArgument("Batch is not a MemoryBatch");
  }

  for (auto &[id, point] : mem_batch->GetPoints()) {
    points_[id] = std::move(point);
  }
  for (auto &[id, neighbors] : mem_batch->GetNeighbors()) {
    neighbors_[id] = std::move(neighbors);
  }
  for (auto &[key, val] : mem_batch->GetMeta()) {
    meta_[key] = val;
  }
  for (auto &[id, hash] : mem_batch->GetHashes()) {
    hashes_[id] = hash;
  }
  mem_batch->Clear();
  return {};
}

} // namespace lsmann
