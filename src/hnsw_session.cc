#include "hnsw_session.h"
#include "result.h"
#include <rocksdb/db.h>
#include <rocksdb/status.h>

namespace lsmann {

HnswSession::HnswSession(const HnswOptions *options,
                         std::shared_ptr<DataStore> data_store)
    : options_{options}, data_store_{data_store} {
  if (options_->use_batch) {
    batch_ = data_store_->CreateBatch();
  }
}

Result<void> HnswSession::PutMeta(std::string key, uint64_t value) {
  if (options_->use_batch && batch_) {
    RETURN_IF_ERROR(batch_->PutMeta(key, value));
    return {};
  } else {
    RETURN_IF_ERROR(data_store_->PutMeta(key, value));
    return {};
  }
}

Result<uint64_t> HnswSession::GetMeta(std::string key) {
  return data_store_->GetMeta(key);
}

Result<const Point *> HnswSession::GetPoint(NodeId id) {
  if (auto it = point_cache_.find(id); it != point_cache_.end()) {
    return &it->second;
  }

  Point point;
  RETURN_IF_ERROR(data_store_->GetPoint(id, point));

  auto [it, _] = point_cache_.emplace(id, std::move(point));
  return &it->second;
}

Result<void> HnswSession::PutPoint(NodeId id, const Point &point) {
  point_cache_.emplace(id, point);

  if (options_->use_batch && batch_) {
    RETURN_IF_ERROR(batch_->PutPoint(id, point));
    return {};
  } else {
    RETURN_IF_ERROR(data_store_->PutPoint(id, point));
    return {};
  }
}

Result<void> HnswSession::PrefetchPoints(const std::vector<NodeId> &ids) {
  if (!options_->use_multiget) {
    return {};
  }

  std::vector<NodeId> missing_ids;
  missing_ids.reserve(ids.size());

  for (auto id : ids) {
    if (point_cache_.find(id) == point_cache_.end()) {
      missing_ids.push_back(id);
    }
  }

  if (missing_ids.empty()) {
    return {};
  }

  std::vector<Point> fetched_points;
  RETURN_IF_ERROR(data_store_->MultiGetPoints(missing_ids, fetched_points));

  // Populate cache
  for (size_t i = 0; i < missing_ids.size(); ++i) {
    if (!fetched_points[i].empty()) {
      point_cache_[missing_ids[i]] = std::move(fetched_points[i]);
    }
  }
  return {};
}

std::vector<NodeId> *HnswSession::GetNeighbors(NodeId id, int level) {
  uint64_t key = (id << 8) | static_cast<uint64_t>(level & 0xFF);
  if (auto it = neighbor_cache_.find(key); it != neighbor_cache_.end()) {
    return &it->second;
  }

  // Level 0: fetch from DataStore if checking DB is intended here.
  // Prior logic: if level > 0, return NotFound. If level == 0, fetch.
  // With refactor: HnswIndex handles cache miss.
  // BUT HnswIndex relies on HnswSession to fetch Level 0.
  // So if level == 0, we must fetch and populate cache.
  if (level == 0) {
    std::vector<NodeId> neighbors;
    auto res = data_store_->GetNeighbors(id, neighbors);
    if (!res.has_value()) {
      // If level 0 not found in DB, return nullptr (meaning Not Found)
      // Ideally we might want to log if it's unexpected, but callers handle
      // nullptr.
      return nullptr;
    }
    // Populate cache
    neighbor_cache_.insert_or_assign(key, neighbors);
    return &neighbor_cache_[key];
  }

  return nullptr;
}

Result<void> HnswSession::PutNeighbors(NodeId id, int level,
                                       const std::vector<NodeId> &neighbors) {
  uint64_t key = (id << 8) | static_cast<uint64_t>(level & 0xFF);
  neighbor_cache_.insert_or_assign(key, neighbors);

  // Only Level 0 writes to DataStore
  if (level == 0) {
    if (options_->use_batch && batch_) {
      RETURN_IF_ERROR(batch_->PutNeighbors(id, neighbors));
      return {};
    } else {
      RETURN_IF_ERROR(data_store_->PutNeighbors(id, neighbors));
      return {};
    }
  }
  return {};
}

// Special helper to populate cache from HnswIndex (Lock -> Copy -> Cache)
void HnswSession::CacheNeighbors(NodeId id, int level,
                                 const std::vector<NodeId> &neighbors) {
  uint64_t key = (id << 8) | static_cast<uint64_t>(level & 0xFF);
  neighbor_cache_.insert_or_assign(key, neighbors);
  //   std::cerr << std::format(
  //                    "HnswSession::CacheNeighbors: id={} level={} key={}
  //                    size={}", id, level, key, neighbors.size())
  //             << std::endl;
}

Result<void> HnswSession::PutHash(NodeId id, HashCode hash) {
  if (options_->use_batch && batch_) {
    RETURN_IF_ERROR(batch_->PutHash(id, hash));
    return {};
  } else {
    RETURN_IF_ERROR(data_store_->PutHash(id, hash));
    return {};
  }
}

Result<void> HnswSession::Commit() {
  if (options_->use_batch && batch_) {
    RETURN_IF_ERROR(data_store_->WriteBatch(*batch_));
    batch_->Clear();
  }
  return {};
}

} // namespace lsmann