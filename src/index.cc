#include "index.h"
#include "result.h"

#include <filesystem>
#include <format>

namespace lsmann {

Index::~Index() { LOG_IF_ERROR(Close()); }

Result<void> Index::Open(const std::string db_path) {
  if (!std::filesystem::exists(db_path)) {
    if (!std::filesystem::create_directory(db_path)) {
      return System(std::format("Failed to create directory: {}", db_path));
    }
  }
  db_path_ = db_path;

  rocksdb::Options db_options;
  db_options.create_if_missing = true;
  db_options.create_missing_column_families = true;
  ASSIGN_OR_RETURN(db_context_, RocksDbContext::Open(db_options, db_path));

  HnswOptions hnsw_options;

  lsh_sampler_ = std::make_shared<LshSampler>();

  hnsw_index_ = std::shared_ptr<HnswIndex>(
      new HnswIndex(hnsw_options, db_context_->datastore(), lsh_sampler_));
  if (!hnsw_index_) {
    return System("Failed to create HnswIndex");
  }

  LOG_IF_ERROR(hnsw_index_->Load(db_path + "/hnsw.index"));

  return {};
}

Result<NodeId> Index::Insert(const Point &point) {
  return hnsw_index_->Insert(point);
}

Result<std::vector<HnswIndex::Candidate>> Index::Search(const Point &query,
                                                        int K, int ef_search) {
  return hnsw_index_->Search(query, K, ef_search);
}

Result<void> Index::Close() {
  if (hnsw_index_) {
    LOG_IF_ERROR(hnsw_index_->Save(db_path_ + "/hnsw.index"));
  }
  hnsw_index_.reset();
  lsh_sampler_.reset();
  db_context_.reset();
  return {};
}

} // namespace lsmann
