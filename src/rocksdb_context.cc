#include "rocksdb_context.h"
#include "rocksdb_data_store.h"

#include <vector>

namespace lsmann {

RocksDbContext::~RocksDbContext() {
  for (auto *handle : handles_) {
    if (handle) {
      db_->DestroyColumnFamilyHandle(handle);
    }
  }
}

Result<std::shared_ptr<RocksDbContext>>
RocksDbContext::Open(const rocksdb::Options &options,
                     const std::string &db_path) {
  auto context = std::shared_ptr<RocksDbContext>(new RocksDbContext());

  std::vector<std::string> column_families = {rocksdb::kDefaultColumnFamilyName,
                                              "nodes", "edges", "hashes"};
  std::vector<rocksdb::ColumnFamilyDescriptor> descriptors;
  for (const auto &cf_name : column_families) {
    descriptors.emplace_back(cf_name, rocksdb::ColumnFamilyOptions(options));
  }

  rocksdb::DB *db_ptr;
  rocksdb::Status status = rocksdb::DB::Open(options, db_path, descriptors,
                                             &context->handles_, &db_ptr);

  if (!status.ok()) {
    return DbError(status.ToString());
  }

  context->db_.reset(db_ptr);
  return context;
}

std::shared_ptr<DataStore> RocksDbContext::datastore() {
  if (auto existing = store_instance_.lock()) {
    return existing;
  }
  auto store = std::shared_ptr<DataStore>(new RocksDbDataStore(
      shared_from_this(), handles_[0], handles_[1], handles_[2], handles_[3]));
  store_instance_ = store;
  return store;
}

} // namespace lsmann
