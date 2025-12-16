#ifndef LSM_ANN_ROCKSDB_CONTEXT_H
#define LSM_ANN_ROCKSDB_CONTEXT_H

#include <memory>
#include <string>
#include <vector>

#include "data_store.h"
#include "result.h"
#include <rocksdb/db.h>

namespace lsmann {

class RocksDbDataStore; // Forward declaration

class RocksDbContext : public std::enable_shared_from_this<RocksDbContext> {
public:
  ~RocksDbContext();

  static Result<std::shared_ptr<RocksDbContext>>
  Open(const rocksdb::Options &options, const std::string &db_path);

  rocksdb::DB *db() { return db_.get(); }
  const std::vector<rocksdb::ColumnFamilyHandle *> &handles() {
    return handles_;
  }
  std::shared_ptr<DataStore> datastore();

private:
  RocksDbContext() = default;

private:
  std::unique_ptr<rocksdb::DB> db_;
  // 0: default, 1: nodes, 2: edges
  std::vector<rocksdb::ColumnFamilyHandle *> handles_;
  std::weak_ptr<DataStore> store_instance_;
};

} // namespace lsmann

#endif // LSM_ANN_ROCKSDB_CONTEXT_H
