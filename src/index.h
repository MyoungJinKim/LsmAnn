#ifndef LSM_ANN_INDEX_H
#define LSM_ANN_INDEX_H

#include "hnsw_index.h"
#include "hnsw_types.h"
#include "lsh_sampler.h"
#include "result.h"
#include "rocksdb_context.h"

namespace lsmann {

class Index {
public:
  Index() = default;
  ~Index();

  // disable copy and move
  Index(const Index &other) = delete;
  Index &operator=(const Index &other) = delete;
  Index(Index &&other) = delete;
  Index &operator=(Index &&other) = delete;

  Result<void> Open(const std::string db_path);

  Result<NodeId> Insert(const Point &point);

  Result<std::vector<HnswIndex::Candidate>>
  Search(const Point &query, int K = 10, int ef_search = 100);

  Result<void> Close();

private:
  std::string db_path_;
  std::shared_ptr<RocksDbContext> db_context_;
  std::shared_ptr<LshSampler> lsh_sampler_;
  std::shared_ptr<HnswIndex> hnsw_index_;
};

} // namespace lsmann

#endif // LSM_ANN_INDEX_H
