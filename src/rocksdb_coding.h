#ifndef LSM_ANN_ROCKSDB_CODING_H
#define LSM_ANN_ROCKSDB_CODING_H

#include "hnsw_types.h"

namespace lsmann {

std::string EncodeKey(NodeId id);

NodeId DecodeKey(const std::string &data);

std::string EncodeUint64(uint64_t value);

uint64_t DecodeUint64(const std::string &data);

std::string EncodePoint(const Point &point);

void DecodePoint(const std::string &data, Point &out_point);

std::string EncodeNeighbors(const std::vector<NodeId> &neighbors);

void DecodeNeighbors(const std::string &data, std::vector<NodeId> &neighbors);

std::string EncodeHashCode(const HashCode &hash);

HashCode DecodeHashCode(const std::string &data);

} // namespace lsmann

#endif // LSM_ANN_ROCKSDB_CODING_H
