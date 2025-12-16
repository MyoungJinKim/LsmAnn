#include "rocksdb_coding.h"
#include "hnsw_types.h"

namespace lsmann {

// Convert NodeId (uint64_t) to Big Endian bytes string for Key
std::string EncodeKey(NodeId id) {
  // Use Big Endian for lexicographical sorting
  uint64_t be_id = __builtin_bswap64(id);
  return std::string(reinterpret_cast<const char *>(&be_id), sizeof(be_id));
}

NodeId DecodeKey(const std::string &data) {
  uint64_t be_id;
  std::memcpy(&be_id, data.data(), sizeof(uint64_t));
  return __builtin_bswap64(be_id);
}

std::string EncodeUint64(uint64_t value) {
  return std::string(reinterpret_cast<const char *>(&value), sizeof(value));
}

uint64_t DecodeUint64(const std::string &data) {
  uint64_t result;
  std::memcpy(&result, data.data(), sizeof(uint64_t));
  return result;
}

// Point: vector<float> -> byte string
std::string EncodePoint(const Point &point) {
  size_t bytes = point.size() * sizeof(float);
  return std::string(reinterpret_cast<const char *>(point.data()), bytes);
}

void DecodePoint(const std::string &data, Point &point) {
  size_t count = data.size() / sizeof(float);
  point.resize(count);
  std::memcpy(point.data(), data.data(), data.size());
}

// Neighbors: vector<NodeId> -> byte string
std::string EncodeNeighbors(const std::vector<NodeId> &neighbors) {
  std::string buffer;
  if (neighbors.size() > 0) {
    buffer.append(reinterpret_cast<const char *>(neighbors.data()),
                  neighbors.size() * sizeof(NodeId));
  }
  return buffer;
}

void DecodeNeighbors(const std::string &data, std::vector<NodeId> &neighbors) {
  neighbors.clear();
  if (data.empty())
    return;
  size_t count = data.size() / sizeof(NodeId);
  neighbors.resize(count);
  std::memcpy(neighbors.data(), data.data(), data.size());
}

std::string EncodeHashCode(const HashCode &hash) {
  return std::string(reinterpret_cast<const char *>(&hash), sizeof(hash));
}

HashCode DecodeHashCode(const std::string &data) {
  HashCode result;
  std::memcpy(&result, data.data(), sizeof(HashCode));
  return result;
}

} // namespace lsmann
