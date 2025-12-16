#ifndef LSM_ANN_HNSW_TYPES_H
#define LSM_ANN_HNSW_TYPES_H

#include <cstdint>
#include <queue>
#include <vector>

namespace lsmann {

// general utilities

template <typename T>
using MinQueue = std::priority_queue<T, std::vector<T>, std::greater<T>>;

template <typename T>
using MaxQueue = std::priority_queue<T, std::vector<T>, std::less<T>>;

// NodeId type
//
// HnswSession cache key packing limits:
// We reserve the lower 8 bits of the cache key for the level, leaving 56 bits
// for NodeId. This effectively limits the maximum NodeId to 2^56 - 1. The
// maximum supported level is 255.

using NodeId = uint64_t;

// Invalid node id.
static constexpr NodeId kInvalidNodeId = std::numeric_limits<NodeId>::max();

// Point type
using Point = std::vector<float>;

// Hash code type
using HashCode = uint64_t;

} // namespace lsmann

#endif // LSM_ANN_HNSW_TYPES_H