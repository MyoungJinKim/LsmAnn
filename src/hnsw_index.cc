
#include "hnsw_index.h"

#include <algorithm>
#include <cassert>
#include <format>
#include <fstream>
#include <random>
#include <unordered_set>

#include "L2_distance.h"
#include "data_store.h"
#include "hnsw_session.h"
#include "hnsw_types.h"
#include "lsh_sampler.h"
#include "result.h"

namespace lsmann {

HnswIndex::HnswIndex(const HnswOptions &options,
                     std::shared_ptr<DataStore> data_store,
                     std::shared_ptr<LshSampler> lsh_sampler)
    : options_(options), data_store_(data_store), lsh_sampler_(lsh_sampler),
      mL(1 / std::log(options_.M)) {
  assert(data_store != nullptr);
  assert(lsh_sampler != nullptr);
}

HnswIndex::~HnswIndex() = default;

Result<NodeId> HnswIndex::Insert(const Point &point) {
  NodeId node_id = next_node_id_.fetch_add(1, std::memory_order_relaxed);
  return Insert(node_id, point);
}

Result<NodeId> HnswIndex::Insert(NodeId node_id, const Point &point) {
  // dimension_ is determined when the first point is inserted.
  if (dimension_.load(std::memory_order_acquire) == 0) {
    std::unique_lock<std::mutex> lock(sampler_mutex_);
    if (dimension_.load(std::memory_order_relaxed) == 0) {
      std::random_device rd;
      std::mt19937_64 gen(rd());
      std::uniform_int_distribution<uint64_t> distrib(
          1, std::numeric_limits<uint64_t>::max());
      seed_ = distrib(gen);
      lsh_sampler_->Initialize(point.size(), seed_, options_.hash_bits);
      dimension_.store(point.size(), std::memory_order_release);
    }
  }

  if (dimension_.load(std::memory_order_acquire) != point.size()) {
    return IllegalArgument(
        std::format("Dimension mismatch: point has {}, system expects {}",
                    point.size(), dimension_.load(std::memory_order_relaxed)));
  }

  // Ensure next_node_id_ is always > max inserted ID (for mixed usage safety)
  NodeId current_next = next_node_id_.load(std::memory_order_relaxed);
  while (node_id >= current_next) {
    if (next_node_id_.compare_exchange_weak(current_next, node_id + 1,
                                            std::memory_order_relaxed)) {
      break;
    }
  }

  HnswSession session(&options_, data_store_);

  nodes_count_.fetch_add(1, std::memory_order_relaxed);
  int node_level = RandomLevel();

  RETURN_IF_ERROR(session.PutPoint(node_id, point));
  // set neighbors of level 0. we should do this in batch!!!
  RETURN_IF_ERROR(session.PutNeighbors(node_id, 0, {}));
  HashCode hash = lsh_sampler_->ComputeHash(point);
  lsh_sampler_->AddNodeHash(node_id, hash);
  LOG_IF_ERROR(session.PutHash(node_id, hash));

  if (node_level > 0) {
    nodes_.emplace(node_id, std::make_unique<MemoryNode>(node_level));
  }

  NodeId curr_ep = entry_point_.load(std::memory_order_acquire);
  int max_level = max_level_.load(std::memory_order_acquire);

  for (int level{max_level}; level > node_level; --level) {
    // 논문에서는 SearchLayer 함수를 이용해 구현되어 있지만, SearchLayer는 우선
    // 순위 큐등을 이용해 매우 복잡한 연산을 사용하기 때문에 단순한 greedy
    // search로는 적합하지 않다. 그래서 여기어서는 간단한 greedy search를 따로
    // 구현하였다.
    ASSIGN_OR_RETURN(curr_ep,
                     FindClosestNodeInLevel(session, point, curr_ep, level));
  }

  int start_level = std::min(max_level, node_level);
  std::vector<std::vector<NodeId>> incoming_updates(node_level + 1);

  // Phase 1: Create node and set outgoing edges
  for (int level{start_level}; level >= 0; --level) {
    std::vector<Candidate> candidates;
    RETURN_IF_ERROR(SearchLayer(session, point, curr_ep,
                                options_.ef_construction, level, candidates));
    std::vector<NodeId> neighbors;
    RETURN_IF_ERROR(SelectNeighbors(session, point, candidates, options_.M,
                                    level, neighbors));
    // add bidirectional connections from neighbors to q at layer lc
    // RETURN_IF_ERROR(PutNeighbors(session, node_id, level, neighbors));
    LOG_AND_CONTINUE_IF_NOT_FOUND(
        PutNeighbors(session, node_id, level, neighbors));
    incoming_updates[level] = neighbors;

    // next entry point for the next level
    if (!candidates.empty()) {
      curr_ep = candidates.front().node_id;
    }
  }

  // Commit Phase 1: Persist new node and its outgoing edges
  RETURN_IF_ERROR(session.Commit());

  // Update Global Entry Point (Visibility)
  if (node_level > max_level_.load(std::memory_order_relaxed)) {
    std::lock_guard<std::mutex> lock(entry_point_mutex_);
    if (node_level > max_level_.load(std::memory_order_relaxed)) {
      entry_point_.store(node_id, std::memory_order_release);
      max_level_.store(node_level, std::memory_order_release);
    }
  }

  // Phase 2: Link existing nodes to new node (Incoming edges)
  for (int level{start_level}; level >= 0; --level) {
    const auto &neighbors = incoming_updates[level];
    for (const auto &neighbor : neighbors) {
      // Add node_id to neighbor's neighbor list
      // Use HnswIndex::GetNeighbors to handle locks/L0 fetch correctly.
      std::vector<NodeId> updated_local;
      // ASSIGN_OR_RETURN(auto existing_ptr,
      //  GetNeighbors(session, neighbor, level));
      const std::vector<NodeId> *existing_ptr = nullptr;
      ASSIGN_OR_CONTINUE_IF_NOT_FOUND(existing_ptr,
                                      GetNeighbors(session, neighbor, level));
      updated_local = *existing_ptr;
      updated_local.push_back(node_id);
      // RETURN_IF_ERROR(PutNeighbors(session, neighbor, level, updated_local));
      LOG_AND_CONTINUE_IF_NOT_FOUND(
          PutNeighbors(session, neighbor, level, updated_local));

      // Check max M
      int mmax = level == 0 ? 2 * options_.M : options_.M;
      std::vector<NodeId> updated_shrunk;
      if (updated_local.size() > mmax) {
        ASSIGN_OR_RETURN(const auto point_ptr, session.GetPoint(neighbor));
        RETURN_IF_ERROR(SelectNeighbors(session, *point_ptr, updated_local,
                                        mmax, level, updated_shrunk));
        // RETURN_IF_ERROR(PutNeighbors(session, neighbor, level,
        // updated_shrunk));
        LOG_AND_CONTINUE_IF_NOT_FOUND(
            PutNeighbors(session, neighbor, level, updated_shrunk));
      }
    }
  }

  // Commit Phase 2: Persist links to new node
  RETURN_IF_ERROR(session.Commit());
  return node_id;
}

Result<std::vector<HnswIndex::Candidate>>
HnswIndex::Search(const Point &query, int K, int ef_search) {
  // empty graph
  if (next_node_id_.load(std::memory_order_relaxed) == 0) {
    return std::vector<Candidate>{};
  }

  // ef_search should be at least K
  ef_search = std::max(ef_search, K);

  HnswSession session(&options_, data_store_);

  NodeId entry_point = entry_point_.load(std::memory_order_relaxed);
  int max_level = max_level_.load(std::memory_order_relaxed);

  for (int level{max_level}; level > 0; --level) {
    ASSIGN_OR_RETURN(entry_point, FindClosestNodeInLevel(session, query,
                                                         entry_point, level));
  }

  std::vector<Candidate> candidates;
  RETURN_IF_ERROR(
      SearchLayer(session, query, entry_point, ef_search, 0, candidates, true));
  if (candidates.size() > K) {
    candidates.resize(K);
  }

  // NOTE: we do not session commit here since we are in Search()
  return candidates;
}

int HnswIndex::RandomLevel() const {
  thread_local std::mt19937 rng(std::random_device{}());
  std::uniform_real_distribution<double> dist(0.0, 1.0);
  double r = dist(rng);
  int level = static_cast<int>(-std::log(r) * mL);
  return std::min(level, kMaxLevel);
}

Result<NodeId> HnswIndex::FindClosestNodeInLevel(HnswSession &session,
                                                 const Point &point,
                                                 NodeId entry_point,
                                                 int level) {
  NodeId curr_node = entry_point;
  ASSIGN_OR_RETURN(float min_dist, GetDistance(session, point, curr_node));

  while (true) {
    bool improved = false;

    const std::vector<NodeId> *neighbors = nullptr;
    auto res_neighbors = GetNeighbors(session, curr_node, level);
    if (!res_neighbors) {
      if (res_neighbors.error().code == Error::Code::NotFound) {
        // Ignored NotFound: stop improving, return curr_node
        break;
      }
      return std::unexpected(res_neighbors.error());
    }
    neighbors = *res_neighbors;

    RETURN_IF_ERROR(session.PrefetchPoints(*neighbors)); // multiget
    for (const auto &neighbor : *neighbors) {
      float dist = 0.0f;
      ASSIGN_OR_CONTINUE_IF_NOT_FOUND(dist,
                                      GetDistance(session, point, neighbor));
      if (dist < min_dist) {
        // curr_node가 바뀌면 현재 레벨에서 탐색을 계속한다.물론 바뀐
        // 노드에서 이전 노드에 대한 탐색을 시도할 수 있지만 바뀐 노드의 거리가
        // 더 짧기 때문에 이전 노드로 되돌아갈 수는 없다.
        min_dist = dist;
        curr_node = neighbor;
        improved = true;
      }
    }

    if (!improved) {
      break;
    }
  }
  return curr_node;
}

Result<void> HnswIndex::SearchLayer(HnswSession &session, const Point &query,
                                    NodeId entry_point, int ef, int level,
                                    std::vector<Candidate> &candidates,
                                    bool in_search) {

  std::unordered_set<NodeId> visited; // v
  MinQueue<Candidate> candidate_pool; // C
  MaxQueue<Candidate> top_candidates; // W

  HashCode query_hash = 0;
  if (in_search && options_.use_sampling) {
    query_hash = lsh_sampler_->ComputeHash(query);
  }
  ASSIGN_OR_RETURN(float dist, GetDistance(session, query, entry_point));

  visited.insert(entry_point);
  candidate_pool.push({entry_point, dist});
  top_candidates.push({entry_point, dist});

  while (!candidate_pool.empty()) {
    Candidate candidate = candidate_pool.top();
    candidate_pool.pop();
    if (top_candidates.size() >= ef &&
        candidate.dist > top_candidates.top().dist) {
      break;
    }

    if (in_search && options_.use_sampling) {
      nodes_searched_++;
      int collisions =
          lsh_sampler_->ComputeCollisionsOfNode(candidate.node_id, query_hash);
      if (collisions < options_.sampling_threshold) {
        nodes_filtered_++;
        continue;
      }
    }

    // ASSIGN_OR_RETURN(const auto *neighbors,
    //                  GetNeighbors(session, candidate.node_id, level));
    const std::vector<NodeId> *neighbors = nullptr;
    ASSIGN_OR_CONTINUE_IF_NOT_FOUND(
        neighbors, GetNeighbors(session, candidate.node_id, level));
    RETURN_IF_ERROR(session.PrefetchPoints(*neighbors)); // Multiget
    for (const auto &neighbor : *neighbors) {
      if (visited.contains(neighbor)) {
        continue;
      }
      if (in_search && options_.use_sampling) {
        lsh_sampler_->RecordAccess(candidate.node_id, neighbor);
      }
      visited.insert(neighbor);
      float dist = 0.0f;
      ASSIGN_OR_CONTINUE_IF_NOT_FOUND(dist,
                                      GetDistance(session, query, neighbor));
      if (top_candidates.size() < ef || dist < top_candidates.top().dist) {
        candidate_pool.push({neighbor, dist});
        top_candidates.push({neighbor, dist});
        if (top_candidates.size() > ef) {
          top_candidates.pop();
        }
      }
    }
  }

  // MaxQ는 iterator를 이용해 순회할 수 없다. 뺑뺑이...
  candidates.clear();
  candidates.reserve(top_candidates.size());
  while (!top_candidates.empty()) {
    candidates.push_back(top_candidates.top());
    top_candidates.pop();
  }
  // MaxQueue는 가장 큰 거리의 노드를 먼저 pop한다.
  // 따라서 vector는 [Furthest ... Nearest]의 순서를 가지게 된다.
  // 따라서 [Nearest ... Furthest]로 정렬한다.
  std::reverse(candidates.begin(), candidates.end());
  return {};
}

Result<void> HnswIndex::SelectNeighbors(HnswSession &session,
                                        const Point &query,
                                        std::vector<Candidate> &candidates,
                                        int mmax, int level,
                                        std::vector<NodeId> &neighbors) {
  neighbors.clear();
  neighbors.reserve(mmax);

  std::vector<Candidate> discarded;
  discarded.reserve(mmax);

  // candidates는 거리에 따라 (Nearest ... Furthest) 순서로 소팅되어 있다.
  for (const auto &candidate : candidates) {
    if (neighbors.size() >= mmax) {
      break;
    }
    // RNG rule에 따라 candidate가 좋은 이웃이면 neighbors에 추가한다.
    bool good = true;
    const Point *point = nullptr;
    ASSIGN_OR_CONTINUE_IF_NOT_FOUND(point, session.GetPoint(candidate.node_id));
    for (const auto &neighbor : neighbors) {
      float dist = 0.0f;
      ASSIGN_OR_CONTINUE_IF_NOT_FOUND(dist,
                                      GetDistance(session, *point, neighbor));
      if (dist < candidate.dist) {
        good = false;
        break;
      }
    }
    if (good) {
      neighbors.push_back(candidate.node_id);
    } else if (discarded.size() < mmax) {
      discarded.push_back(candidate);
    }
  }

  // keepPrunedConnections
  if (neighbors.size() < mmax) {
    for (const auto &candidate : discarded) {
      if (neighbors.size() >= mmax) {
        break;
      }
      neighbors.push_back(candidate.node_id);
    }
  }

  return {};
}

Result<void> HnswIndex::SelectNeighbors(HnswSession &session,
                                        const Point &query,
                                        const std::vector<NodeId> &candidates,
                                        int mmax, int level,
                                        std::vector<NodeId> &neighbors) {
  std::vector<Candidate> candidate_pool;
  candidate_pool.reserve(candidates.size());
  for (const auto &node_id : candidates) {
    ASSIGN_OR_RETURN(float dist, GetDistance(session, query, node_id));
    candidate_pool.emplace_back(node_id, dist);
  }
  std::sort(candidate_pool.begin(), candidate_pool.end());
  return SelectNeighbors(session, query, candidate_pool, mmax, level,
                         neighbors);
}

Result<float> HnswIndex::GetDistance(HnswSession &session, const Point &query,
                                     NodeId node_id) const {
  ASSIGN_OR_RETURN(auto point, session.GetPoint(node_id));
  return lsmann::L2Distance(query, *point);
}

// Route GetNeighbors call to upper levels (nodes_) or Disk/Cache (session)
Result<const std::vector<NodeId> *>
HnswIndex::GetNeighbors(HnswSession &session, NodeId id, int level) {
  // Check session cache first (thread-local fast path)
  auto *cached = session.GetNeighbors(id, level);
  if (cached) {
    return cached;
  }

  // If not in cache (and level > 0), lock global node and copy to session cache
  // level 0 is handled inside session.GetNeighbors (fetches from DataStore)
  // so if we are here, it means level > 0 and miss.
  if (level > 0) {
    std::vector<NodeId> neighbors;
    bool found = false;
    {
      auto lock = LockNode(id);
      found = nodes_.if_contains(id, [&](const auto &pair) {
        neighbors = pair.second->levels[level - 1];
      });
    }
    if (!found) {
      std::string msg = std::format(
          "HnswIndex::GetNeighbors: Node {} not in hash map level {}", id,
          level);
      std::cerr << msg << std::endl;
      return NotFound(msg);
    }
    // Now we own the copy, put it in session cache (no lock needed on session)
    session.CacheNeighbors(id, level, neighbors);

    // Return pointer to the newly cached vector
    auto *new_cached = session.GetNeighbors(id, level);
    if (!new_cached) {
      std::string msg =
          std::format("HnswIndex::GetNeighbors: Verification Failed - Node {} "
                      "not found in cache level {} after insertion",
                      id, level);
      std::cerr << msg << std::endl;
      return NotFound(msg);
    }
    return new_cached;
  }

  // Should be unreachable for level 0 if session handles it correctly
  std::string msg = std::format(
      "HnswIndex::GetNeighbors: unreachable Node {} not found in level {}", id,
      level);
  std::cerr << msg << std::endl;

  return NotFound(std::format("Node {} not found", id));
}

Result<void> HnswIndex::PutNeighbors(HnswSession &session, NodeId id, int level,
                                     const std::vector<NodeId> &neighbors) {
  if (level == 0) {
    return session.PutNeighbors(id, level, neighbors);
  }
  if (level > 0) {
    bool found = false;
    {
      auto lock = LockNode(id);
      found = nodes_.if_contains(id, [&](const auto &pair) {
        pair.second->levels[level - 1] = neighbors;
      });
    }
    if (!found) {
      std::string msg = std::format(
          "HnswIndex::PutNeighbors: Node {} not found in hashmap level {}", id,
          level);
      std::cerr << msg << std::endl;
      return NotFound(msg);
    }
    return {};
  }
  return NotFound(std::format("HnswIndex::PutNeighbors: Node {} not found for "
                              "level  anywhere level = {}",
                              id, level));
}

std::lock_guard<std::mutex> HnswIndex::LockNode(NodeId id) {
  return std::lock_guard(node_locks_[id % kNumNodeLocks]);
}

// --- Persistence Implementation ---

Result<void> HnswIndex::SaveMetadata() {
  auto batch = data_store_->CreateBatch();
  batch->PutMeta("entry_point", entry_point_);
  batch->PutMeta("max_level", max_level_);
  batch->PutMeta("next_node_id", next_node_id_);
  batch->PutMeta("dimension", dimension_);
  batch->PutMeta("nodes_count", nodes_count_);
  batch->PutMeta("seed", seed_);
  return data_store_->WriteBatch(*batch);
}

Result<void> HnswIndex::LoadMetadata() {
  auto entry_res = data_store_->GetMeta("entry_point");
  if (entry_res)
    entry_point_ = *entry_res;

  auto level_res = data_store_->GetMeta("max_level");
  if (level_res)
    max_level_ = *level_res;

  auto next_res = data_store_->GetMeta("next_node_id");
  if (next_res)
    next_node_id_ = *next_res;

  auto dim_res = data_store_->GetMeta("dimension");
  if (dim_res)
    dimension_ = *dim_res;

  auto count_res = data_store_->GetMeta("nodes_count");
  if (count_res)
    nodes_count_ = *count_res;

  auto seed_res = data_store_->GetMeta("seed");
  if (seed_res)
    seed_ = *seed_res;

  return {};
}

Result<void> HnswIndex::Save(const std::string &index_file_path) {
  // 1. Commit Metadata to DataStore (Atomic)
  auto meta_result = SaveMetadata();
  if (!meta_result)
    return meta_result;

  // 2. Serialize Upper Layer Structure to File
  std::ofstream out(index_file_path, std::ios::binary);
  if (!out) {
    return IllegalArgument("Cannot open index file for writing: " +
                           index_file_path);
  }

  uint32_t magic = 0x484E5357; // "HNSW"
  out.write(reinterpret_cast<const char *>(&magic), sizeof(magic));

  // Count nodes present in RAM (nodes_ map)
  size_t count = 0;
  // phmap iteration is thread-safe for read? Yes, roughly, but let's assume
  // Save is blocking/locked. Ideally we should lock if concurrent inserts
  // happen. For now assuming Save is called when idle.
  nodes_.for_each([&](const auto &pair) { count++; });

  out.write(reinterpret_cast<const char *>(&count), sizeof(count));

  nodes_.for_each([&](const auto &pair) {
    NodeId id = pair.first;
    const auto &node = pair.second;

    out.write(reinterpret_cast<const char *>(&id), sizeof(NodeId));
    int level = node->level;
    out.write(reinterpret_cast<const char *>(&level), sizeof(int));

    // Serialize levels: vector<vector<NodeId>>
    // node->levels size is 'level'.
    for (const auto &layer_neighbors : node->levels) {
      size_t n_size = layer_neighbors.size();
      out.write(reinterpret_cast<const char *>(&n_size), sizeof(size_t));
      if (n_size > 0) {
        out.write(reinterpret_cast<const char *>(layer_neighbors.data()),
                  n_size * sizeof(NodeId));
      }
    }
  });

  return {};
}

Result<void> HnswIndex::Load(const std::string &index_file_path) {
  // Load Metadata
  auto meta_res = LoadMetadata();
  if (!meta_res) {
    // maybe empty database. just fallthrough.
  }

  // initialize LSH sampler
  if (dimension_ > 0) {
    assert(seed_ != 0);
    lsh_sampler_->Initialize(dimension_, seed_, options_.hash_bits);
    // Load Hashes
    data_store_->IterateHashes([this](NodeId id, HashCode hash) {
      lsh_sampler_->LoadNodeHash(id, hash);
    });
  }

  // Load Upper Layer Structure
  std::ifstream in(index_file_path, std::ios::binary);
  if (!in) {
    // If file missing, we retain Metadata but have empty RAM graph (Level 0
    // only). This is a valid state (Degraded Mode).
    return {};
  }

  uint32_t magic;
  in.read(reinterpret_cast<char *>(&magic), sizeof(magic));
  if (magic != 0x484E5357) {
    // corrupted. drop the index file. we have level 0 graph in db. fallback to
    // that.
    std::filesystem::remove(index_file_path);
    return {};
  }

  size_t count;
  in.read(reinterpret_cast<char *>(&count), sizeof(count));

  nodes_.clear(); // phmap clear
  nodes_.reserve(count);

  for (size_t i = 0; i < count; ++i) {
    NodeId id;
    int level;
    in.read(reinterpret_cast<char *>(&id), sizeof(id));
    in.read(reinterpret_cast<char *>(&level), sizeof(level));

    auto node = std::make_unique<MemoryNode>(level);

    for (int l = 0; l < level; ++l) {
      size_t n_size;
      in.read(reinterpret_cast<char *>(&n_size), sizeof(size_t));
      node->levels[l].resize(n_size);
      if (n_size > 0) {
        in.read(reinterpret_cast<char *>(node->levels[l].data()),
                n_size * sizeof(NodeId));
      }
    }
    nodes_.emplace(id, std::move(node));
  }

  return {};
}

} // namespace lsmann