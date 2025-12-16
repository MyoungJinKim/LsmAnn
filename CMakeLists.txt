cmake_minimum_required(VERSION 3.24)
project(LsmAnn VERSION 0.0.1 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Threads REQUIRED)
find_package(RocksDB REQUIRED)

add_library(LsmAnn)
target_sources(LsmAnn
  PRIVATE
    src/data_store.h
    src/hnsw_index.h
    src/hnsw_index.cc
    src/hnsw_options.h
    src/hnsw_session.h
    src/hnsw_session.cc
    src/hnsw_types.h
    src/index.h
    src/index.cc
    src/L2_distance.h
    src/memory_data_store.h
    src/memory_data_store.cc
    src/result.h
    src/rocksdb_coding.h
    src/rocksdb_coding.cc
    src/rocksdb_context.h
    src/rocksdb_context.cc
    src/rocksdb_data_store.h
    src/rocksdb_data_store.cc
    src/lsh_sampler.h
    src/lsh_sampler.cc
    src/reorder_engine.h
    src/reorder_engine.cc
)
target_include_directories(LsmAnn PUBLIC src)
target_include_directories(LsmAnn PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/lib/phm)
target_link_libraries(LsmAnn PUBLIC RocksDB::rocksdb-shared PRIVATE Threads::Threads)

add_executable(hnsw_runner 
  benchmark/hnsw_debugger.h
  benchmark/hnsw_runner.cc
)
target_include_directories(hnsw_runner PRIVATE src)
target_compile_options(hnsw_runner PRIVATE -std=c++23 -O3)
target_link_libraries(hnsw_runner PRIVATE LsmAnn)

# Benchmark Batch Write
add_executable(benchmark_batch_write benchmark/benchmark_batch_write.cc)
target_include_directories(benchmark_batch_write PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(benchmark_batch_write PRIVATE LsmAnn RocksDB::rocksdb-shared)

# Benchmark MultiGet Insert
add_executable(benchmark_multiget_insert benchmark/benchmark_multiget_insert.cc)
target_include_directories(benchmark_multiget_insert PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(benchmark_multiget_insert PRIVATE LsmAnn RocksDB::rocksdb-shared)

# Benchmark MultiGet Search
add_executable(benchmark_multiget_search benchmark/benchmark_multiget_search.cc)
target_include_directories(benchmark_multiget_search PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(benchmark_multiget_search PRIVATE LsmAnn RocksDB::rocksdb-shared)

# HNSW Graph Builder
add_executable(build_hnsw_graph benchmark/build_hnsw_graph.cc)
target_include_directories(build_hnsw_graph PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(build_hnsw_graph PRIVATE LsmAnn RocksDB::rocksdb-shared)

# HNSW Query Benchmark
add_executable(query_hnsw_graph benchmark/query_hnsw_graph.cc)
target_include_directories(query_hnsw_graph PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(query_hnsw_graph PRIVATE LsmAnn RocksDB::rocksdb-shared)

# HNSW Graph Printer
add_executable(print_hnsw_graph benchmark/print_hnsw_graph.cc)
target_include_directories(print_hnsw_graph PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(print_hnsw_graph PRIVATE LsmAnn RocksDB::rocksdb-shared)

# Benchmark Sampling
add_executable(benchmark_sampling benchmark/benchmark_sampling.cc)
target_include_directories(benchmark_sampling PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(benchmark_sampling PRIVATE LsmAnn RocksDB::rocksdb-shared)

# Benchmark Reorder
add_executable(benchmark_reorder benchmark/benchmark_reorder.cc)
target_include_directories(benchmark_reorder PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(benchmark_reorder PRIVATE LsmAnn RocksDB::rocksdb-shared)

enable_testing()
find_package(GTest REQUIRED)

add_executable(LsmAnnTest 
  test/hnsw_index_test.cc
  test/persistence_test.cc
  test/lsh_sampler_test.cc
)
target_include_directories(LsmAnnTest PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(LsmAnnTest PRIVATE LsmAnn GTest::gtest_main)

include(GoogleTest)
gtest_discover_tests(LsmAnnTest)