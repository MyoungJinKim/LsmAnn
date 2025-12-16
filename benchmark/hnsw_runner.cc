/**
 * main.cpp
 * HNSW Index Benchmark & Verification Tool
 * * Usage:
 * 1. Random Mode: ./hnsw_runner --random <count> <dimension>
 * 2. File Mode:   ./hnsw_runner --file <path_to_fvecs> [max_load_count]
 */

#include <chrono>
#include <cstring> // for strcmp
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

// 사용자 정의 헤더 (같은 디렉토리에 위치해야 함)
#include "hnsw_debugger.h"
#include "hnsw_index.h"
#include "lsh_sampler.h"
#include "memory_data_store.h"

using namespace lsmann;

// --- 1. 유틸리티 함수: 데이터 로더 및 생성기 ---

// [A] fvecs 파일 읽기
auto ReadFvecs(const std::string &filename, size_t max_elements = 0)
    -> std::vector<std::vector<float>> {
  std::ifstream input(filename, std::ios::binary);
  if (!input.is_open()) {
    std::cerr << "Error: Could not open file " << filename << std::endl;
    return {};
  }

  std::vector<std::vector<float>> data;

  while (!input.eof()) {
    int dim;
    input.read(reinterpret_cast<char *>(&dim), sizeof(int));
    if (input.gcount() != sizeof(int))
      break;

    std::vector<float> vec(dim);
    input.read(reinterpret_cast<char *>(vec.data()), dim * sizeof(float));
    if (input.gcount() != static_cast<std::streamsize>(dim * sizeof(float)))
      break;

    data.push_back(std::move(vec));

    if (max_elements > 0 && data.size() >= max_elements)
      break;
  }

  std::cout << "-> Loaded " << data.size() << " vectors from file."
            << std::endl;
  return data;
}

// [B] 랜덤 데이터 생성
auto GenerateRandomData(size_t count, int dim)
    -> std::vector<std::vector<float>> {
  std::cout << "-> Generating " << count << " random vectors (" << dim
            << "d)..." << std::endl;

  std::vector<std::vector<float>> data;
  data.reserve(count);

  std::mt19937 rng(42); // 고정 시드 (재현성 위해)
  std::uniform_real_distribution<float> dist(0.0f, 1.0f);

  for (size_t i = 0; i < count; ++i) {
    std::vector<float> vec(dim);
    for (int d = 0; d < dim; ++d) {
      vec[d] = dist(rng);
    }
    data.push_back(std::move(vec));
  }
  return data;
}

// --- 2. 벤치마크 및 검증 로직 ---

void RunBenchmark(const std::vector<std::vector<float>> &dataset, int M,
                  int ef_construction) {
  if (dataset.empty()) {
    std::cerr << "Error: Dataset is empty." << std::endl;
    return;
  }

  HnswOptions options;
  options.M = M;
  options.ef_construction = ef_construction;

  int dim = dataset[0].size();

  // 1. 인덱스 생성
  std::cout << "\n[Step 1] Building HNSW Graph (M=" << M << ", Dim=" << dim
            << ", ef_construction=" << ef_construction << ")" << std::endl;
  auto store = std::make_shared<MemoryDataStore>();
  HnswIndex index(options, store, std::make_shared<LshSampler>());

  auto start_build = std::chrono::high_resolution_clock::now();

  size_t total = dataset.size();
  size_t step = std::max((size_t)1, total / 20); // 5% 마다 점 출력

  for (size_t i = 0; i < total; ++i) {
    auto result = index.Insert(dataset[i]);
    if (!result) {
      std::cerr << "Insert failed at index " << i << ": "
                << result.error().message << std::endl;
      return;
    }

    if (i % step == 0)
      std::cout << "." << std::flush;
  }
  std::cout << " Done!" << std::endl;

  auto end_build = std::chrono::high_resolution_clock::now();
  auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(
      end_build - start_build);

  std::cout << "-> Build Time: " << duration.count() / 1000.0 << " seconds ("
            << (total * 1000.0 / duration.count()) << " QPS)" << std::endl;

  // 2. 건강 검진 (Debugger)
  std::cout << "\n[Step 2] Running Diagnostics..." << std::endl;
  HnswDebugger debugger(index);

  // 데이터 개수에 따라 샘플링 크기 조절 (최대 500개)
  int sample_size = std::min((int)total, 500);
  debugger.RunHealthCheck(sample_size);
}

void PrintUsage(const char *prog_name) {
  std::cout << "Usage:" << std::endl;
  std::cout << "  Random Mode: " << prog_name
            << " --random <count> <dimension> [M] [ef_construction]"
            << std::endl;
  std::cout << "  File Mode:   " << prog_name
            << " --file <fvecs_path> [max_elements] [M] [ef_construction]"
            << std::endl;
  std::cout << "Example:" << std::endl;
  std::cout << "  " << prog_name << " --random 10000 128 16 100" << std::endl;
  std::cout << "  " << prog_name << " --file sift/sift_base.fvecs 50000 16 100"
            << std::endl;
}

// --- 3. 메인 엔트리 ---

int main(int argc, char *argv[]) {
  if (argc < 2) {
    PrintUsage(argv[0]);
    return 1;
  }

  std::vector<std::vector<float>> dataset;
  std::string mode = argv[1];
  int M = 16;                // Default
  int ef_construction = 100; // Default

  try {
    if (mode == "--random") {
      if (argc < 4) {
        std::cerr << "Error: Missing arguments for random mode.\n";
        PrintUsage(argv[0]);
        return 1;
      }
      size_t count = std::stoul(argv[2]);
      int dim = std::stoi(argv[3]);

      if (argc >= 5)
        M = std::stoi(argv[4]);
      if (argc >= 6)
        ef_construction = std::stoi(argv[5]);

      dataset = GenerateRandomData(count, dim);

    } else if (mode == "--file") {
      if (argc < 3) {
        std::cerr << "Error: Missing file path.\n";
        PrintUsage(argv[0]);
        return 1;
      }
      std::string path = argv[2];
      if (!std::filesystem::exists(path)) {
        std::cerr << "Error: File '" << path << "' does not exist."
                  << std::endl;
        return 1;
      }

      size_t max_count = 0;
      if (argc >= 4) {
        max_count = std::stoul(argv[3]);
      }

      if (argc >= 5)
        M = std::stoi(argv[4]);
      if (argc >= 6)
        ef_construction = std::stoi(argv[5]);

      dataset = ReadFvecs(path, max_count);

    } else {
      std::cerr << "Error: Unknown option '" << mode << "'\n";
      PrintUsage(argv[0]);
      return 1;
    }

    // 공통 실행 로직
    RunBenchmark(dataset, M, ef_construction);

  } catch (const std::exception &e) {
    std::cerr << "Runtime Error: " << e.what() << std::endl;
    return 1;
  }

  return 0;
}
