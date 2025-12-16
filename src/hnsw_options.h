#ifndef LSM_ANN_HNSW_OPTIONS_H
#define LSM_ANN_HNSW_OPTIONS_H

#include <cstddef>
namespace lsmann {

// HnswIndex의 옵션
//
// 이 옵션들을 설정하여 HnswIndex의 구조와 삽입/탐색 성능에 영향을 미친 수 있다.
// 탐색 옵션인 ef_search는 여기에 포함하지 않과 Search()에 파라미터로 전달한다.
//
// 옵션 값은 HnswIndex 사용 목적에 따라 설정야 하는데 다음과 같은 예시를 생각해
// 볼 수 있다.
//   * 우선 순위: 가능한 가장 높은 리콜 달성 (> 99%)
//     * 높은 M: 32 또는 64
//     * 높은 ef_construction: 400+
//     * 높은 ef_search: 500+
//     -> 메모리를 더 많이 사용하고, 인덱스 빌드와 탐색 시간이 길어진다.
//   * 우선 순위: 가능한 가장 빠른 탐색 시간
//     * 낮은 M: 8 ~ 12
//     * ef_construction: 그래도 쓸만한 그래프를 만드려면 100~200 정도
//     * 낮은 ef_search: 탐색 객수인 k와 가까운 값
//     -> 정확도와 리콜이 낮아진다.
// 따라서 메모리 사용량, 인덱스 빌드 시간, 탐색 시간, 정확도와 리콜을 고려하여
// 파라미터를 결정한다. 일반적인 시작 값은 M = 16, ef_construction = 200,
// ef_search = 100 이다. 이 값을 옵션의 기본값으로 설정하였다.
struct HnswOptions {
  // 각 레이어 마다 노드가 가질 수 있는 최대 이웃의 갯수.
  //
  // M이 커질 수록 정확도(recall)가 올라가지만, 메모리 사용량과 인덱스 빌드
  // 시간이 증가한다. 일반적으로 10~20 사이의 값을 사용하는데, 종종 16으로
  // 설정한다.
  // [HNSW] paper에는 이외에도 Mmax, Max0와 같은 파라미터를 볼 수 있는데, 많은
  // 구현에서 Mmax = M, Mmax0 = 2 * M으로 설정한다. 이 구현에서는 이 관례를
  // 따라 M만 옵션으로 설정하였다.
  int M{16};

  // 인덱스 생성 단계에서 탐색할 가까운 이웃의 갯수.
  //
  // ef_construction이 커질수록 정확도(recall)가 올라가지만, 인덱스 빌드 시간이
  // 증가한다. 일반적으로 100~400 사이의 값을 사용한다. 일반적으로 M 두배 이상의
  // 훨씬 큰 값으로 설정해야만 한다.
  int ef_construction{200};

  // LSH 샘플러의 hash_bits 크기
  //
  // hash_bits가 커질수록 정확도(recall)가 올라가지만, 메모리 사용량과 인덱스
  // 빌드 시간이 증가한다. 현재 구현에서 최대값은 64이다.
  size_t hash_bits{64};

  // LSH 샘플러를 사용할 때 다음 탐색에 포함되기 위한 해쉬 충돌의 갯수.
  //
  // 이 갯수보다 작으면 이웃 노드로의 탐색을 중단한다. 이 값이 낮으면 더 많은
  // 이웃들이 탐색에 포함되어 탐색 시간은 늘어나지만 정확도(recall)이 올라가고,
  // 높으면 많은 이웃들이 탐색에서 제외되어 탐색 시간은 줄어들지만 정확도는
  // 떨어지게 된다. 논문 [2]의 T SimHash에 해당한다.
  int sampling_threshold{32};

  // HnswIndex에서 탐색을 할 때, LSH 샘플러를 사용할지 여부.
  //
  bool use_sampling{false};

  // DataStore에 쓰기 작업을 할 때 WriteBatch를 사용할지 여부.
  //
  // WriteBatch를 사용하면 여러 쓰기 작업을 한 번에 처리할 수 있어 성능이
  // 향상된다. 하지만 WriteBatch를 사용할 때는 반드시 HnswSession::Commit()을
  // 호출하여 WriteBatch를 커밋해야 한다.
  bool use_batch{false};

  // DataStore에 포인트 데이터를 읽어올 때 MultiGet를 사용할지 여부.
  //
  // 이 옵션을 설정하면 이웃의 포인트 데이터를 읽을 때 MultiGet을 이용해서
  // 한번에 여러 데이터를 가져오려고 시도한다. HnswSession::PrefetchPoints()에서
  // 이 플래그가 설정되어 있으면, MultiGet으로 포인터 데이터를 가져와 캐쉬에
  // 저장한다. 다음에 불리는 포인트 데이터 요청은 캐쉬에서 처리하므로 데이터
  // 베이스 접근을 줄일 수 있다.
  bool use_multiget{false};
};

} // namespace lsmann

#endif // LSM_ANN_HNSW_OPTIONS_H
