#ifndef LSM_ANN_L2_DISTANCE_H
#define LSM_ANN_L2_DISTANCE_H

#include "hnsw_types.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define USE_AVX2
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define USE_NEON
#endif

namespace lsmann {

#ifdef USE_AVX2

inline float L2Distance(const Point &a, const Point &b) {
  const float *pA = a.data();
  const float *pB = b.data();
  size_t dim = a.size();

  __m256 sum_vec = _mm256_setzero_ps();
  size_t i = 0;
  for (; i + 8 <= dim; i += 8) {
    __m256 vA = _mm256_loadu_ps(pA + i);
    __m256 vB = _mm256_loadu_ps(pB + i);
    __m256 diff = _mm256_sub_ps(vA, vB);
    sum_vec = _mm256_fmadd_ps(diff, diff, sum_vec);
  }

  // Horizontal Sum (AVX2 specific reduction)
  __m128 sum_low = _mm256_castps256_ps128(sum_vec);
  __m128 sum_high = _mm256_extractf128_ps(sum_vec, 1);
  __m128 sum128 = _mm_add_ps(sum_low, sum_high);
  __m128 h_sum = _mm_hadd_ps(sum128, sum128);
  h_sum = _mm_hadd_ps(h_sum, h_sum);
  float total_dist = _mm_cvtss_f32(h_sum);

  for (; i < dim; ++i) {
    float diff = pA[i] - pB[i];
    total_dist += diff * diff;
  }
  return total_dist;
}

#elif defined(USE_NEON)

inline float L2Distance(const Point &a, const Point &b) {
  const float *pA = a.data();
  const float *pB = b.data();
  size_t dim = a.size();
  size_t i = 0;

  float32x4_t sum_vec = vdupq_n_f32(0.0f);
  for (; i + 4 <= dim; i += 4) {
    float32x4_t vA = vld1q_f32(pA + i);
    float32x4_t vB = vld1q_f32(pB + i);
    float32x4_t diff = vsubq_f32(vA, vB);
    sum_vec = vfmaq_f32(sum_vec, diff, diff);
  }

  float total_dist = vaddvq_f32(sum_vec);

  for (; i < dim; ++i) {
    float diff = pA[i] - pB[i];
    total_dist += diff * diff;
  }
  return total_dist;
}

#else

// [구현 1] Scalar (기본 구현 - 모든 플랫폼 호환)
inline float L2Distance(const Point &a, const Point &b) {
  float sum = 0.0f;
  size_t dim = a.size();
  for (size_t i = 0; i < dim; ++i) {
    float diff = a[i] - b[i];
    sum += diff * diff;
  }
  return sum;
}

#endif

} // namespace lsmann

#endif // LSM_ANN_L2_DISTANCE_H
