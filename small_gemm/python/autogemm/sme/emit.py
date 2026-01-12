"""
Emit C++ source for the generated SME micro-kernel.

Implementation strategy (current):
- Reuse the existing SVE micro-kernel body (Z/P registers).
- Wrap the inline asm block with SMSTART/SMSTOP to enter/leave streaming mode,
  making the generated kernel runnable as an "SME kernel".
"""

from .codegen import CONST_UNROLL_LANE, DATA_BYTE, RBSA, SIMD_LANE, n_dim_func_asm


def laf_asm_code(M, N, K, lda, ldb, ldc, UNROLL_K=8, NR_MAIN=4, with_bias=0):
    assert UNROLL_K % (2 * CONST_UNROLL_LANE) == 0
    assert UNROLL_K >= 4
    assert NR_MAIN == 3 or NR_MAIN == 4 or NR_MAIN == 5

    (
        NR_MAIN_LOOPS,
        NR_REMAIN,
        NR_REMAIN_LOOPS,
        NR_MAIN_MR_MAIN,
        NR_MAIN_MR_MAIN_LOOPS,
        NR_MAIN_MR_REMAIN,
        NR_MAIN_MR_REMAIN_LOOPS,
        NR_REMAIN_MR_MAIN,
        NR_REMAIN_MR_MAIN_LOOPS,
        NR_REMAIN_MR_REMAIN,
        NR_REMAIN_MR_REMAIN_LOOPS,
    ) = RBSA(M, N, NR_MAIN)

    code_str = ""
    code_str += f"""
  asm volatile(
    "smstart sm                              \\n"
    "prfm    PLDL1KEEP, [%[A], #64]          \\n"
    "prfm    PLDL1KEEP, [%[B], #64]          \\n"
    "lsl\t   %[lda], %[lda], #2              \\n"
    "lsl\t   %[ldb], %[ldb], #3              \\n"
    "lsl\t   %[ldc], %[ldc], #2              \\n"
    "mov     x21, %[A]                       \\n"
    "mov     x24, %[C]                       \\n"
"""

    if NR_MAIN_LOOPS:
        code_str += n_dim_func_asm(
            min(N, SIMD_LANE * NR_MAIN * NR_MAIN_LOOPS),
            K,
            UNROLL_K,
            NR_MAIN,
            NR_MAIN_LOOPS,
            NR_MAIN_MR_MAIN,
            NR_MAIN_MR_MAIN_LOOPS,
            NR_MAIN_MR_REMAIN,
            NR_MAIN_MR_REMAIN_LOOPS,
            with_bias,
        )

    if NR_REMAIN_LOOPS:
        if NR_MAIN_LOOPS:
            code_str += f"    \"mov     x21, %[A]                 \\n\"\n"
            code_str += f"    \"add     %[B], %[B], #{NR_MAIN * SIMD_LANE * DATA_BYTE}                 \\n\"\n"
            code_str += f"    \"add     %[C], %[C], #{NR_MAIN * SIMD_LANE * DATA_BYTE}                 \\n\"\n"
            code_str += f"    \"mov     x24, %[C]                 \\n\"\n"
        code_str += n_dim_func_asm(
            N - SIMD_LANE * NR_MAIN * NR_MAIN_LOOPS,
            K,
            UNROLL_K,
            NR_REMAIN,
            NR_REMAIN_LOOPS,
            NR_REMAIN_MR_MAIN,
            NR_REMAIN_MR_MAIN_LOOPS,
            NR_REMAIN_MR_REMAIN,
            NR_REMAIN_MR_REMAIN_LOOPS,
            with_bias,
        )

    code_str += f"""
    "smstop  sm                              \\n"
    : [A]"=r"(A),
      [B]"=r"(B),
      [C]"=r"(C),
      [lda]"=r"(lda),
      [ldb]"=r"(ldb),
      [ldc]"=r"(ldc)
    : "0"(A),
      "1"(B),
      "2"(C),
      "3"(lda),
      "4"(ldb),
      "5"(ldc)
    : "cc", "memory" """
    for i in range(6, 29):
        if i == 18:
            continue
        code_str += f', "x{i}"'
    code_str += "\n                      "
    for i in range(32):
        code_str += f', "z{i}"'
    code_str += f"""
  );
"""
    return code_str


def gemm_MxKxN_impl(M, K, N, lda, ldb, ldc, uniq_id, repeat, UNROLL_K, NR_MAIN):
    """Emit C++ code for gemm impl."""
    cc_code = f"""
#ifndef __SGEMM_KERNEL_H
#define __SGEMM_KERNEL_H
#endif
#include <cmath>
#include <cstring>
#include <cassert>
#include <cstdlib>
#include <cstdio>
#include "./test.h"
#include "./timer.h"

namespace laf {{
void small_gemm(const float *A, const float *B, float *C, int lda, int ldb, int ldc) {{
"""
    cc_code += laf_asm_code(M, N, K, lda, ldb, ldc, UNROLL_K, NR_MAIN, with_bias=0)
    cc_code += f"""
}}
void small_gemm_with_bias(const float *A, const float *B, float *C, int lda, int ldb, int ldc) {{
"""
    cc_code += laf_asm_code(M, N, K, lda, ldb, ldc, UNROLL_K, NR_MAIN, with_bias=1)
    cc_code += f"""
}}
}}

extern "C" int gemm_{M}x{K}x{N}_{lda}_{ldb}_{ldc}_xsmm_{uniq_id}(const float *A, const float *B, float *C, int lda, int ldb, int ldc){{
  laf::small_gemm(A, B, C, lda, ldb, ldc);
  return 0;
}}

extern "C" int gemm_{M}x{K}x{N}_{lda}_{ldb}_{ldc}_xsmm_with_bias_{uniq_id}(const float *A, const float *B, float *C, int lda, int ldb, int ldc){{
  laf::small_gemm_with_bias(A, B, C, lda, ldb, ldc);
  return 0;
}}

void* _mm_malloc(size_t align, size_t sz)
{{
  void *ptr;
  int alloc_result = posix_memalign(&ptr, align, sz);
  if(alloc_result != 0)
  {{
    return NULL;
  }}
  return ptr;
}}

int main() {{
  #define M {M}
  #define N {N}
  #define K {K}

  #define lda {lda}
  #define ldb {ldb}
  #define ldc {ldc}

  float *A = static_cast<float*>(_mm_malloc(64, M * lda * sizeof(float)));
  float *B = static_cast<float*>(_mm_malloc(64, K * ldb * sizeof(float)));
  float *C = static_cast<float*>(_mm_malloc(64, M * ldc * sizeof(float)));
  float *refC = static_cast<float*>(_mm_malloc(64, M * ldc * sizeof(float)));
  float *ourC = static_cast<float*>(_mm_malloc(64, M * ldc * sizeof(float)));

  test_utils::init(A, M * lda);
  test_utils::init(B, K * ldb);
  test_utils::init(C, M * ldc);

  int n_warming = 20;
  int n_loops = {repeat};

  for (int i = 0; i < n_warming; ++i) {{
    laf::small_gemm(A, B, C, lda, ldb, ldc);
  }}

  Timer t;
  for (int i = 0; i < n_loops; ++i) {{
    laf::small_gemm(A, B, C, lda, ldb, ldc);
  }}

  float latency = t.getTime();
  float gflops = M * N * K * 2 / latency * n_loops / 1000000;
  printf("Version xsmm_asm_sme, M: %d, N: %d, K: %d, perf: %.2f gflops, latency: %.6f ms\\n", M, N, K, gflops, latency / n_loops);

  Timer t_1;
  for (int i = 0; i < n_loops; ++i) {{
    laf::small_gemm_with_bias(A, B, C, lda, ldb, ldc);
  }}

  latency = t_1.getTime();
  gflops = M * N * K * 2 / latency * n_loops / 1000000;
  printf("Version xsmm_asm_sme_with_bias, M: %d, N: %d, K: %d, perf: %.2f gflops, latency: %.6f ms\\n", M, N, K, gflops, latency / n_loops);

  bool ACC = false;
  test_utils::gemm_ref(A, B, refC, M, N, K, lda, ldb, ldc, ACC);
  laf::small_gemm(A, B, ourC, lda, ldb, ldc);
  if (!test_utils::is_same_matrix(refC, ourC, M, N, ldc, 1e-5, 1e-5)) {{
    int idx = test_utils::diff_index(refC, ourC, M, N, ldc, 1e-5, 1e-5);
    printf("ERROR: M=%d, N=%d, K=%d, lda=%d, ldb=%d, ldc=%d, ACC=%d, ref[%d]=%.6f, our[%d]=%.6f\\n",
           M, N, K, lda, ldb, ldc, ACC, idx, refC[idx], idx, ourC[idx]);
  }} else {{
    //printf("0------passed\\n");
  }}

  for (int i = 0; i < M; ++i) {{
    for (int j = 0; j < N; ++j) {{
      float c = 10.0f * rand() / RAND_MAX;
      refC[i * ldc + j] = c;
      ourC[i * ldc + j] = c;
    }}
  }}
  ACC = true;
  test_utils::gemm_ref(A, B, refC, M, N, K, lda, ldb, ldc, ACC);
  laf::small_gemm_with_bias(A, B, ourC, lda, ldb, ldc);
  if (!test_utils::is_same_matrix(refC, ourC, M, N, ldc, 1e-5, 1e-5)) {{
    int idx = test_utils::diff_index(refC, ourC, M, N, ldc, 1e-5, 1e-5);
    printf("ERROR: M=%d, N=%d, K=%d, lda=%d, ldb=%d, ldc=%d, ACC=%d, ref[%d]=%.6f, our[%d]=%.6f\\n",
           M, N, K, lda, ldb, ldc, ACC, idx, refC[idx], idx, ourC[idx]);
  }} else {{
    //printf("1------passed\\n");
  }}

  free(A);
  A=NULL;
  free(B);
  B=NULL;
  free(C);
  C=NULL;
  free(refC);
  refC=NULL;
  free(ourC);
  ourC=NULL;
}}
"""
    return cc_code

