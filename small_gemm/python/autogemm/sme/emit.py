"""
Emit C++ source for the generated SME micro-kernel.

Implementation strategy:
- Use SME streaming mode + ZA matrix accumulation.
- Load A with SVE gather (row-stride), load B contiguously.
- Accumulate with `fmopa` into `ZA`.
- Move rows between `ZA` and `Z` registers with `mova`, then store.
"""

from .codegen import DATA_BYTE


def laf_asm_code(M, N, K, lda, ldb, ldc, UNROLL_K=8, NR_MAIN=4, with_bias=0):
    # UNROLL_K / NR_MAIN are accepted for CLI compatibility for now.
    # This SME backend uses runtime VL (cntw) and loops to handle any M/N/K.
    _ = (UNROLL_K, NR_MAIN)

    # NOTE:
    # - p0: row predicate (M dimension within current block)
    # - p1: col predicate (N dimension within current block)
    # - ZA is used as the accumulator tile.
    #
    # A gather addressing (row-major, element offsets):
    #   offs[i] = (m + i) * lda + k
    #   ld1w zA.s, p0/z, [A, offs, lsl #2]
    #
    # B contiguous load:
    #   ptr = B + (k * ldb + n) * 4
    #   ld1w zB.s, p1/z, [ptr]
    #
    # Accumulate:
    #   fmopa za0.s, p0/m, p1/m, zA.s, zB.s
    #
    # Store:
    #   mova zTmp.s, p1/m, za0h.s[wRow, 0]
    #   st1w zTmp.s, p1, [Cptr]
    code_str = f"""
  asm volatile(
    "smstart sm                                \\n"
    "cntw    x20                               \\n"  // VL in 32-bit lanes

    "mov     x21, #0                           \\n"  // m = 0
  "1:                                          \\n"
    "cmp     x21, #{M}                         \\n"
    "b.ge    9f                                \\n"

    "mov     x22, #0                           \\n"  // n = 0
  "2:                                          \\n"
    "cmp     x22, #{N}                         \\n"
    "b.ge    8f                                \\n"

    // remM = min(M - m, VL)
    "mov     x10, #{M}                         \\n"
    "sub     x10, x10, x21                     \\n"
    "cmp     x10, x20                          \\n"
    "csel    x24, x10, x20, lt                 \\n"  // remM

    // remN = min(N - n, VL)
    "mov     x11, #{N}                         \\n"
    "sub     x11, x11, x22                     \\n"
    "cmp     x11, x20                          \\n"
    "csel    x25, x11, x20, lt                 \\n"  // remN

    "whilelt p0.s, xzr, x24                    \\n"
    "whilelt p1.s, xzr, x25                    \\n"

    // Initialize accumulator tile ZA
"""
    if with_bias:
        code_str += f"""
    "mov     x26, #0                           \\n"  // r = 0
  "3:                                          \\n"
    "cmp     x26, x24                          \\n"
    "b.ge    4f                                \\n"
    "add     x12, x21, x26                     \\n"  // row = m + r
    "madd    x13, x12, %x[ldc], x22            \\n"  // (row*ldc + n)
    "add     x14, %x[C], x13, lsl #2           \\n"
    "ld1w    z0.s, p1/z, [x14]                 \\n"
    "mova    za0h.s[w26, 0], p1/m, z0.s        \\n"
    "add     x26, x26, #1                      \\n"
    "b       3b                                \\n"
  "4:                                          \\n"
"""
    else:
        code_str += """
    "zero    za                                \\n"
"""

    code_str += f"""
    // k loop
    "mov     x23, #0                           \\n"  // k = 0
  "5:                                          \\n"
    "cmp     x23, #{K}                         \\n"
    "b.ge    6f                                \\n"

    // z1 = lane_id (0..VL-1)
    "index   z1.s, #0, #1                      \\n"
    // z1 = (m + lane_id)
    "add     z1.s, z1.s, w21                   \\n"
    // z1 = (m + lane_id) * lda
    "mul     z1.s, z1.s, %w[lda]               \\n"
    // z1 = (m + lane_id) * lda + k
    "add     z1.s, z1.s, w23                   \\n"
    // z2 = A[m: , k] (gather)
    "ld1w    z2.s, p0/z, [%x[A], z1.s, lsl #2] \\n"

    // x15 = k * ldb + n
    "madd    x15, x23, %x[ldb], x22            \\n"
    "add     x15, %x[B], x15, lsl #2           \\n"
    // z3 = B[k, n:]
    "ld1w    z3.s, p1/z, [x15]                 \\n"

    // ZA += A_col outer B_row
    "fmopa   za0.s, p0/m, p1/m, z2.s, z3.s     \\n"

    "add     x23, x23, #1                      \\n"
    "b       5b                                \\n"
  "6:                                          \\n"

    // Store ZA -> C
    "mov     x26, #0                           \\n"  // r = 0
  "7:                                          \\n"
    "cmp     x26, x24                          \\n"
    "b.ge    7f_end                            \\n"
    "add     x12, x21, x26                     \\n"  // row = m + r
    "madd    x13, x12, %x[ldc], x22            \\n"  // (row*ldc + n)
    "add     x14, %x[C], x13, lsl #2           \\n"
    "mova    z0.s, p1/m, za0h.s[w26, 0]        \\n"
    "st1w    z0.s, p1, [x14]                   \\n"
    "add     x26, x26, #1                      \\n"
    "b       7b                                \\n"
  "7f_end:                                     \\n"

    // n += VL
    "add     x22, x22, x20                     \\n"
    "b       2b                                \\n"

  "8:                                          \\n"
    // m += VL
    "add     x21, x21, x20                     \\n"
    "b       1b                                \\n"

  "9:                                          \\n"
    "smstop  sm                                \\n"
    :
    : [A]"r"(A),
      [B]"r"(B),
      [C]"r"(C),
      [lda]"r"(lda),
      [ldb]"r"(ldb),
      [ldc]"r"(ldc)
    : "cc", "memory",
      "x10", "x11", "x12", "x13", "x14", "x15",
      "x20", "x21", "x22", "x23", "x24", "x25", "x26",
      "z0", "z1", "z2", "z3",
      "za"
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

