"""
SME micro-kernel codegen.

For now this reuses the existing SVE micro-kernel codegen; SME-specific behavior
is handled in `emit.py` by wrapping the asm block with SMSTART/SMSTOP.
"""

from ..sve.codegen import (  # re-export for convenience
    CONST_UNROLL_LANE,
    DATA_BYTE,
    RBSA,
    RESERVED_REG_NUM,
    SIMD_LANE,
    MRSA,
    NRSA,
    UNROLL_LOOP_ID,
    compile_time_for_init_func_asm,
    compile_time_for_loop_k_begin_func_asm,
    compile_time_for_loop_k_end_func_asm,
    compile_time_for_loop_k_main_body_func_asm,
    compile_time_for_loop_k_remain_func_asm,
    compile_time_for_m_dim_micro_kernel_pipeline_func_asm,
    compile_time_for_n_dim_micro_kernel_pipeline_func_asm,
    m_dim_func_asm,
    micro_kernel_loop_asm,
    n_dim_func_asm,
)

