"""
SME micro-kernel codegen.

Note: We currently generate an SME-mode kernel by wrapping the existing SVE
micro-kernel body with SMSTART/SMSTOP (streaming mode on/off).
"""

