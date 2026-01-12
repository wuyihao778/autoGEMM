import sys

from ..io_utils import make_uniq_id, write_text
from .emit import gemm_MxKxN_impl


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]

    if len(argv) != 6:
        raise SystemExit("usage: make_c_file_asm_sve.py M N K UNROLL_K NR_MAIN repeat")

    M = int(argv[0])
    N = int(argv[1])
    K = int(argv[2])
    UNROLL_K = int(argv[3])
    NR_MAIN = int(argv[4])
    repeat = int(argv[5])

    uniq_id = make_uniq_id(8)
    cc = gemm_MxKxN_impl(M, K, N, K, N, N, uniq_id, repeat=repeat, UNROLL_K=UNROLL_K, NR_MAIN=NR_MAIN)
    write_text("src/c_file_asm.cpp", cc)
    return 0

