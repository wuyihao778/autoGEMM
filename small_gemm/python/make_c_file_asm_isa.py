"""
Unified entrypoint for micro-kernel generation.

Supports selecting ISA via `--isa {neon,sve,sme}` while keeping the old scripts
(`make_c_file_asm.py`, `make_c_file_asm_sve.py`, `make_c_file_asm_sme.py`) intact.
"""

from __future__ import annotations

import argparse

from autogemm.io_utils import make_uniq_id, write_text


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="make_c_file_asm_isa.py",
        description="Generate small GEMM micro-kernel C++ (inline asm).",
    )
    p.add_argument("--isa", choices=["neon", "sve", "sme"], default="neon")
    p.add_argument("M", type=int)
    p.add_argument("N", type=int)
    p.add_argument("K", type=int)
    p.add_argument("UNROLL_K", type=int)
    p.add_argument("NR_MAIN", type=int)
    p.add_argument("repeat", type=int)
    p.add_argument("--out", default="src/c_file_asm.cpp", help="Output C++ path (default: src/c_file_asm.cpp)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    if args.isa == "neon":
        from autogemm.neon.emit import gemm_MxKxN_impl
    elif args.isa == "sve":
        from autogemm.sve.emit import gemm_MxKxN_impl
    else:
        from autogemm.sme.emit import gemm_MxKxN_impl

    uniq_id = make_uniq_id(8)
    cc = gemm_MxKxN_impl(
        args.M,
        args.K,
        args.N,
        args.K,
        args.N,
        args.N,
        uniq_id,
        repeat=args.repeat,
        UNROLL_K=args.UNROLL_K,
        NR_MAIN=args.NR_MAIN,
    )
    write_text(args.out, cc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

