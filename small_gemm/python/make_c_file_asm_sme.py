"""
Legacy entrypoint for SME.

Generates an SME-mode kernel (SMSTART/SMSTOP wrapped) that reuses the SVE
micro-kernel body.
"""

from autogemm.sme.cli import main


if __name__ == "__main__":
    raise SystemExit(main())

