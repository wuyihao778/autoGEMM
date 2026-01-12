"""
Legacy entrypoint kept for compatibility.

The implementation has been split into the `autogemm` package to avoid
having all logic in a single monolithic script.
"""

from autogemm.neon.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
