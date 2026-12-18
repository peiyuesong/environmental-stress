"""Run every demo module in this repository into one output directory.

Usage::

    python run_all.py --out output
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src import ph_gating, sensitivity, structural_variants, topology_scan, two_pool_model


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="output")
    ap.add_argument("--lhs-n", type=int, default=200,
                    help="number of Latin-hypercube runs (default 200)")
    args = ap.parse_args(argv)
    out = Path(args.out)

    print("[1/5] two-pool model")
    two_pool_model.run_all(out=out)
    print("[2/5] pH gating")
    ph_gating.run_all(out=out)
    print("[3/5] response-shape scan")
    topology_scan.run_all(out=out)
    print("[4/5] structural variants")
    structural_variants.run_all(out=out)
    print("[5/5] sensitivity")
    sensitivity.run_all(out=out, n=args.lhs_n)
    print("done ->", out)


if __name__ == "__main__":
    main()
