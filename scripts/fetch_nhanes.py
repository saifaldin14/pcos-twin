"""Download NHANES 2021-2023 files and build the calibration reference summary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pcos_twin.data.nhanes import build_reference

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "derived")
    args = ap.parse_args()
    summary = build_reference(args.raw, args.out)
    print(json.dumps({k: summary[k] for k in ("n_phlebotomy", "n_fasting_joint")}, indent=1))
    for v, q in summary["quantiles"].items():
        print(f"{v:14s} n={q['n']:5d}  median={q['q50']:.3g}  IQR=({q['q25']:.3g}, {q['q75']:.3g})")


if __name__ == "__main__":
    main()
