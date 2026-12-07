"""Measure and plot the optical DES Y3 CFASTPT versus FAST-PT grid sweep.

Run from activated Cocoa after sourcing start_cocoa.sh::

    python projects/des_cluster/tests/data_vector/generate_fastpt_grid_record.py

Use --redraw to plot the saved record without evaluating any model.
"""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = os.environ.get("COCOA_TEST_OMP_THREADS", "4")
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
import json
from pathlib import Path
import sys

import numpy as np

TESTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TESTS))
import cocoa_test_utils as u
from shared_test_units.plot_fastpt_sweep import draw

CASES = (
    (17, "Cosmic shear", "example3"),
    (18, "3×2pt", "example4"),
    (19, "2×2pt", "example4_2x2pt"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parent / "figures")
    parser.add_argument("--redraw", action="store_true",
                        help="Read the saved JSON and redraw only the PNG")
    args = parser.parse_args()
    record_path = args.output_dir / "fastpt_grid_comparison.json"
    figure_path = args.output_dir / "fastpt_grid_comparison.png"
    if not args.redraw:
        u.require_cocoa_environment()
        u.verify_frozen()
        record = {
            "project": "des_cluster",
            "number_of_points_per_probe": 30,
            "mask": "frozen",
            "omp_threads": int(os.environ["OMP_NUM_THREADS"]),
            "blas_threads": 1,
            "default_camb_and_cosmolike": [],
            "raised_camb_and_cosmolike": [],
        }
        for high, key in ((False, "default_camb_and_cosmolike"),
                          (True, "raised_camb_and_cosmolike")):
            for number, label, example in CASES:
                *_, low, refined = u.cfastpt_vs_fastpt_chi2s(
                    example, high=high, mask="frozen",
                )
                low = np.asarray(low, dtype=float)
                refined = np.asarray(refined, dtype=float)
                if (low.shape != (30,) or refined.shape != (30,)
                        or not np.isfinite(low).all() or not np.isfinite(refined).all()
                        or np.any(low < 0) or np.any(refined < 0)):
                    raise ValueError(f"Invalid {label} FAST-PT pointwise distances")
                record[key].append({
                    "test_number": number,
                    "description": f"{label}, TATT, {'raised' if high else 'MCMC'} settings",
                    "number_of_points": 30,
                    "max_delta_chi2_default_grid": float(low.max()),
                    "median_delta_chi2_default_grid": float(np.median(low)),
                    "max_delta_chi2_refined_grid": float(refined.max()),
                    "point_delta_chi2_default_grid": low.tolist(),
                    "point_delta_chi2_refined_grid": refined.tolist(),
                })
                print(f"{label}, {'raised' if high else 'MCMC'} controls: "
                      f"max default {low.max():.6g}, refined {refined.max():.6g}", flush=True)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        record_path.write_text(json.dumps(record, indent=2) + "\n")
    draw(record_path=record_path, output_path=figure_path)
    print(f"Saved {record_path} and {figure_path}", flush=True)


if __name__ == "__main__":
    main()
