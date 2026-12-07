"""Draw the saved cluster native-integration scores in the LSST Y1 layout.

These are fixed-CAMB native comparisons at 25 eligible broad and 25 joint
CPL Fisher points per cluster likelihood. They are not the separate optical
3x2pt ordinary-versus-refined N-random-models check.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from cobaya.yaml import yaml_load_file

from plot_cluster_focused_accuracy import bank, broad_scores, focused_scores, HERE, REFERENCE

sys.path.insert(0, str(HERE.parents[3] / "external_modules/code/cosmolike_core"))
from shared_test_units import figures


def draw(output_dir: Path) -> list[Path]:
    focused_path, focused_names, focused_values, _ = bank("native_focused_25.npz", 25)
    _, broad_names, broad_values, broad_seeds = bank("native_broad_50.npz", 50)
    if broad_seeds is None or set(broad_names) != set(focused_names):
        raise ValueError("The broad and focused banks must have matching coordinates")
    fiducial = yaml_load_file(str(HERE.parents[1] / "EXAMPLE_EVALUATE5.yaml"))[
        "sampler"
    ]["evaluate"]["override"]
    if not set(broad_names).issubset(fiducial):
        raise ValueError("The saved Fisher points lack a matching fiducial")
    contour = figures.saved_nmodels_fisher_panel(REFERENCE / "contours.json")
    broad_index = {int(seed): index for index, seed in enumerate(broad_seeds)}
    output_dir.mkdir(parents=True, exist_ok=True)
    families = (("cluster_6x2pt_N", "6×2pt+N"),
                ("cluster_4x2pt_N", "4×2pt+N"))
    prepared = []
    for family, name in families:
        seeds, bscore = broad_scores(family, broad_seeds)
        fscore = focused_scores(family, focused_path)
        broad = broad_values[[broad_index[seed] for seed in seeds]]
        points = [dict(zip(broad_names, row, strict=True)) for row in broad]
        points.extend(dict(zip(focused_names, row, strict=True)) for row in focused_values)
        scores = np.concatenate((bscore, fscore))
        if len(points) != 50 or not np.all(np.isfinite(scores)) or np.any(scores < 0):
            raise ValueError(f"Expected 25 broad and 25 focused finite scores for {family}")
        prepared.append((family, name, points, scores))
    all_scores = np.concatenate([scores for _, _, _, scores in prepared])
    positive = all_scores[all_scores > 0]
    if not len(positive):
        raise ValueError("All saved distances are zero; cannot use logarithmic colors")
    common_floor = min(float(positive.min()), 0.1)
    common_limits = (max(1e-12, float(positive.min()) / 3),
                     max(0.2, float(all_scores.max())) * 3)
    outputs = []
    for family, name, points, scores in prepared:
        path = output_dir / f"{family}_native_lsst_layout.png"
        figures.random_models_triangle(
            points=points, deltas=scores, fiducial=fiducial, path=path,
            limit=0.2, colorbarlabel=r"native $\Delta\chi^2$", color_ceiling=1,
            focused=np.r_[np.zeros(25, dtype=bool), np.ones(25, dtype=bool)],
            label=(f"DES cluster {name}: native integration at fixed CAMB\n"
                   "25 broad + 25 joint CPL Fisher draws; 4×2pt+N CPL contours"),
            data_path=path.with_suffix(".txt"), fisher_panel=contour,
            color_floor=common_floor, delta_limits=common_limits,
        )
        outputs.append(path)
    comparison = output_dir / "cluster_native_lsst_layout.png"
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 18), constrained_layout=True)
    for axis, path in zip(axes, outputs, strict=True):
        axis.imshow(plt.imread(path))
        axis.axis("off")
    fig.savefig(comparison, dpi=180, facecolor="white")
    plt.close(fig)
    outputs.append(comparison)
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "figures")
    for output in draw(parser.parse_args().output_dir):
        print(output)
