"""Plot saved DES cluster MCMC accuracy with its matching Fisher contours.

The 25 focused scores and the eligible broad stress scores were already
measured by test_native_integration_accuracy.py. Redrawing does not run the
likelihood. Both panels use the saved 4x2pt+N CPL Fisher projection; the
6x2pt+N points complete its additional coordinates under the live prior.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np


HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / "fisher_reference/w0wa"
CAPS = {
    "cluster_4x2pt_N": (1, 1, 1, 1, 1, 1, 1, 1),
    "cluster_6x2pt_N": (2, 4, 2, 1, 1, 1, 1, 1),
}


def bank(filename: str, count: int):
    path = REFERENCE / filename
    with np.load(path, allow_pickle=False) as saved:
        names = list(saved["names"])
        values = saved["values"].copy()
        seeds = saved["seeds"].copy() if "seeds" in saved else None
    if values.shape != (count, len(names)) or len(set(names)) != len(names):
        raise ValueError(f"Invalid point bank: {path}")
    return path, names, values, seeds


def focused_scores(family: str, bank_path: Path):
    path = HERE / "figures" / f"focused_{family}.txt"
    header = path.read_text().splitlines()[0]
    fingerprint = hashlib.sha256(bank_path.read_bytes()).hexdigest()
    if f"bank SHA-256 {fingerprint}" not in header:
        raise ValueError(f"Focused score bank hash mismatch: {path}")
    table = np.loadtxt(path, comments="#")
    if table.shape != (25, 5) or not np.array_equal(table[:, 0], np.arange(1, 26)):
        raise ValueError(f"Expected all 25 scored focused rows: {path}")
    return table[:, 1]


def broad_scores(family: str, seeds: np.ndarray):
    path = HERE / "figures" / f"native_integration_{family}.txt"
    header = path.read_text().splitlines()
    points_line = next(line for line in header if line.startswith("# points ="))
    used_seeds = [int(s) for s in re.findall(r"\d+", points_line.split("seeds", 1)[1])]
    excluded = [int(s) for line in header if line.startswith("# excluded seed")
                for s in re.findall(r"\d+", line.split(":", 1)[0])]
    table = np.loadtxt(path, comments="#")
    match = np.flatnonzero(np.all(table[:, :8] == CAPS[family], axis=1))
    if len(match) != 1 or len(used_seeds) != table.shape[1] - 9:
        raise ValueError(f"Missing or ambiguous MCMC setting: {path}")
    by_seed = dict(zip(used_seeds, table[match[0], 9:], strict=True))
    kept = [int(seed) for seed in seeds if int(seed) in by_seed and int(seed) not in excluded]
    if len(kept) != 25 or len(set(kept)) != 25:
        raise ValueError(f"Expected 25 eligible broad stress scores: {path}")
    return kept, np.asarray([by_seed[seed] for seed in kept])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=HERE / "figures/cluster_focused_accuracy.png")
    args = parser.parse_args()

    focused_path, focused_names, focused_values, _ = bank("native_focused_25.npz", 25)
    _, broad_names, broad_values, broad_seeds = bank("native_broad_50.npz", 50)
    if set(focused_names) != set(broad_names) or broad_seeds is None:
        raise ValueError("The broad and focused banks have different coordinates")
    focused_coords = (focused_names.index("omegam"), focused_names.index("As_1e9"))
    broad_coords = (broad_names.index("omegam"), broad_names.index("As_1e9"))
    broad_index = {int(seed): i for i, seed in enumerate(broad_seeds)}
    contours = json.loads((REFERENCE / "contours.json").read_text())
    if contours["names"] != ["As_1e9", "omegam", "H0", "omegab", "ns", "w", "w0pwa"]:
        raise ValueError("Unexpected Fisher contour coordinate order")
    polygons = contours["panels"]["omegam"]
    if len(polygons) != 2:
        raise ValueError("Expected saved 95% and 68% Fisher contours")

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(11.7, 8.5), constrained_layout=True)
    fig.suptitle("DES cluster MCMC accuracy at broad and Fisher-focused points\n"
                 "4×2pt+N and 6×2pt+N, with the 4×2pt+N CPL Fisher projection",
                 fontsize=14)
    norm = LogNorm(vmin=1e-6, vmax=1)
    cmap = "viridis"
    for row, (family, label) in enumerate((("cluster_4x2pt_N", "4×2pt+N, level 1"),
                                           ("cluster_6x2pt_N", "6×2pt+N, level 2"))):
        fscore = focused_scores(family, focused_path)
        kept, bscore = broad_scores(family, broad_seeds)
        bpoints = broad_values[[broad_index[seed] for seed in kept], :]
        if not np.all(np.isfinite(fscore)) or not np.all(np.isfinite(bscore)):
            raise ValueError(f"Nonfinite score for {family}")
        if np.any(fscore <= 0) or np.any(bscore <= 0):
            raise ValueError(f"Nonpositive score for logarithmic plot: {family}")

        ax = axes[row, 0]
        for polygon in polygons[0]:
            xy = np.asarray(polygon)
            ax.plot(xy[:, 0], xy[:, 1], "--", color="0.35", linewidth=1.3,
                    label="95% Fisher" if polygon is polygons[0][0] else None)
        for polygon in polygons[1]:
            xy = np.asarray(polygon)
            ax.plot(xy[:, 0], xy[:, 1], "-", color="0.35", linewidth=1.4,
                    label="68% Fisher" if polygon is polygons[1][0] else None)
        ax.scatter(bpoints[:, broad_coords[0]], bpoints[:, broad_coords[1]], c=bscore,
                   cmap=cmap, norm=norm, marker="o", s=35, edgecolor="black",
                   linewidth=0.4, label="25 broad stress points", zorder=3)
        ax.scatter(focused_values[:, focused_coords[0]], focused_values[:, focused_coords[1]],
                   c=fscore, cmap=cmap, norm=norm, marker="D", s=42,
                   edgecolor="black", linewidth=0.5, label="25 focused points", zorder=4)
        ax.set(xlim=(0.19, 0.485), ylim=(0.95, 3.55), xlabel=r"$\Omega_m$",
               ylabel=r"$10^9 A_s$", title=label)
        if row == 0:
            ax.legend(loc="upper left", fontsize=8, framealpha=0.9)

        ax = axes[row, 1]
        ax.scatter(bpoints[:, broad_coords[0]], bscore, c=bscore, cmap=cmap,
                   norm=norm, marker="o", s=35, edgecolor="black", linewidth=0.4)
        ax.scatter(focused_values[:, focused_coords[0]], fscore, c=fscore, cmap=cmap,
                   norm=norm, marker="D", s=42, edgecolor="black", linewidth=0.5)
        ax.axhline(0.2, color="0.3", linestyle="--", linewidth=1.2)
        ax.set(xlim=(0.19, 0.485), xlabel=r"$\Omega_m$",
               ylabel=r"MCMC-to-reference $\Delta\chi^2$", title=label)
        ax.set_yscale("log")
        ax.set_ylim(1e-6, max(0.5, float(np.max(bscore)) * 1.5))

    colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap),
                            ax=axes[:, 0], shrink=0.76, pad=0.015)
    colorbar.set_label(r"$\Delta\chi^2$ (colors saturate at 1)")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
