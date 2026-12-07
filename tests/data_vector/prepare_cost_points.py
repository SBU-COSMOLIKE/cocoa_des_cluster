"""Write one broad target and ten focused timing rows for the cost diagnostic.

Run from an activated Cocoa/ directory after generating the two saved
native point banks. The output directory must be fresh; it records hashes of
the banks and the selected broad row so a diagnostic can be reproduced.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from cobaya.yaml import yaml_dump, yaml_load_file


PROJECT = Path(__file__).resolve().parents[2]
REFERENCE = PROJECT / "tests/fisher_reference/w0wa"


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def likelihood_digest() -> str:
    result = sha256()
    for path in sorted((PROJECT / "likelihood").rglob("*.yaml")):
        result.update(str(path.relative_to(PROJECT)).encode() + b"\0")
        result.update(path.read_bytes())
    return result.hexdigest()


def bank(name: str, count: int):
    path = REFERENCE / name
    record = json.loads(path.with_name(path.stem + "_provenance.json").read_text())
    if digest(path) != record["bank_sha256"]:
        raise ValueError(f"Point bank changed: {path}")
    with np.load(path, allow_pickle=False) as saved:
        names, values = saved["names"].tolist(), saved["values"].copy()
    if values.shape != (count, len(names)) or not np.isfinite(values).all():
        raise ValueError(f"Expected {count} complete rows in {path}")
    return path, names, values


def build(output: Path) -> None:
    broad_path, broad_names, broad = bank("native_broad_50.npz", 50)
    with np.load(broad_path, allow_pickle=False) as saved:
        broad_seeds = saved["seeds"].tolist()
    if len(broad_seeds) != 50 or len(set(broad_seeds)) != 50:
        raise ValueError("Broad bank must name 50 distinct source seeds")
    focused_path, focused_names, focused = bank("native_focused_25.npz", 25)
    if set(broad_names) != set(focused_names):
        raise ValueError("Broad and focused banks have different sampled coordinates")
    broad_record = json.loads(
        broad_path.with_name("native_broad_50_provenance.json").read_text()
    )
    if (digest(PROJECT / "EXAMPLE_EVALUATE5.yaml")
            != broad_record["source_evaluate5_sha256"]):
        raise ValueError("The live Evaluate settings changed after the bank was drawn")
    if likelihood_digest() != broad_record["source_likelihood_sha256"]:
        raise ValueError("The live likelihood settings changed after the bank was drawn")

    info = yaml_load_file(str(PROJECT / "EXAMPLE_EVALUATE5.yaml"))
    center = info["sampler"]["evaluate"]["override"]
    def ratio(row):
        values = dict(zip(broad_names, row, strict=True))
        amplitude = values["As_1e9"] / center["As_1e9"]
        return max(
            amplitude * (values[f"DES_B1_{index}"] / center[f"DES_B1_{index}"]) ** 2
            for index in range(1, 7)
        )
    index = max(range(50), key=lambda row: ratio(broad[row]))
    target = dict(zip(broad_names, map(float, broad[index]), strict=True))
    output.mkdir(parents=True, exist_ok=False)
    (output / "point.yaml").write_text(yaml_dump(target))
    np.savetxt(output / "timing_points.txt", focused[:10],
               fmt="%.17g", header=" ".join(focused_names))
    provenance = {
        "point_label": (
            f"DES cluster 6×2pt+N (joint CPL), broad-prior point "
            f"{index + 1} (seed {broad_seeds[index]})"
        ),
        "broad_row": index + 1,
        "broad_seed": broad_seeds[index],
        "amplitude_ratio": ratio(broad[index]),
        "timing_rows": list(range(1, 11)),
        "broad_bank_sha256": digest(broad_path),
        "focused_bank_sha256": digest(focused_path),
        "evaluate_sha256": digest(PROJECT / "EXAMPLE_EVALUATE5.yaml"),
        "likelihood_sha256": likelihood_digest(),
    }
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Wrote {output}; broad seed {broad_seeds[index]}, amplitude ratio {provenance['amplitude_ratio']:.4g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.output)
