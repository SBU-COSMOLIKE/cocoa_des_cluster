"""Complete the 25 saved bounded CPL Fisher rows for both cluster probes.

The 4×2pt+N reference supplies 25 joint rows for its 30 sampled coordinates.
Twelve additional 6×2pt+N coordinates are drawn from the live Evaluate
references. Each Fisher row is retained; unsupported extra-coordinate
proposals are replaced until that row has a complete supported point.
The saved source hashes prevent a bank from being mistaken for a draw from a
later Fisher calculation.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

os.environ["OMP_NUM_THREADS"] = os.environ.get("COCOA_TEST_OMP_THREADS", "4")

import numpy as np
from cobaya.input import update_info
from cobaya.parameterization import Parameterization
from cobaya.prior import Prior
from cobaya.yaml import yaml_load_file


PROJECT = Path(__file__).resolve().parents[2]
REFERENCE = Path(__file__).resolve().parent / "w0wa"
sys.path.insert(0, str(PROJECT.parents[1] / "external_modules/code/cosmolike_core"))
from shared_test_units.common import draw_nmodels_prior_rows


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def likelihood_digest() -> str:
    """Hash all likelihood YAMLs that can supply resolved priors or defaults."""
    result = sha256()
    for path in sorted((PROJECT / "likelihood").rglob("*.yaml")):
        result.update(str(path.relative_to(PROJECT)).encode() + b"\0")
        result.update(path.read_bytes())
    return result.hexdigest()


def live_prior(path: Path):
    info = yaml_load_file(str(path))
    center = info.pop("sampler")["evaluate"]["override"]
    info.pop("output", None)
    info = update_info(info)
    return Prior(Parameterization(info["params"]), info_prior=info.get("prior")), info, center


def draw_reference(rng: np.random.Generator, specification: dict) -> float:
    reference = specification.get("ref", {})
    if not isinstance(reference, dict):
        return float(reference)
    if reference.get("dist") == "norm":
        return float(rng.normal(reference["loc"], reference["scale"]))
    if reference.get("dist") == "uniform":
        return float(rng.uniform(reference["min"], reference["max"]))
    raise ValueError(f"No reference draw law for {specification}")


def build(output: Path, seed: int = 20261206) -> None:
    reference_file = REFERENCE / "reference.json"
    covariance_file = REFERENCE / "bounded_covariance.txt"
    benchmark_file = REFERENCE / "benchmark.yaml"
    focused_file = REFERENCE / "focused_25.txt"
    metadata = json.loads(reference_file.read_text())
    if not metadata.get("physics"):
        raise ValueError(f"{reference_file} has no physics record; regenerate it first")
    if metadata.get("quality") != "converged":
        raise ValueError(
            f"{reference_file} is not a converged full Fisher reference; "
            "finish the h/h2 and accuracy audit before drawing focused points"
        )
    shift = float(metadata.get("max_fom_change", float("inf")))
    if not 0 <= shift < 0.01:
        raise ValueError(
            f"{reference_file} reports a {shift:.3g} selected-column Fisher FoM change; "
            "regenerate a reference below the 1% screen"
        )

    names = list(metadata["names"])
    center = np.asarray(metadata["center"], dtype=float)
    covariance = np.atleast_2d(np.loadtxt(covariance_file))
    if len(names) != len(center) or covariance.shape != (len(names), len(names)):
        raise ValueError("The Fisher names, center and covariance disagree")
    eigenvalues = np.linalg.eigvalsh((covariance + covariance.T) / 2)
    if eigenvalues.min() < -1e-8 * max(eigenvalues.max(), 1):
        raise ValueError("The saved Fisher covariance is not positive semidefinite")
    with focused_file.open() as stream:
        table_names = stream.readline().removeprefix("# ").split()
    table = np.atleast_2d(np.loadtxt(focused_file))
    if table.shape != (25, len(names)) or set(table_names) != set(names):
        raise ValueError("The saved Fisher table must hold 25 complete joint rows")
    focused_values = table[:, [table_names.index(name) for name in names]]
    if not np.isfinite(focused_values).all() or len(np.unique(focused_values, axis=0)) != 25:
        raise ValueError("The saved Fisher table has nonfinite or duplicate rows")

    benchmark_prior, benchmark, benchmark_center = live_prior(benchmark_file)
    joint_prior, joint, joint_center = live_prior(PROJECT / "EXAMPLE_EVALUATE5.yaml")
    if set(names) != set(benchmark_prior.params):
        raise ValueError("The saved Fisher coordinates differ from the benchmark prior")
    if any(benchmark_center[name] != center[names.index(name)] for name in names):
        raise ValueError("The saved Fisher center differs from the benchmark Evaluate point")
    if not set(names).issubset(joint_prior.params):
        raise ValueError("The 6×2pt+N example does not sample all Fisher coordinates")
    if any(joint_center[name] != benchmark_center[name] for name in names):
        raise ValueError("The 4×2pt+N and 6×2pt+N Evaluate centers differ")

    extra_names = sorted(set(joint_prior.params) - set(names))
    full_names = names + extra_names
    fisher_benchmark_columns = [names.index(name) for name in benchmark_prior.params]
    joint_columns = [full_names.index(name) for name in joint_prior.params]
    extra_specs = [joint["params"][name] for name in extra_names]
    rng = np.random.default_rng(seed)
    accepted, proposal_indices = [], []
    for row, base in enumerate(focused_values, start=1):
        if not np.isfinite(benchmark_prior.logps(x=base[fisher_benchmark_columns])).all():
            raise ValueError(f"Saved Fisher row {row} is outside the live 4×2pt+N prior")
        for proposal in range(1, 100001):
            candidate = np.concatenate((base, [draw_reference(rng, spec) for spec in extra_specs]))
            if (np.isfinite(candidate).all()
                    and np.isfinite(joint_prior.logps(x=candidate[joint_columns])).all()):
                accepted.append(candidate)
                proposal_indices.append(proposal)
                break
        else:
            raise RuntimeError(f"No supported 6×2pt+N completion for Fisher row {row}")

    output.parent.mkdir(parents=True, exist_ok=True)
    hashes = {
        "source_reference_sha256": digest(reference_file),
        "source_covariance_sha256": digest(covariance_file),
        "source_focused_sha256": digest(focused_file),
        "source_benchmark_sha256": digest(benchmark_file),
        "source_evaluate5_sha256": digest(PROJECT / "EXAMPLE_EVALUATE5.yaml"),
        "source_likelihood_sha256": likelihood_digest(),
    }
    np.savez_compressed(
        output, names=np.asarray(full_names), values=np.asarray(accepted),
        proposal_indices=np.asarray(proposal_indices, dtype=int), seed=np.asarray(seed),
        **{name: np.asarray(value) for name, value in hashes.items()},
    )
    provenance = {
        "rows": 25, "seed": seed, "proposal_indices": proposal_indices,
        "fisher_coordinates": names, "additional_6x2pt_coordinates": extra_names,
        "selection": "25 saved joint bounded 4x2pt+N Fisher rows, completed under both live priors",
        "bank_sha256": digest(output), **hashes,
    }
    output.with_name(output.stem + "_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    print(f"Saved 25 supported cluster points after {sum(proposal_indices)} completion proposals: {output}")

    # The separate broad bank probes postprocessing across the common
    # support of both live cluster likelihoods. Keep drawing rather than
    # reducing the requested number when a 6×2pt+N draw fails the 4×2pt+N
    # prior. It never replaces a focused point or its pass criterion.
    broad_seed = 137
    broad_names = None
    broad_rows, broad_seeds, rejected_seeds = [], [], []
    next_seed = broad_seed
    while len(broad_rows) < 50:
        names, proposals = draw_nmodels_prior_rows(
            info=joint, n_models=50, seed=next_seed,
        )
        if broad_names is None:
            broad_names = names
            if set(names) != set(joint_prior.params):
                raise ValueError("The full-prior draw has the wrong sampled coordinates")
            benchmark_columns = [names.index(name) for name in benchmark_prior.params]
        elif names != broad_names:
            raise ValueError("The broad-prior sampled coordinates changed between batches")
        for index, proposal in enumerate(proposals):
            seed_number = next_seed + index
            if np.isfinite(benchmark_prior.logps(x=proposal[benchmark_columns])).all():
                broad_rows.append(proposal)
                broad_seeds.append(seed_number)
                if len(broad_rows) == 50:
                    break
            else:
                rejected_seeds.append(seed_number)
        next_seed += 50
        if next_seed > broad_seed + 10000:
            raise RuntimeError("Could not draw 50 points in both cluster priors")
    broad_values = np.asarray(broad_rows)
    if broad_values.shape != (50, len(broad_names)) or not np.isfinite(broad_values).all():
        raise ValueError("The common-prior draw did not produce 50 complete rows")
    broad_file = output.with_name("native_broad_50.npz")
    np.savez_compressed(
        broad_file, names=np.asarray(broad_names), values=broad_values,
        seed=np.asarray(broad_seed), seeds=np.asarray(broad_seeds, dtype=int),
        source_evaluate5_sha256=np.asarray(hashes["source_evaluate5_sha256"]),
        source_likelihood_sha256=np.asarray(hashes["source_likelihood_sha256"]),
    )
    broad_record = {
        "rows": 50, "seed": broad_seed, "seeds": broad_seeds,
        "rejected_by_4x2pt_prior": rejected_seeds,
        "proposals_examined": broad_seeds[-1] - broad_seed + 1,
        "source": "live EXAMPLE_EVALUATE5.yaml draws retained in both cluster priors",
        "source_evaluate5_sha256": hashes["source_evaluate5_sha256"],
        "source_likelihood_sha256": hashes["source_likelihood_sha256"],
        "bank_sha256": digest(broad_file),
    }
    broad_file.with_name("native_broad_50_provenance.json").write_text(
        json.dumps(broad_record, indent=2) + "\n"
    )
    print(f"Saved 50 supported broad-prior cluster points after "
          f"{broad_record['proposals_examined']} candidate seeds: {broad_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REFERENCE / "native_focused_25.npz")
    parser.add_argument("--seed", type=int, default=20261206)
    options = parser.parse_args()
    build(options.output, options.seed)
