"""Measure the seven native quadratures of both DES Cluster combinations.

The 25 broad-prior stress points guide postprocessing. A separate check on
the saved 25 Fisher-region points determines whether the complete MCMC setting
passes. CAMB physics and transfer resolution stay fixed within this scan.
"""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = os.environ.get("COCOA_TEST_OMP_THREADS", "4")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "tests"))
import cocoa_test_utils as u
from shared_test_units import projection_suites
from shared_test_units.common import largest_amplitude_ratio


import numpy as np
from cobaya.input import update_info
from cobaya.yaml import yaml_load_file


REFERENCE = PROJECT / "tests/fisher_reference/w0wa"
# The runner regenerates these two tables once for its fiducial checks.
# A standalone scan reads the banks produced by the documented first step.
RUN = os.environ.get("COCOA_TEST_RUN")
BANKS = (Path(RUN) if RUN else PROJECT / "chains") / "prepare_native_integration_points"
if not RUN and not BANKS.exists():
    BANKS = REFERENCE


def _reference_exception():
    """Use a documented exception only for the exact bank it was measured on."""
    record_path = REFERENCE / "native_reference_exceptions.json"
    bank_path = BANKS / "native_broad_50.npz"
    if not record_path.exists() or not bank_path.exists():
        return None
    record = json.loads(record_path.read_text())
    if u.sha256_of(bank_path) != record["bank_sha256"]:
        return None
    return int(record["excluded_seed"])


EXCLUDED_BROAD_SEED = _reference_exception()


def _likelihood_digest():
    """Hash the paths and bytes of live likelihood YAMLs in stable order."""
    result = sha256()
    for path in sorted((PROJECT / "likelihood").rglob("*.yaml")):
        result.update(str(path.relative_to(PROJECT)).encode() + b"\0")
        result.update(path.read_bytes())
    return result.hexdigest()


FAMILIES = {
    "cluster_4x2pt_N": {
        "example": "example1", "tatt": False, "space": "cluster",
        "label": "4×2pt+N, joint CPL",
    },
    "cluster_6x2pt_N": {
        "example": "example2", "tatt": False, "space": "cluster",
        "label": "6×2pt+N, joint CPL",
    },
}
KEYS = (
    "integration_accuracy", "integration_accuracy_ss", "integration_accuracy_gs",
    "integration_accuracy_gg", "integration_accuracy_cg", "integration_accuracy_n",
    "integration_accuracy_cc", "integration_accuracy_cs",
)
CANDIDATES = (
    (1, 1, 1, 1, 1, 1, 1, 1),
    (1, 2, 1, 1, 1, 1, 1, 1),
    (1, 4, 1, 1, 1, 1, 1, 1),
    (1, 4, 2, 1, 1, 1, 1, 1),
    (1, 1, 2, 1, 1, 1, 1, 1),
    (1, 1, 4, 2, 1, 1, 1, 1),
    (1, 1, 4, 2, 2, 2, 2, 2),
    (2, 1, 1, 1, 1, 1, 1, 1),
    (2, 4, 2, 1, 1, 1, 1, 1),
    (2, 1, 2, 2, 1, 1, 1, 1),
    (3, 1, 1, 1, 1, 1, 1, 1),
    (3, 1, 2, 2, 1, 1, 1, 1),
    (4, 1, 1, 1, 1, 1, 1, 1),
    (5, 1, 1, 1, 1, 1, 1, 1),
    (7, 1, 1, 1, 1, 1, 1, 1),
    (7, 1, 2, 2, 2, 2, 2, 2),
    (8, 1, 1, 1, 1, 1, 1, 1),
    (10, 1, 1, 1, 1, 1, 1, 1),
    (10, 1, 2, 2, 2, 2, 2, 2),
    (10, 2, 2, 2, 2, 2, 2, 2),
    (12, 1, 1, 1, 1, 1, 1, 1),
    (16, 1, 1, 1, 1, 1, 1, 1),
    (16, 2, 2, 2, 2, 2, 2, 2),
)
REFERENCE_SETTING = (10, 3, 3, 3, 3, 3, 3, 3)
FINER_SETTING = (10, 4, 4, 4, 4, 4, 4, 4)


def _inputs(config: dict):
    """Read one live joint-CPL likelihood and its complete warm-up point."""
    path = (REFERENCE / "benchmark.yaml" if config["example"] == "example1"
            else PROJECT / "EXAMPLE_EVALUATE5.yaml")
    info = yaml_load_file(str(path))
    center = info.pop("sampler")["evaluate"]["override"]
    info.pop("output", None)
    info["timing"] = True
    info = update_info(info)
    from cobaya.parameterization import Parameterization
    sampled = Parameterization(info["params"]).sampled_params()
    return info, {name: center[name] for name in sampled}


def _bank(path: Path, count: int):
    """Read a complete saved point bank only if its sources still match."""
    record = json.loads(path.with_name(path.stem + "_provenance.json").read_text())
    if u.sha256_of(path) != record["bank_sha256"]:
        raise ValueError(f"Saved cluster point bank changed: {path}")
    if u.sha256_of(PROJECT / "EXAMPLE_EVALUATE5.yaml") != record["source_evaluate5_sha256"]:
        raise ValueError(f"Live 6×2pt+N prior changed after {path} was drawn")
    if _likelihood_digest() != record["source_likelihood_sha256"]:
        raise ValueError(f"Live likelihood YAMLs changed after {path} was drawn. "
                         "Run prepare_native_integration_points.py again.")
    with np.load(path, allow_pickle=False) as saved:
        names = saved["names"].tolist()
        values = saved["values"].copy()
    if values.shape != (count, len(names)) or not np.isfinite(values).all():
        raise ValueError(f"Expected {count} complete finite points in {path}")
    if len(set(names)) != len(names) or len(np.unique(values, axis=0)) != count:
        raise ValueError(f"Repeated names or points in {path}")
    return [dict(zip(names, row, strict=True)) for row in values]


def _broad_points():
    """Select 25 tail cases in a fixed order and retain the saved exception.

    The leading five points stress the largest joint amplitude. The next
    two groups stress each named cluster nuisance separately; bank order
    fills the remaining slots. The excluded source seed, when present,
    stays in the returned rows so the shared suite can record it explicitly.
    """
    bank = BANKS / "native_broad_50.npz"
    points = _bank(bank, 50)
    with np.load(bank, allow_pickle=False) as saved:
        seeds = saved["seeds"].tolist()
    if len(seeds) != 50 or len(set(seeds)) != 50:
        raise ValueError("The broad bank must name 50 distinct source seeds")
    _, center = _inputs(FAMILIES["cluster_6x2pt_N"])
    amplitudes = [largest_amplitude_ratio(point, center) for point in points]
    rows = sorted(range(50), key=amplitudes.__getitem__, reverse=True)[:5]
    for name in ("DES_CL_LNLAMBDA0", "DES_CL_R0"):
        remaining = [index for index in range(50) if index not in rows]
        remaining.sort(key=lambda index: points[index][name], reverse=True)
        rows.extend(remaining[:5])
    requested = 25 + int(EXCLUDED_BROAD_SEED is not None)
    # Fill the design in bank order after the high-amplitude and nuisance tails.
    # Stop as soon as the required number of distinct rows has been selected.
    for index in range(50):
        if requested <= len(rows):
            break
        if index not in rows:
            rows.append(index)
    if len(rows) != requested or (EXCLUDED_BROAD_SEED is not None and
                                  seeds.index(EXCLUDED_BROAD_SEED) not in rows):
        raise ValueError("The broad design must contain 25 eligible rows plus its documented exception")
    return [(seeds[index], points[index]) for index in rows]


TestNativeIntegrationAccuracy = projection_suites.native_integration_suite(
    u=u, survey="DES Cluster", families=FAMILIES, select_points=_broad_points,
    candidates=CANDIDATES, reference_setting=REFERENCE_SETTING,
    finer_setting=FINER_SETTING, keys=KEYS,
    class_yamls=("combo_4x2pt_N.yaml", "combo_6x2pt_N.yaml"),
    inputs_factory=_inputs,
    excluded_seed=EXCLUDED_BROAD_SEED,
)


class TestNativeBankSupport(unittest.TestCase):
    """Reject a broad bank that cannot be scored by both likelihoods."""

    def test_broad_decision_sample_retains_25_eligible_rows(self):
        selected = _broad_points()
        seeds = [seed for seed, _ in selected]
        self.assertEqual(len(set(seeds)), len(seeds))
        self.assertEqual(sum(seed != EXCLUDED_BROAD_SEED for seed in seeds), 25)
        if EXCLUDED_BROAD_SEED is not None:
            self.assertEqual(seeds.count(EXCLUDED_BROAD_SEED), 1)

    def test_all_broad_rows_satisfy_both_priors(self):
        from cobaya.parameterization import Parameterization
        from cobaya.prior import Prior

        bank = BANKS / "native_broad_50.npz"
        points = _bank(bank, 50)
        with np.load(bank, allow_pickle=False) as saved:
            seeds = saved["seeds"].tolist()
        self.assertEqual(len(seeds), 50)
        self.assertEqual(len(set(seeds)), 50)
        for family, config in FAMILIES.items():
            info, _ = _inputs(config)
            prior = Prior(Parameterization(info["params"]), info_prior=info.get("prior"))
            for seed, point in zip(seeds, points, strict=True):
                row = np.asarray([point[name] for name in prior.params])
                self.assertTrue(
                    np.isfinite(prior.logps(x=row)).all(),
                    f"{family} broad seed {seed} is outside its live prior",
                )


class TestFocusedNativeAccuracy(unittest.TestCase):
    """Require every one of the 25 complete Fisher-region rows to pass."""

    focused_output = None

    def test_focused_native_accuracy(self):
        from shared_test_units.freeze import _read_freeze_source

        u.require_cocoa_environment()
        u.verify_frozen()
        bank = BANKS / "native_focused_25.npz"
        points = _bank(bank, 25)
        record = json.loads(bank.with_name(bank.stem + "_provenance.json").read_text())
        for key, path in (
            ("source_reference_sha256", REFERENCE / "reference.json"),
            ("source_covariance_sha256", REFERENCE / "bounded_covariance.txt"),
            ("source_focused_sha256", REFERENCE / "focused_25.txt"),
            ("source_benchmark_sha256", REFERENCE / "benchmark.yaml"),
        ):
            if u.sha256_of(path) != record[key]:
                raise ValueError(f"Focused bank source changed: {path}")
        rows = [(index, point) for index, point in enumerate(points, start=1)]
        directory = Path(self.focused_output or PROJECT / "chains/native_integration/focused")
        directory.mkdir(parents=True, exist_ok=self.focused_output is None)
        failures = []
        for family, config in FAMILIES.items():
            inputs = _inputs(config)
            like_name = u.EXAMPLES[config["example"]]["likelihood"]
            baseline = tuple(inputs[0]["likelihood"][like_name][key] for key in KEYS)
            source = _read_freeze_source(
                project_dir=str(PROJECT),
                source=u.EXAMPLES[config["example"]]["provenance"],
            )
            grids = {}
            common = dict(
                u=u, config=config,
                expected_camb=source["theory"]["camb"]["extra_args"],
                family=family, points=rows, stored_grids=grids,
                inputs=inputs, timing_count=10,
                expected_threads=int(u.REQUIRED_OMP_THREADS),
                keys=KEYS,
            )
            reference, _, precision = projection_suites._native_trial(
                setting=REFERENCE_SETTING, expected_precision=None, **common,
            )
            finer, _, _ = projection_suites._native_trial(
                setting=FINER_SETTING, expected_precision=precision, **common,
            )
            ordinary, _, _ = projection_suites._native_trial(
                setting=baseline, expected_precision=precision, **common,
            )
            zero_info = deepcopy(inputs[0])
            zero_block = zero_info["likelihood"][like_name]
            zero_block["nonlimber_tolerance_gg"] = 0.0
            zero_block["nonlimber_tolerance_gs"] = 0.0
            zero_block["nonlimber_tolerance_ss"] = 0.0
            no_early_exit, _, _ = projection_suites._native_trial(
                setting=baseline, expected_precision=precision,
                **dict(common, inputs=(zero_info, inputs[1])),
            )
            def distance(left, right):
                delta = left - right
                return np.sum((delta @ precision) * delta, axis=1)
            scores = distance(ordinary, reference)
            finer_scores = distance(ordinary, finer)
            drift = distance(reference, finer)
            exit_scores = distance(ordinary, no_early_exit)
            if not all(np.isfinite(values).all() and np.all(values >= 0)
                       for values in (scores, finer_scores, drift, exit_scores)):
                raise ValueError(f"Invalid prediction distance in {family}")
            output = directory / f"focused_{family}.txt"
            np.savetxt(
                output,
                np.column_stack((np.arange(1, 26), scores, finer_scores, drift, exit_scores)),
                fmt=("%d", "%.17g", "%.17g", "%.17g", "%.17g"),
                header=(f"{family}; MCMC {baseline}; reference {REFERENCE_SETTING}; "
                        f"finer {FINER_SETTING}; bank SHA-256 {u.sha256_of(bank)}\n"
                        "row mcmc_to_reference mcmc_to_finer reference_to_finer "
                        "early_exit_default_to_off"),
            )
            bad = np.flatnonzero((scores >= u.CHI2_TOLERANCE)
                                | (finer_scores >= u.CHI2_TOLERANCE)
                                | (drift >= u.CHI2_TOLERANCE)
                                | (exit_scores >= 0.1)) + 1
            failures.extend((family, int(row)) for row in bad)
            print(f"{family}: max MCMC-to-reference {scores.max():.6g}; "
                  f"MCMC-to-finer {finer_scores.max():.6g}; "
                  f"reference drift {drift.max():.6g}; "
                  f"early-exit change {exit_scores.max():.6g}; "
                  f"{len(bad)} failures", flush=True)
        self.assertFalse(
            failures,
            f"Focused rows outside native Δχ² < {u.CHI2_TOLERANCE} "
            f"or early-exit Δχ² < 0.1: {failures}",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--native-output", type=Path,
                        help="Fresh directory for the scan records and figure")
    choice.add_argument("--focused-output", type=Path,
                        help="Directory for 25-point focused scores")
    choice.add_argument("--redraw-native", type=Path,
                        help="Redraw the broad figure from the saved tables in this directory")
    parser.add_argument("--native-mpi", action="store_true")
    options = parser.parse_args()
    if options.native_mpi and options.native_output is None:
        parser.error("--native-mpi is for the broad scan only")
    if options.redraw_native is not None:
        from shared_test_units.figures import plot_native_integration
        plot_native_integration(
            directory=options.redraw_native, families=FAMILIES,
            n_candidates=None, tolerance=u.CHI2_TOLERANCE, keys=KEYS,
        )
        raise SystemExit(0)
    if options.native_mpi:
        os.environ["COCOA_NATIVE_MPI"] = "1"
        os.environ["COBAYA_NOMPI"] = "1"
    if options.native_output is not None:
        test = TestNativeIntegrationAccuracy("test_native_integration_accuracy")
        test.native_output = str(options.native_output)
    else:
        test = TestFocusedNativeAccuracy("test_focused_native_accuracy")
        test.focused_output = str(options.focused_output)
    result = unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite([test]))
    raise SystemExit(0 if result.wasSuccessful() else 1)
