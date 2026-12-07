"""Measure radial quadrature and CAMB convergence in the live DES Cluster examples.

The checks build the live EXAMPLE_EVALUATE1.yaml (4×2pt+N) and
EXAMPLE_EVALUATE2.yaml (6×2pt+N) likelihoods, not the frozen snapshot.
Both masks retain galaxy clustering. Every comparison evaluates two
predictions at the same parameter point, with the same mask, data and
precision matrix C^-1 (the inverse covariance of the retained rows), and
reports

    E = (d_ordinary - d_refined)^T C^-1 (d_ordinary - d_refined),

the numerical error of the ordinary settings in chi-squared units. The
refined prediction is the reference, so E would be zero for converged
settings. The signed change of chi-squared against the supplied data
is printed next to it as information only: away from the best fit it
measures the slope of the chi-squared, not the numerics.

Native integration. integration_accuracy is CosmoLike's global
integration level: a higher level selects more integration nodes (the
points where an integrand is evaluated). On top of it each probe has a
multiplier, integration_accuracy_xy, that scales the radial nodes of
that probe's angular spectrum alone; integration_accuracy_n does the
same for the cluster counts. The 4×2pt+N example runs level 1 with
local multipliers of 1; the 6×2pt+N example runs level 2 with cosmic
shear ×4 and galaxy–shear ×2, with its other local multipliers at 1.
test_native_* doubles one multiplier at a time and
requires that only that probe's block of the data vector changes. It
then reports E against level 3 with twice the count nodes, and requires
that restoring the ordinary settings restores the ordinary vector bit
for bit.

CAMB. test_camb_* refines one CAMB setting at a time (k_per_logint,
AccuracyBoost, kmax, neutrino_q_boost) and then all of them together
with the higher native integration ("joint"). Only that combined
comparison is asserted, E < 0.2, the accuracy target of the likelihoods;
the single-setting distances say which setting carries the error. A
failure means the ordinary settings of the examples do not meet the
target at these points; the printed per-setting lines show which
setting to raise.

Run from activated Cocoa with pytest -s. Each test owns a child process.
"""
from contextlib import chdir
from copy import deepcopy
import os
from pathlib import Path
import sys
import unittest

# Thread counts are read when the native libraries load, so they are set
# before NumPy and the interface are imported: four OpenMP threads unless
# COCOA_TEST_OMP_THREADS says otherwise, one BLAS thread, and no MPI in
# Cobaya.
os.environ["OMP_NUM_THREADS"] = os.environ.get("COCOA_TEST_OMP_THREADS", "4")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["COBAYA_NOMPI"] = "1"

import numpy as np

project = Path(__file__).resolve().parents[2]
root = project.parents[1]
sys.path.insert(0, str(project / "tests"))
import cocoa_test_utils as u

# The seven blocks of the joint data vector, in the native order:
# cosmic shear, galaxy-galaxy lensing, galaxy clustering, cluster x
# galaxy, cluster counts, cluster clustering, cluster lensing. Each
# label is also the suffix of that block's integration_accuracy_<label>.
probes = (
    "ss",
    "gs",
    "gg",
    "cg",
    "n",
    "cc",
    "cs",
)


def _configuration(example):
    """Read the live likelihood and its evaluation fiducial.

    Arguments:
      example = 1 (4×2pt+N) or 2 (6×2pt+N), the number of the
                EXAMPLE_EVALUATE yaml.

    Returns:
      (info, center): the Cobaya input without its sampler and output
      blocks, and the evaluate override point {parameter: value}.
    """
    from cobaya.yaml import yaml_load_file

    info = yaml_load_file(str(project / f"EXAMPLE_EVALUATE{example}.yaml"))
    center = info.pop("sampler")["evaluate"]["override"]
    info.pop("output", None)
    info["timing"] = False
    return info, center


def _points(
    model,  # the Cobaya model, which names the sampled parameters
    center,  # the evaluate override point of the yaml
):
    """Use the fiducial and move sampled parameters on either side of it.

    Three points: the fiducial, and two points where every sampled
    parameter moves by 1.5% of its value (0.001 when the value is zero)
    and H0 moves by 8 km/s/Mpc, down for "lower H0" and up for "higher
    H0". With the fiducial H0 = 69 the points sit at H0 = 61, 69, 77.

    Arguments:
      model  = the Cobaya model, which names the sampled parameters.
      center = the evaluate override point of the yaml.

    Returns:
      {label: {parameter: value}} with labels "fiducial", "lower H0" and
      "higher H0".
    """
    names = model.parameterization.sampled_params()
    fiducial = {name: center[name] for name in names}
    points = {"fiducial": fiducial}
    for label, sign in (("lower H0", -1), ("higher H0", 1)):
        point = {}
        for name, value in fiducial.items():
            offset = 0.015 * abs(value) if 0 != value else 0.001
            point[name] = value + sign * offset
        point["H0"] = fiducial["H0"] + sign * 8.
        points[label] = point
    return points


def _survey(ci):
    """Read the joint mask, data and metric in the native block order.

    Arguments:
      ci = the compiled interface, after the likelihood initialized it.

    Returns:
      (mask, data, precision, blocks): the Boolean mask of the full
      vector, the retained data, the inverse covariance of the retained
      rows, and {probe: (start, stop)} index ranges of each block in the
      full vector (np.r_[0, cumsum(sizes)] gives the block edges).

    Raises:
      AssertionError when the example masks out all of galaxy clustering.
    """
    mask = np.array(ci.get_mask_cluster(), dtype=bool)
    sizes = ci.compute_data_vector_cluster_sizes()
    edges = np.r_[0, np.cumsum(sizes)]
    assert len(sizes) == len(probes) and edges[-1] == len(mask)
    blocks = {}
    for index, probe in enumerate(probes):
        blocks[probe] = edges[index], edges[index + 1]
    start, stop = blocks["gg"]
    assert mask[start:stop].any(), "This example must retain galaxy clustering."
    data = np.array(ci.get_dv_masked_cluster())[mask]
    precision = np.array(ci.get_inv_cov_masked_cluster())[np.ix_(mask, mask)]
    return (
        mask,
        data,
        precision,
        blocks,
    )


def _prediction(
    model,  # initialized Cobaya model
    ci,  # compiled cluster interface
    point,  # sampled parameter values
    mask,  # retained data-vector rows
    data,  # observations on the retained rows
    precision,  # inverse covariance on the retained rows
):
    """Verify the native vector reproduces the likelihood at this point.

    The likelihood's chi-squared, -2 log L, must equal the chi-squared
    recomputed here from the native vector, so the vector compared below
    is the one the likelihood used.

    Returns:
      (vector, score): a copy of the full-length native vector and its
      chi-squared against the data.
    """
    result = model.logposterior(point, cached=False)
    assert np.isfinite(result.logpost), point
    vector = np.array(ci.compute_data_vector_cluster_masked(), copy=True)
    assert vector.shape == mask.shape and np.isfinite(vector).all()
    score = -2. * result.loglike
    residual = vector[mask] - data
    np.testing.assert_allclose(
        score,
        residual @ precision @ residual,
        rtol=1e-12,
        atol=1e-9,
    )
    return vector, score


def _report(
    label,  # the printed description of the comparison
    baseline,  # (vector, chi2) at the ordinary settings
    refined,  # (vector, chi2) at the refined settings
    mask,  # retained data-vector rows
    precision,  # inverse covariance on the retained rows
):
    """Report the prediction distance and baseline-minus-refined fit change.

    Arguments:
      label    = the printed description of the comparison.
      baseline = (vector, chi2) at the ordinary settings.
      refined  = (vector, chi2) at the refined settings.
      mask, precision = the retained rows and their inverse covariance.

    Returns:
      E, the distance between the two retained vectors; it must be
      finite and nonnegative.
    """
    delta = (baseline[0] - refined[0])[mask]
    distance = delta @ precision @ delta
    change = baseline[1] - refined[1]
    assert np.isfinite(distance) and 0. <= distance and np.isfinite(change)
    print(f"{label:50s}  E={distance:.6g}  observed Δχ²={change:+.6g}", flush=True)
    return distance


def _native_settings(like):
    """Read the likelihood's production boost, level and projection factors.

    Returns:
      the keyword arguments of ci.init_accuracy_boost at the settings the
      likelihood uses; a multiplier the yaml does not set reads as 1.
    """
    settings = {
        "accuracy_boost": like.accuracyboost,
        "integration_accuracy": like.integration_accuracy,
    }
    for probe in probes:
        name = f"integration_accuracy_{probe}"
        settings[name] = getattr(
            like,
            name,
            1.,
        )
    return settings


def _check_native(example):
    """Compare orders at fixed CAMB tables and check the changed block.

    At each point the likelihood evaluates once; the CAMB tables then
    stay fixed while ci.init_accuracy_boost changes the native settings
    and the data vector is recomputed. Asserted: doubling one probe's
    multiplier changes that block and leaves every other entry bitwise
    equal, and the ordinary settings return the ordinary vector bit for
    bit. Reported: E for each doubled multiplier and for level 3 with
    integration_accuracy_n = 2.

    Arguments:
      example = 1 (4×2pt+N) or 2 (6×2pt+N).
    """
    from cobaya.model import get_model
    import cosmolike_des_cluster_interface as ci

    info, center = _configuration(example)
    like_name, = info["likelihood"]
    with chdir(root), get_model(info) as model:
        like = model.likelihood[like_name]
        assert 0 == like.use_emulator and (1 if example == 1 else 2) == like.integration_accuracy
        native = _native_settings(like)
        (
            mask,
            data,
            precision,
            blocks,
        ) = _survey(ci)
        for label, point in _points(model, center).items():
            baseline = _prediction(
                model,
                ci,
                point,
                mask,
                data,
                precision,
            )
            for probe, (start, stop) in blocks.items():
                # a block the mask removes entirely is absent from this
                # likelihood (4×2pt+N has no cosmic shear, for example)
                if not mask[start:stop].any():
                    continue
                key = f"integration_accuracy_{probe}"
                settings = dict(native)
                settings[key] *= 2.
                ci.init_accuracy_boost(**settings)
                changed = np.array(ci.compute_data_vector_cluster_masked(), copy=True)
                np.testing.assert_array_equal(changed[:start], baseline[0][:start])
                np.testing.assert_array_equal(changed[stop:], baseline[0][stop:])
                assert not np.array_equal(changed[start:stop], baseline[0][start:stop])
                refined = changed, ci.compute_chi2_cluster(changed)
                _report(
                    f"EX{example} {label} {probe} doubled order",
                    baseline,
                    refined,
                    mask,
                    precision,
                )

            ci.init_accuracy_boost(
                **dict(
                    native,
                    integration_accuracy=3,
                    integration_accuracy_n=2.,
                ),
            )
            vector = np.array(ci.compute_data_vector_cluster_masked(), copy=True)
            reference = vector, ci.compute_chi2_cluster(vector)
            _report(
                f"EX{example} {label} ordinary vs higher native orders",
                baseline,
                reference,
                mask,
                precision,
            )
            ci.init_accuracy_boost(**native)
            np.testing.assert_array_equal(
                ci.compute_data_vector_cluster_masked(),
                baseline[0],
            )


def _check_camb(example):
    """Check CAMB spacing, transfer accuracy and coverage at ordinary native orders.

    Each trial builds a new model with some CAMB settings raised:
    k_per_logint (wavenumber samples per logarithmic interval),
    AccuracyBoost (CAMB's overall accuracy), kmax (the largest wavenumber,
    in 1/Mpc; the likelihood's kmax_boltzmann is raised with it) and
    neutrino_q_boost (the sampling of the massive-neutrino momentum
    distribution). After every evaluation the settings CAMB actually used
    are read back and compared with the request, so a silently ignored
    setting cannot pass as converged. The mask, data and precision must
    be identical across trials.

    Asserted: the "joint" trial, all CAMB settings raised and the native
    integration refined as in _check_native, gives E < 0.2 against the
    ordinary prediction at every point. Reported: E of every single-setting
    trial against the ordinary prediction and against the joint one.

    Arguments:
      example = 1 (4×2pt+N) or 2 (6×2pt+N).
    """
    from cobaya.model import get_model
    import cosmolike_des_cluster_interface as ci

    config, center = _configuration(example)
    like_name, = config["likelihood"]
    # {trial: (CAMB extra_args overrides, likelihood kmax_boltzmann or
    # None to keep the yaml value)}
    trials = {
        "ordinary": ({}, None),
        "spacing": ({"k_per_logint": 25}, None),
        "transfer boost": ({"AccuracyBoost": 1.5}, None),
        "coverage": ({"kmax": 20.}, 20.),
        "neutrino momenta": ({"Accuracy.neutrino_q_boost": 1.25}, None),
        "joint": (
            {
                "k_per_logint": 25,
                "AccuracyBoost": 1.5,
                "kmax": 20.,
                # 1.5 × 1.5 > 2 makes CAMB use five momentum nodes;
                # 1.5 × 1.25 would leave the joint trial at four.
                "Accuracy.neutrino_q_boost": 1.5,
            },
            20.,
        ),
    }
    survey_metric = None
    results = {}
    combined = {}
    with chdir(root):
        for trial, (overrides, native_kmax) in trials.items():
            info = deepcopy(config)
            results[trial] = {}
            if native_kmax is not None:
                info["likelihood"][like_name]["kmax_boltzmann"] = native_kmax
            camb = info["theory"]["camb"]
            camb["stop_at_error"] = True
            requested = camb["extra_args"]
            requested.update(overrides)
            with get_model(info) as model:
                like = model.likelihood[like_name]
                assert 0 == like.use_emulator and (1 if example == 1 else 2) == like.integration_accuracy
                (
                    mask,
                    data,
                    precision,
                    _,
                ) = _survey(ci)
                native = _native_settings(like)
                if survey_metric is None:
                    survey_metric = (
                        mask,
                        data,
                        precision,
                    )
                else:
                    for values, reference in zip(
                        (
                            mask,
                            data,
                            precision,
                        ),
                        survey_metric,
                        strict=True,
                    ):
                        np.testing.assert_array_equal(values, reference)
                for label, point in _points(model, center).items():
                    prediction = _prediction(
                        model,
                        ci,
                        point,
                        mask,
                        data,
                        precision,
                    )
                    _, transfers = model.theory["camb.transfers"].get_CAMB_transfers()
                    params = transfers.Params
                    boost = params.Accuracy.AccuracyBoost
                    q_boost = params.Accuracy.neutrino_q_boost
                    assert params.num_nu_massive == requested["num_massive_neutrinos"]
                    assert boost == requested["AccuracyBoost"]
                    assert q_boost == requested.get("Accuracy.neutrino_q_boost", 1.)
                    assert params.Transfer.k_per_logint == requested["k_per_logint"]
                    # The kmax CAMB uses is the largest of the request, the
                    # likelihood's own request kmax_boltzmann x accuracyboost
                    # and, with nonlinear lensing on, CAMB's lensing kmax of
                    # 5 x AccuracyBoost x NonlinSourceBoost.
                    effective_kmax = max(
                        requested["kmax"],
                        like.kmax_boltzmann * like.accuracyboost,
                    )
                    if params.NonLinear in ("NonLinear_lens", "NonLinear_both") and params.DoLensing:
                        effective_kmax = max(
                            effective_kmax,
                            5. * boost * params.Accuracy.NonlinSourceBoost,
                        )
                    assert params.Transfer.kmax == effective_kmax
                    print(
                        f"EX{example} {label} {trial}: CAMB boost={boost:g} "
                        f"k_per_logint={params.Transfer.k_per_logint} "
                        f"effective kmax={effective_kmax:g} neutrino_q_boost={q_boost:g}",
                    )
                    results[trial][label] = prediction
                    if "joint" == trial:
                        # Reuse the higher CAMB fields for the native refinement.
                        ci.init_accuracy_boost(
                            **dict(
                                native,
                                integration_accuracy=3,
                                integration_accuracy_n=2.,
                            ),
                        )
                        vector = np.array(
                            ci.compute_data_vector_cluster_masked(),
                            copy=True,
                        )
                        combined[label] = vector, ci.compute_chi2_cluster(vector)
                        ci.init_accuracy_boost(**native)

    for label, prediction in combined.items():
        distance = _report(
            f"EX{example} {label} combined native and CAMB",
            results["ordinary"][label],
            prediction,
            mask,
            precision,
        )
        assert 0.2 > distance, f"EX{example} {label}: combined E = {distance:.6g} must be below 0.2"
    for trial, predictions in results.items():
        for label, prediction in predictions.items():
            if "ordinary" != trial:
                _report(
                    f"EX{example} {label} CAMB ordinary → {trial}",
                    results["ordinary"][label],
                    prediction,
                    mask,
                    precision,
                )
            if trial not in ("ordinary", "joint"):
                _report(
                    f"EX{example} {label} CAMB {trial} → joint",
                    prediction,
                    results["joint"][label],
                    mask,
                    precision,
                )


class TestProjectionAccuracy(unittest.TestCase):
    """Exercise the ordinary radial resolutions on both joint masks.

    Each method runs in its own child process (u.own_process): the
    compiled interface holds one data-vector layout per process.
    """

    @u.own_process(__file__)
    def test_native_4x2ptn(self):
        """Check gg and the active cluster blocks of the 4×2pt+N likelihood."""
        _check_native(1)

    @u.own_process(__file__)
    def test_native_6x2ptn(self):
        """Check the full 6×2pt+N projection, including all six lens bins."""
        _check_native(2)

    @u.own_process(__file__)
    def test_camb_4x2ptn(self):
        """Refine CAMB against the ordinary 4×2pt+N likelihood."""
        _check_camb(1)

    @u.own_process(__file__)
    def test_camb_6x2ptn(self):
        """Refine CAMB against the ordinary 6×2pt+N likelihood."""
        _check_camb(2)


if "__main__" == __name__:
    unittest.main(verbosity=2)
