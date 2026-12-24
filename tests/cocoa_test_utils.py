"""Shared harness for the des_cluster unit tests: the project's data
bound to the shared Cocoa test machinery.

The harness is the code every test uses to build a Cobaya model from a
stored configuration, evaluate chi2 and compare it with a stored
reference value. The machinery itself (frozen-state verification, the
chi2 pipeline, worker-subprocess isolation, the race check, and the
terminal reports) lives in
external_modules/code/cosmolike_core/shared_test_units/. A worker
subprocess is a separate Python process started for one evaluation, so
the C globals of one configuration never meet another; the race check
evaluates the fiducial point, nine other cosmologies and the fiducial
point again in one process, and a change of the last chi2 reveals state
leaking between evaluations or a race between OpenMP threads.

This file carries what is des_cluster's alone: the examples table
covering BOTH data sets of the project (examples 1-2: the two cluster
combinations of arXiv 2503.13631, example1 = 4x2pt + N and
example2 = 6x2pt + N, on the synthetic DES Y6-like data set;
examples 3-4: the galaxy-only likelihoods, example3 = cosmic shear
and example4 = 3x2pt with its 2x2pt reduction, on the DES Y3
placeholder data set), the TATT point and the generated data vectors
of the galaxy-only examples, the high-accuracy settings of the
accuracy checks, and the process isolation of the galaxy tests that
build their models in process. It binds all of it to ONE
shared_test_units.CocoaTestHarness instance whose methods are re-exported
here under the names the test modules use, so the test modules and
generate_frozen_reference.py import everything from this module.

The intrinsic-alignment model of the cluster examples is NLA: the
cluster lensing code has no TATT, so examples 1-2 carry no TATT
dataset and no TATT test. The galaxy-only likelihoods run both
models, so examples 3-4 carry both variants. has_tatt() tells the
two kinds apart.

The frozen-state rule: everything a test evaluates (configurations,
data files, reference chi2 values) lives under tests/frozen/, a
snapshot taken by generate_frozen_reference.py, so a change of the live
project cannot change what a test compares. tests/manifest_sha256.json
pins every snapshot file byte for byte (a SHA-256 digest is a
fingerprint of a file's bytes), and the digests are verified before any
model is built; refreshing the frozen state is a deliberate maintainer
action (generate_frozen_reference.py --overwrite).
"""

import os
import sys

# ---- tests/ paths -----------------------------------------------------------

# Everything the tests read or write lives relative to this folder, so
# the suite works no matter which directory pytest is launched from
# (__file__ is this module's own path; dirname strips the file name).
TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
FROZEN_DIR = os.path.join(TESTS_DIR, "frozen")
MANIFEST_FILE = os.path.join(TESTS_DIR, "manifest_sha256.json")
REFERENCE_FILE = os.path.join(FROZEN_DIR, "reference_chi2.json")

# ---- the shared machinery ---------------------------------------------------

# The import is path-based (tests/ is three levels below Cocoa/, which
# holds external_modules/code/cosmolike_core) so it works before
# start_cocoa.sh's python-path setup runs.
_CORE_DIR = os.path.abspath(
    os.path.join(
        TESTS_DIR,
        "..",
        "..",
        "..",
        "external_modules",
        "code",
        "cosmolike_core",
    ),
)
if _CORE_DIR not in sys.path:
    sys.path.insert(0, _CORE_DIR)
import shared_test_units as _cct
# shared_test_units.suites holds the factories that build whole shared
# test classes bound to this module; the project's test files assign
# their return values to the module-level names pytest collects
from shared_test_units import suites as _cct_suites
# shared_test_units.freeze is the shared machinery behind the
# maintainer tool generate_frozen_reference.py
from shared_test_units import freeze as _cct_freeze

# ---- the project data ------------------------------------------------------

# The cluster examples' shipped data_file is SYNTHETIC: the joint data
# vector data/des_cluster_y6.datavector was regenerated at the examples'
# fiducial point with the current halo model. The frozen reference chi2
# is zero for both cluster combinations (tests/frozen/reference_chi2.json).
# The fiducial therefore sits close to the chi2 minimum, where the chi2
# responds quadratically to tiny theory changes and a chi2 comparison
# measures the numerics. Examples 1-2 therefore evaluate against their own
# frozen data_file and carry no "nla_dataset" key (the harness then keeps
# the shipped data_file).

# The galaxy-only examples' shipped data_file is REAL data (the DES-Y3
# measurement, the placeholder data set copied from the project
# des_y3), and the example cosmology is not a best fit of it: the chi2
# sits far from the minimum, where it responds LINEARLY to tiny theory
# changes. A chi2 comparison evaluated there reports alarming shifts
# that say nothing about the numerics near a fit. The NLA variants of
# examples 3-4 therefore evaluate against a SYNTHETIC data vector,
# generated with the default (NLA) model at the fiducial point during
# the freeze, and the TATT variants against a vector generated WITH
# TATT at the TATT point, for the same reason (against an NLA-based
# vector the TATT chi2 would sit away from its minimum): at its own
# minimum the chi2 response is quadratic and stable. One full-length
# vector per IA model, generated from the 3x2pt example, serves every
# galaxy-only probe (the other probes' masks select their sections).
# Every generated vector: {".dataset" filename: (source example, TATT?)}.
SYNTHETIC_VECTORS = {
    "synthetic_des_y3.dataset": ("example4", False),
    "tatt_des_y3.dataset": ("example4", True),
}

# TATT (Tidal Alignment and Tidal Torquing) is an intrinsic-alignment
# model with tidal second-order terms. The frozen configurations use the
# power-law redshift evolution (IA_redshift_evolution 3) with CosmoLike's
# pivot redshift z_piv = 0.62:
#   - A1(z) = A1_1 ((1+z)/1.62)^A1_2, the tidal-alignment amplitude, the
#     only term of NLA;
#   - A2(z) = A2_1 ((1+z)/1.62)^A2_2, the tidal-torquing amplitude;
#   - b_TA = BTA_1, the density weighting of the alignment term, the same
#     at every redshift.
# Under NLA the A2 and b_TA terms are zero, whatever values the point holds.
# Only the galaxy-only examples sample these parameters
# (likelihood/params_source.yaml); the cluster examples fix them
# (params_source_y6.yaml) and are never evaluated with TATT.
#
# TATT_POINT is the weak TATT point. The TATT tests write these values
# over the frozen galaxy-only point, where DES_A2_1 and DES_BTA_1 are zero
# and DES_A2_2 is already -1.51541; A1 keeps its frozen value. DES_A2_1
# and DES_BTA_1 are small (0.05), so the tidal second-order terms change
# the prediction only a little: an error in them can stay inside the 0.2
# chi2 band of the TATT tests.
#
# TATT_POINT is also the anchor of the TATT Fisher work. The TATT chi2
# references, the TATT data vector (SYNTHETIC_VECTORS above) and the TATT
# accuracy checks, whose Fisher matrices and focused points take their
# TATT coefficients from it, all start from it. It therefore stays as it
# is, and the strong TATT point below checks the second-order terms.
TATT_POINT = {
    "DES_A2_1": 0.05,
    "DES_BTA_1": 0.05,
    "DES_A2_2": -1.51541,
}

# The strong TATT point is a separate record,
# tests/frozen/strong_tatt_example4.json, with its saved vector in
# frozen/data/strong_tatt_example4.modelvector; the test
# test_strong_tatt_frozen_point of data_vector/test_examples.py reads it.
# Its values are the maximum a posteriori (MAP) point, the sample with the
# largest posterior, of a DES Y6 LCDM cosmic-shear chain of the TATT-4
# model, in which bias_ta = 1 is fixed:
# 12pt_wolensbin2_lin_lcdm_DV0723_R0723.txt, row 18771.
#
# DES writes each amplitude as A_DES ((1+z)/1.3)^alpha, with the pivot
# z = 0.3. The same A(z) at every redshift z needs the same exponent alpha
# and the amplitude A_CL = A_DES (1.62/1.3)^alpha at the CosmoLike pivot.
# The five values, with the DES values they come from:
#   - DES_A1_1  = +0.600526  (a1 = +0.565909)
#   - DES_A1_2  = +0.269801  (alpha1)
#   - DES_A2_1  = -0.937845  (a2 = -0.856641)
#   - DES_A2_2  = +0.411545  (alpha2)
#   - DES_BTA_1 = 1.0        (bias_ta, which has no redshift dependence)
# The test writes all five over the TATT variant of the frozen galaxy-only
# (optical) 3x2pt example4 point, so A1 changes as well. Here |A2| and b_TA are
# about 20 times their values at TATT_POINT, so the tidal terms weigh far more
# in the data vector.

# The higher-order point is a second separate record,
# tests/frozen/higher_order_example4.json, with its saved vector in
# frozen/data/higher_order_example4.modelvector; the test
# test_higher_order_frozen_point of data_vector/test_examples.py reads it.
# It evaluates the frozen galaxy-only (optical) 3x2pt example4 with NLA
# and sets three terms, each to one value for all lens bins:
#   - DES_B2_1 to DES_B2_5, the quadratic galaxy bias b2, zero at every
#     other frozen point;
#   - DES_BMAG_1 to DES_BMAG_5, the magnification bias b_mag, here in
#     galaxy-shear (gs, galaxy-galaxy lensing) computed without the Limber
#     approximation: the record sets adopt_limber_gs: 0 for this point
#     only. The frozen 3x2pt, 2x2pt and cluster points also carry a
#     nonzero b_mag, but every frozen configuration computes gs with
#     Limber (adopt_limber_gs: 1);
#   - DES_PM1 to DES_PM5, the point masses, zero at every other frozen
#     point: amplitudes, in 10^13 Msun/h, of a 1/theta^2 term that only the
#     real-space gamma_t(theta) carries.
# The values differ from survey to survey.

# High-accuracy settings for the accuracy advisory checks
# (test_accuracy.py): the same physics evaluated with the numerical
# knobs pushed far beyond the defaults (the CAMB side,
# HIGH_ACCURACY_CAMB_EXTRA_ARGS, is shared by every project and lives
# in shared_test_units).
HIGH_ACCURACY_LIKELIHOOD = {
    "adopt_limber_ss": 0,
    "nonlimber_tolerance_ss": 0.0,
    # boost 3, not higher: the examples warn that the integration
    # tables of the project this one was created from (desy1xplanck)
    # broke down above 3, and a breakdown would read as a huge
    # "numerical error" of the defaults
    "accuracyboost": 3.0,       # default 1.0
    "internal_accuracyboost": 2.0, # default 1.0 (denser convolution grid)
    # the global integration level: the fixed-order radial quadratures
    # of the angular spectra and of the cluster statistics reach their
    # largest rule, 8192 nodes per panel, at level 7, so 10 is at the top
    # of those ladders; a few rules keep growing with the level (the
    # galaxy cross-bin rule, the 60 (1 + level) redshift-table rule of
    # redshift_spline.c)
    "integration_accuracy": 10,  # default 1 (cluster), 0 (galaxy-only)
    "lmax": 200000,             # default 75000
    "kmax_boltzmann": 40.0,     # default 10.0 (cosmic shear: 7.5)
}

# The native integration scan holds these transfer settings fixed while it
# varies only the CosmoLike quadrature. They match the live cluster Evaluate
# and MCMC examples, so a CAMB change cannot be mistaken for quadrature drift.
NATIVE_SCAN_CAMB = {"AccuracyBoost": 1.05, "k_per_logint": 10, "kmax": 10.0}

# The complete-model cost diagnostic scores the joint cluster vector and
# varies all seven probe-specific radial integration controls.
ACCURACY_DIAGNOSTIC_CLUSTER = True
ACCURACY_DIAGNOSTIC_ALLOWED_LIKELIHOODS = (
    "des_cluster.combo_4x2pt_N", "des_cluster.combo_6x2pt_N",
)
ACCURACY_DIAGNOSTIC_LOCAL_KEYS = (
    "integration_accuracy_ss", "integration_accuracy_gs", "integration_accuracy_gg",
    "integration_accuracy_cg", "integration_accuracy_n",
    "integration_accuracy_cc", "integration_accuracy_cs",
)
ACCURACY_DIAGNOSTIC_NATIVE_FAMILIES = ("cluster_4x2pt_N", "cluster_6x2pt_N")
# The ordinary 6×2pt+N shear factor is 4. The high-controls comparison
# uses the same factor at the anchor and an independently finer factor 5.
# Both are measured and the reference stability guard decides validity.
ACCURACY_DIAGNOSTIC_ANCHOR_LOCAL_FACTOR = 4
ACCURACY_DIAGNOSTIC_FINER_LOCAL_FACTOR = 5

# The N-random-models check (test_accuracy.py) compares the default and
# the high-accuracy settings at 50 points drawn from a prior.
# NMODELS_CURRENT_PRIOR = True draws them from the sampled priors and the
# joint prior cuts of the live NLA evaluation yaml of the example, with
# that yaml's own CAMB settings.
#
# The "provenance" entry of EXAMPLES names that example; it does not by
# itself say which copy of the yaml the check reads. example_yaml_path in
# shared_test_units/baseline_yamls.py chooses the copy:
#   - in a test run, COCOA_TEST_YAMLS names the folder of the run's working
#     copies (tests/data_vector/run_end_to_end.sh exports it). An example
#     with a committed baseline in tests/baseline_yamls/ and a working copy
#     is read from the working copy, which can hold settings chosen earlier
#     in this run. Any other example keeps the named path;
#   - outside a run, the check reads the named path, here the example at
#     the project root;
#   - a caller that requires a baseline (require_baseline, as in
#     nonlimber_joint_refinement.py) reads the committed baseline outside
#     a run and requires the working copy in a run.
#
# The check runs on the optical 3x2pt example only; the pair is (EXAMPLES
# key, plot label).
NMODELS_CURRENT_PRIOR = True
NMODELS_EXAMPLES = (("example4", "DES Cluster - 3×2pt"),)


# The frozen configurations. "likelihood" is the cobaya component
# name, needed to reach that block inside the loaded info dictionary;
# "provenance" names the example's evaluation yaml, relative to the
# project; the N-random-models comment above says which copy of it that
# check reads. freeze_example (shared_test_units/freeze.py) writes the
# "frozen_module" snapshot in frozen/ from this named path itself.
# Examples 1-2 read the one joint data vector and covariance of the
# synthetic DES Y6-like data set (ss, gs, gg, cg, N, cc, cs; 2812
# entries); each combination's mask selects its blocks. Examples 3-4
# (and example4's 2x2pt reduction) read the DES-Y3 placeholder data
# set (ss, gs, gg; 900 entries) through the generated vectors above:
# "nla_dataset" and "tatt_dataset" name the descriptor each IA model
# evaluates against. An entry without "tatt_dataset" has no TATT
# variant (has_tatt below).
EXAMPLES = {
    # CL+GC: cluster counts N, cluster lensing, cluster clustering,
    # cluster x galaxy, and galaxy clustering of MagLim bins 1-3
    "example1": {
        "frozen_module": "frozen_config_example1.py",
        "provenance": "EXAMPLE_EVALUATE1.yaml",
        "likelihood": "des_cluster.combo_4x2pt_N",
    },
    # CL+3x2pt: the blocks of example1 plus the galaxy 3x2pt (cosmic
    # shear, galaxy-galaxy lensing, galaxy clustering of all six bins)
    "example2": {
        "frozen_module": "frozen_config_example2.py",
        "provenance": "EXAMPLE_EVALUATE2.yaml",
        "likelihood": "des_cluster.combo_6x2pt_N",
    },
    # cosmic shear alone (xi+ and xi-)
    "example3": {
        "frozen_module": "frozen_config_example3.py",
        "provenance": "EXAMPLE_EVALUATE3.yaml",
        "likelihood": "des_cluster.cosmic_shear",
        "tatt_dataset": "tatt_des_y3.dataset",
        "nla_dataset": "synthetic_des_y3.dataset",
    },
    # 3x2pt: cosmic shear, galaxy-galaxy lensing, galaxy clustering
    "example4": {
        "frozen_module": "frozen_config_example4.py",
        "provenance": "EXAMPLE_EVALUATE4.yaml",
        "likelihood": "des_cluster.combo_3x2pt",
        "tatt_dataset": "tatt_des_y3.dataset",
        "nla_dataset": "synthetic_des_y3.dataset",
    },
    # example4 with the likelihood renamed: the same options and data,
    # with cosmolike selecting galaxy clustering plus galaxy-galaxy
    # lensing only
    "example4_2x2pt": {
        "frozen_module": "frozen_config_example4_2x2pt.py",
        "provenance": "EXAMPLE_EVALUATE4.yaml",
        "source_likelihood": "des_cluster.combo_3x2pt",
        "likelihood": "des_cluster.combo_2x2pt",
        "tatt_dataset": "tatt_des_y3.dataset",
        "nla_dataset": "synthetic_des_y3.dataset",
    },
}


# ---- project-independent constants ------------------------------------------

# These are identical in every project and live in the core module, where
# each carries the reason for its value: REQUIRED_OMP_THREADS = "4", the
# thread count of the race tests and workers (one thread could not show a
# race); CHI2_TOLERANCE = 0.2, the largest |chi2(now) - chi2(reference)| a
# reference test accepts; RACE_TOLERANCE = 1e-4, the float noise allowed
# between two evaluations of the same point; RACE_PERTURBATIONS, the nine
# cosmologies of the race test; HIGH_ACCURACY_CAMB_EXTRA_ARGS, the CAMB
# side of the accuracy checks.
REQUIRED_OMP_THREADS = _cct.REQUIRED_OMP_THREADS
CHI2_TOLERANCE = _cct.CHI2_TOLERANCE
RACE_TOLERANCE = _cct.RACE_TOLERANCE
RACE_PERTURBATIONS = _cct.RACE_PERTURBATIONS
HIGH_ACCURACY_CAMB_EXTRA_ARGS = _cct.HIGH_ACCURACY_CAMB_EXTRA_ARGS

# Optical TATT compares the two Python grids against CFASTPT at the same
# 30 alignment points (test_fastpt.py). The cluster likelihoods use NLA
# and do not enter. The CFASTPT vector at each point is the reference, and
# the largest Delta chi^2 of the default Python grids must stay below 0.2,
# the numerical-accuracy target of the likelihoods.
FASTPT_COMPARISON_TOLERANCE = 0.2
# The settings of the Python FAST-PT theory block: the default grids
# (accuracyboost and internal_accuracyboost 1) and the doubled grids,
# which show whether a difference comes from the grid resolution. Both
# keep the theory block's defaults: the input spectrum is computed to
# kmax_boltzmann = 7.5 1/Mpc and log-extrapolated to extrap_kmax = 250
# 1/Mpc.
FASTPT_LOW_SETTINGS = {
    "accuracyboost": 1.0,
    "internal_accuracyboost": 1.0,
    "kmax_boltzmann": 7.5,
    "extrap_kmax": 250.0,
}
FASTPT_HIGH_SETTINGS = {
    "accuracyboost": 2.0,
    "internal_accuracyboost": 2.0,
    "kmax_boltzmann": 7.5,
    "extrap_kmax": 250.0,
}

# ---- the harness -----------------------------------------------------------

# One instance binds the shared machinery to this project's data;
# everything below re-exports its functions under the names the test
# modules import.
# No project-wide nla_dataset: the galaxy-only entries name their own,
# and the cluster entries must keep their shipped data_file.
FASTPT_COMPARISON_POINTS = _cct.fastpt_comparison_points(prefix="DES")

_H = _cct.CocoaTestHarness(
    worker_file=__file__,
    interface_module="cosmolike_des_cluster_interface",
    examples=EXAMPLES,
    tatt_point=TATT_POINT,
    accuracy_knobs=[],
    high_accuracy_likelihood=HIGH_ACCURACY_LIKELIHOOD,
    fastpt_low_settings=FASTPT_LOW_SETTINGS,
    fastpt_high_settings=FASTPT_HIGH_SETTINGS,
    fastpt_points=FASTPT_COMPARISON_POINTS,
)

# ---- module functions re-exported from the core (no project state) ----------
require_cocoa_environment = _cct.require_cocoa_environment
assert_omp_threads = _cct.assert_omp_threads
sha256_of = _cct.sha256_of
make_model = _cct.make_model
evaluate_chi2 = _cct.evaluate_chi2
_load_datavector = _cct._load_datavector
report_chi2_test = _cct.report_chi2_test
report_race_test = _cct.report_race_test
report_accuracy = _cct.report_accuracy
report_fastpt_comparison = _cct.report_fastpt_comparison

# ---- bound methods of the harness (the machinery, project-bound) ------------
compute_manifest = _H.compute_manifest
verify_frozen = _H.verify_frozen
load_reference = _H.load_reference
_frozen_module = _H._frozen_module
load_frozen_info = _H.load_frozen_info
load_frozen_point = _H.load_frozen_point
build_point = _H.build_point
has_tatt = _H.has_tatt
_single_model_chi2_impl = _H._single_model_chi2_impl
_ten_in_a_row_impl = _H._ten_in_a_row_impl
single_model_chi2 = _H.single_model_chi2
ten_in_a_row_chi2 = _H.ten_in_a_row_chi2
# the worker subprocess loads this file by path and calls _worker by
# name (shared_test_units._WORKER_DRIVER), so this re-export is
# load-bearing even though no test module calls it
_worker = _H._worker
# the setting-sequence worker (setting_sequence_suite spawns it)
_sequence_worker = _H._sequence_worker
_run_isolated = _H._run_isolated
_fastpt_comparison_block = _H._fastpt_comparison_block
cfastpt_vs_fastpt_chi2s = _H.cfastpt_vs_fastpt_chi2s

# ---- one data set per process -----------------------------------------------

# The mechanism and its documentation live in shared_test_units/: a
# process may initialize only one data-vector layout, and this suite
# holds two - the cluster examples (the 2812-entry joint vector, six
# lens bins) and the galaxy-only examples (900 entries, five lens
# bins). The cluster ladder (test_cache_consistency.py) keeps the
# pytest process; every galaxy-only in-process test runs under
# @own_process(__file__), so the two layouts never meet.
OWN_PROCESS_FLAG = _cct.OWN_PROCESS_FLAG
own_process = _cct.own_process


# ---- shared test-class factories (bound by the test files) ------------------
example_suite = _cct_suites.example_suite
accuracy_suite = _cct_suites.accuracy_suite
fastpt_reference_suite = _cct_suites.fastpt_reference_suite
fastpt_sweep_suite = _cct_suites.fastpt_sweep_suite
ee2_suite = _cct_suites.ee2_suite
nonlinear_suite = _cct_suites.nonlinear_suite
photoz_conventions_suite = _cct_suites.photoz_conventions_suite
nonlimber_suite = _cct_suites.nonlimber_suite
lowrank_gg_suite = _cct_suites.lowrank_gg_suite
cache_ladder_suite = _cct_suites.cache_ladder_suite
setting_sequence_suite = _cct_suites.setting_sequence_suite
common_sequences = _cct_suites.common_sequences
nonlimber_tolerance_suite = _cct_suites.nonlimber_tolerance_suite
freeze_main = _cct_freeze.freeze_main
