"""Check the non-Limber clustering engines and their early-exit tolerance.

Below a multipole cap (lmax_nonlimber, 150 here), the galaxy clustering
spectra C_l^gg are computed without the Limber approximation, which
fails at low l for kernels that overlap in redshift. The tests, each
documented next to its class, run on the frozen galaxy 3x2pt
configuration (example4):

  - TestNonLimberLowrankGG: the FKEM and low-rank SVD clustering engines
    agree at the frozen fiducial;
  - TestNonLimberTolerance: the early-exit tolerance, the FKEM hand-off
    and the noise they put into finite-difference derivatives.

A failure means that a non-Limber setting does not reach the C code,
changes the wrong block, leaves state behind, or moves the frozen chi2;
each message names the setting.

Run from the Cocoa/ folder (start_cocoa.sh sourced):

    python -m pytest -s ./projects/des_cluster/tests/data_vector/test_nonlimber.py
"""

import os

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load, so
# this must run before any cobaya/cosmolike import in the process.
os.environ["OMP_NUM_THREADS"] = os.environ.get("COCOA_TEST_OMP_THREADS", "4")

import sys
import unittest

# The tests folder is not a package; put it on the import path so the
# shared harness resolves no matter where pytest was launched from.
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
import cocoa_test_utils as u

# Unit test: FKEM vs low-rank SVD non-Limber clustering.
#
# The likelihood yaml key nonlimber_lowrank_gg picks the engine behind
# the non-Limber galaxy clustering C_l^gg (active when
# adopt_limber_gg: 0):
#
#   nonlimber_lowrank_gg: 0 - FKEM (Fang, Krause, Eifler & MacCrann,
#       arXiv:1911.11947): an FFTLog integral of the separable linear
#       spectrum plus, in Limber, what linear theory misses. The
#       default of every project.
#   nonlimber_lowrank_gg: 1 - the low-rank SVD engine
#       (C_cl_tomo_lowrank in cosmo2D_nonlimber_svd.c): the full nonlinear sqrt(P_g)
#       decomposed into a short sum of separable terms, each projected
#       by FFTLog, so the density-density term needs no Limber hand-off
#       at any multipole. Built for thin spectroscopic lens bins; on
#       this project's wide bins it is a consistency check.
#
# Both are exact low-l projections, so the engine difference is small -
# the SVD's rank truncation against FKEM's Limber hand-off of the
# nonlinear density term - and the runtimes are comparable (wide bins
# bring few rank rows). This test freezes both statements.
#
# The engine flag touches only galaxy clustering, so the test runs the
# galaxy 3x2pt without the cluster probes (example4): the cluster
# blocks could only dilute the comparison. It evaluates that frozen
# fiducial (NLA) three times in one process (FKEM, SVD, FKEM again)
# and computes
#
#     delta chi2 = delta^T C^-1 delta,
#     delta = dv(FKEM) - dv(SVD),
#
# with C^-1 the masked inverse covariance. It also reports each
# engine's steady-state evaluation time (informational).
#
# Assertions (the shared factory's five checks):
#   1. delta chi2 is above a dead-flag floor: the flag reaches the C
#      code and the clustering cache notices the change;
#   2. only clustering entries change: cosmic shear, galaxy-galaxy
#      lensing, and every other block are bitwise equal;
#   3. switching back to FKEM reproduces the first data vector bitwise;
#   4. delta chi2 matches the value measured for this project
#      (DCHI2_MEASURED below) to 10%: a change in either non-Limber
#      engine, the kernels, or the covariance shows up here;
#   5. the FKEM default reproduces the frozen reference chi2 (checked
#      last, so an out-of-date snapshot cannot hide checks 1-4).
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/des_cluster/tests/data_vector/test_nonlimber.py::TestNonLimberLowrankGG

# The engine delta chi2 of the frozen fiducial (CAMB mead2020,
# AccuracyBoost 1.05 and k_per_logint 10), measured at OMP 4 with rank 5
# and the path's l cap of 150.
DCHI2_MEASURED = 1.04455993e-04

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the class; assigning its return value to the usual module-level name
# is what makes pytest collect it here, under the original test class names.
# example4 overrides the factory's default example2, which in this
# project is the CL+3x2pt combination: the engine flag changes only
# galaxy clustering, so the cluster-free galaxy 3x2pt is the vector
# the comparison belongs to.
TestNonLimberLowrankGG = u.lowrank_gg_suite(
    u,
    name="TestNonLimberLowrankGG",
    measured=DCHI2_MEASURED,
    example="example4",
)


# Unit test: the non-Limber early-exit tolerance, the FKEM hand-off
# and the noise of the low-rank (SVD) engine.
#
# The non-Limber real-space C_l switch a lens bin (gg) or a lens-source
# pair (gs) to Limber once they agree with Limber within a tolerance; the
# switch multipole moves with the parameters and puts steps into
# finite-difference derivatives. init_nonlimber_tolerance sets the
# tolerances (likelihood keys nonlimber_tolerance_gg = 0.002 and
# nonlimber_tolerance_gs = 0.01 by default; 0 = no early exit). The
# shared factory (cosmolike_core/shared_test_units/suites.py,
# nonlimber_tolerance_suite) documents the checks. On example4:
#
#     This project's 3x2pt data vector is in real space: w(theta)
#     (and gamma_t where adopt_limber_gs = 0) runs the non-Limber
#     path with the early exit, so tests 3 and 4 measure what the
#     tolerance does here.
#
# The stencil noise is the whitened fourth difference of five evaluations
# (cosmolike_notebook_utils.fisher.get_stencil_noise, step h = 0.025) of
# the w0, wa and DES_B1_5 columns.
#
# Measured on the frozen snapshot (OMP 4), then bounded:
#   - test 3: delta^T C^-1 delta = 1.3939e-4 (w(theta) only); bound 5e-4;
#   - test 4: sigma (w0, wa, bias) = 2.967e-3, 9.428e-4, 9.871e-13 at
#     default tolerances and 9.548e-4, 1.791e-4, 9.870e-13 at 0;
#     tolerance-0 bound 2e-3;
#   - test 5: FKEM caps 150/200 give w0 9.548e-4/9.558e-4 and
#     wa 1.791e-4/1.797e-4; margin 0.1;
#   - test 6: SVD/FKEM w0 ratio at most 1.0088 across caps 150/200;
#     margin 1.4.
# The cluster rows of the cluster examples (w_cc, w_cg) follow the gg
# tolerance in the core. This suite runs example4, the optical
# 3x2pt configuration, so it does not measure the cluster rows.
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/des_cluster/tests/data_vector/test_nonlimber.py::TestNonLimberTolerance -s

# The bounds below come from this project's measurement (the values
# are in the comment block above).
TestNonLimberTolerance = u.nonlimber_tolerance_suite(
    u,
    name="TestNonLimberTolerance",
    example="example4",
    bias_parameter="DES_B1_5",
    expected_defaults=(0.002, 0.01),
    change_bound=0.0005,
    noise_bound=0.002,
    handoff_margin=0.1,
    svd_rule='not_larger',
    svd_margin=1.4,
    shear_checks=True,
)


# __name__ is "__main__" only when this file runs directly as a
# script; pytest imports the module instead, so this block stays
# idle under pytest
if "__main__" == __name__:
    unittest.main(verbosity=2)
