"""Check the frozen cluster and galaxy likelihood examples.

Each class evaluates one frozen example (tests/frozen/): 4×2pt + N and
6×2pt + N with NLA only (the cluster lensing code carries no TATT), and
cosmic shear, 3×2pt and 2×2pt with NLA and with TATT. It runs two checks
per model:

  - chi2 test: the chi2 at the frozen fiducial must lie within
    CHI2_TOLERANCE (0.2) of the stored reference chi2;
  - race test: the fiducial evaluated fresh and as the 10th of 10
    cosmologies in one process must agree within RACE_TOLERANCE (1e-4).

The 3x2pt class also checks two additional frozen points: the strong TATT
point and the higher-order point (the comment above TestExample4ThreeXTwo).

Why: the chi2 test catches a change of the code or of the inputs that
moves the likelihood; the race test catches state that one evaluation
leaves for the next, such as a cache that is not rebuilt or a race
between OpenMP threads. A failure prints both chi2 values and the
tolerance.

Run from the Cocoa/ folder (start_cocoa.sh sourced):

    python -m pytest ./projects/des_cluster/tests/data_vector/test_examples.py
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

# Unit tests 1-2: the 4x2pt + N likelihood on the frozen test data.
#
# 4x2pt + N is the cluster-plus-galaxy-clustering combination (CL+GC of
# arXiv 2503.13631): cluster number counts N, cluster lensing, cluster
# clustering, the cluster x galaxy cross-correlation, and galaxy
# clustering of the first three MagLim lens bins. Here it is the
# des_cluster.combo_4x2pt_N likelihood, evaluated on the frozen copy of
# example1's configuration.
#
# Terms used below:
#
#   frozen       stored once under tests/frozen/ and never edited by
#                hand: the complete configuration with its evaluation
#                point, the fiducial point of these tests
#                (frozen_config_example1.py, read by cobaya, the sampler
#                framework that loads the likelihoods), the tests' own
#                copy of the data files (data/), and the reference chi2
#                values (reference_chi2.json).
#                tests/manifest_sha256.json holds the SHA-256 hash of
#                each frozen file (a fingerprint that changes when any
#                byte changes); the tests refuse to run on a mismatch.
#   data vector  every measured value the likelihood compares with its
#                model, in one fixed order: here the 2812 entries ss,
#                gs, gg, cg, N, cc, cs of the synthetic DES Y6-like data
#                set. The scale-cut mask named by
#                des_cluster_y6_4x2ptN.dataset keeps entries of the cg,
#                N, cc and cs blocks and of the gg block of lens bins
#                1-3, and none of ss and gs.
#   chi2         (d - m)^T C^-1 (d - m) over the kept entries, with d
#                the data vector, m the model vector and C their
#                covariance.
#   worker       a separate python process the harness starts for one
#                evaluation, waiting for its result: the cosmolike C
#                library keeps the data-vector size in global variables
#                and aborts a process that initializes a second data set
#                of another size, and this suite uses two (2812 and 900
#                entries).
#
# The frozen synthetic data vector was regenerated at the frozen fiducial
# point with the current halo model. Its stored reference chi2 is zero
# for both cluster combinations. A small numerical change at this point
# moves chi2 quadratically. The two
# tests:
#
#   1. chi2 at the frozen fiducial point, within CHI2_TOLERANCE (0.2) of
#      the frozen reference value.
#   2. race check: on one model, the fiducial evaluated fresh and again
#      as the 10th of 10 cosmologies in a row must agree to
#      RACE_TOLERANCE (1e-4). A disagreement means state leaked between
#      evaluations (a table kept from an earlier cosmology) or OpenMP
#      threads raced (two of the CPU threads that share cosmolike's
#      loops wrote the same memory).
#
# Both run the NLA (nonlinear alignment) model of the intrinsic alignment
# of source galaxy shapes, the only one the cluster lensing code carries
# (there are no TATT variants of these tests).
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/des_cluster/tests/data_vector/test_examples.py::TestExample1Combo4x2ptN
#
# The folder path ./projects/des_cluster/tests/data_vector in place of
# the file runs the whole data-vector sector.

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the chi2 + race test class for one frozen example; assigning its
# return value to the usual module-level name is what makes pytest
# collect it here, under the original test class names. The numbers name the
# methods and the printed reports; the label opens every report line, up
# to the IA model: the factory appends ", NLA)" or ", TATT)", which closes
# the parenthesis.
TestExample1Combo4x2ptN = u.example_suite(
    u,
    name="TestExample1Combo4x2ptN",
    example="example1",
    label="des_cluster example1 (4x2pt + N",
    numbers=("1", "2"),
)


# Unit tests 3-4: the 6x2pt + N likelihood on the frozen test data.
#
# 6x2pt + N is the full cluster-plus-3x2pt combination (CL+3x2pt of
# arXiv 2503.13631): the 4x2pt + N blocks of example1 (cluster number
# counts N, cluster lensing, cluster clustering, the cluster x galaxy
# cross-correlation) joined with the galaxy 3x2pt (cosmic shear,
# galaxy-galaxy lensing, and galaxy clustering of all six MagLim lens
# bins). Here it is the des_cluster.combo_6x2pt_N likelihood, evaluated
# on the frozen copy of example2's configuration.
#
# Terms used below:
#
#   frozen       stored once under tests/frozen/ and never edited by
#                hand: the complete configuration with its evaluation
#                point, the fiducial point of these tests
#                (frozen_config_example2.py, read by cobaya, the sampler
#                framework that loads the likelihoods), the tests' own
#                copy of the data files (data/), and the reference chi2
#                values (reference_chi2.json).
#                tests/manifest_sha256.json holds the SHA-256 hash of
#                each frozen file (a fingerprint that changes when any
#                byte changes); the tests refuse to run on a mismatch.
#   data vector  every measured value the likelihood compares with its
#                model, in one fixed order: here the 2812 entries ss,
#                gs, gg, cg, N, cc, cs of the synthetic DES Y6-like data
#                set. The scale-cut mask named by
#                des_cluster_y6_6x2ptN.dataset keeps entries of all
#                seven blocks (gg of all six lens bins).
#   chi2         (d - m)^T C^-1 (d - m) over the kept entries, with d
#                the data vector, m the model vector and C their
#                covariance.
#   worker       a separate python process the harness starts for one
#                evaluation, waiting for its result: the cosmolike C
#                library keeps the data-vector size in global variables
#                and aborts a process that initializes a second data set
#                of another size, and this suite uses two (2812 and 900
#                entries).
#
# The frozen data vector is the synthetic one written by
# scripts/make_synthetic_data.py: the model at the fiducial point of
# Table I of arXiv 2503.13631, which is also the frozen point. The vector
# is not regenerated with every change of the halo model, and the current
# model differs from it by chi2 = 0.1518 at that point, the stored
# reference (the project README, section Cluster options, gives
# |Delta chi2| < 0.152 for both cluster combinations). The chi2 thus sits
# close to its minimum at zero, where a small numerical change of the
# model moves it much less than at a point far from the data. The two
# tests:
#
#   3. chi2 at the frozen fiducial point, within CHI2_TOLERANCE (0.2) of
#      the frozen reference value.
#   4. race check: on one model, the fiducial evaluated fresh and again
#      as the 10th of 10 cosmologies in a row must agree to
#      RACE_TOLERANCE (1e-4). A disagreement means state leaked between
#      evaluations (a table kept from an earlier cosmology) or OpenMP
#      threads raced (two of the CPU threads that share cosmolike's
#      loops wrote the same memory).
#
# Both run the NLA (nonlinear alignment) model of the intrinsic alignment
# of source galaxy shapes, the only one the cluster lensing code carries
# (there are no TATT variants of these tests).
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/des_cluster/tests/data_vector/test_examples.py::TestExample2Combo6x2ptN
#
# The folder path ./projects/des_cluster/tests/data_vector in place of
# the file runs the whole data-vector sector.

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the chi2 + race test class for one frozen example; assigning its
# return value to the usual module-level name is what makes pytest
# collect it here, under the original test class names. The numbers name the
# methods and the printed reports; the label opens every report line, up
# to the IA model: the factory appends ", NLA)" or ", TATT)", which closes
# the parenthesis.
TestExample2Combo6x2ptN = u.example_suite(
    u,
    name="TestExample2Combo6x2ptN",
    example="example2",
    label="des_cluster example2 (6x2pt + N",
    numbers=("3", "4"),
)


# Unit tests 5-8: the cosmic-shear likelihood on the frozen test data.
#
# Cosmic shear is the correlation of galaxy shape distortions produced by
# weak gravitational lensing; here it is the des_cluster.cosmic_shear
# likelihood, one of the galaxy-only likelihoods of this project,
# evaluated on the frozen copy of example3's configuration.
#
# Terms used below:
#
#   frozen       stored once under tests/frozen/ and never edited by
#                hand: the complete configuration with its evaluation
#                point, the fiducial point of these tests
#                (frozen_config_example3.py, read by cobaya, the sampler
#                framework that loads the likelihoods), the tests' own
#                copy of the data files (data/), and the reference chi2
#                values (reference_chi2.json).
#                tests/manifest_sha256.json holds the SHA-256 hash of
#                each frozen file (a fingerprint that changes when any
#                byte changes); the tests refuse to run on a mismatch.
#   data vector  every measured value the likelihood compares with its
#                model, in one fixed order: here the 900 entries ss, gs,
#                gg (xi+ and xi-, gamma_t, w(theta)) of the DES Y3
#                placeholder data set. The cosmic-shear likelihood keeps
#                the ss block (cosmolike zeroes the mask of the two
#                others), and the scale-cut mask 3x2pt_baseline.mask
#                drops the smallest angular bins.
#   chi2         (d - m)^T C^-1 (d - m) over the kept entries, with d
#                the data vector, m the model vector and C their
#                covariance.
#   worker       a separate python process the harness starts for one
#                evaluation, waiting for its result: the cosmolike C
#                library keeps the data-vector size in global variables
#                and aborts a process that initializes a second data set
#                of another size, and this suite uses two (2812 and 900
#                entries).
#
# The shipped data vector of the DES Y3 placeholder is a real
# measurement, and the frozen point is not a fit to it: there the chi2
# sits far from its minimum, where a tiny numerical change of the model
# moves it linearly and reads as a large shift. The tests therefore
# evaluate against model vectors generated when the frozen state was
# created, from the 3x2pt configuration (example4: same cosmology, source
# parameters and numerical settings): the NLA tests against
# synthetic_des_y3.dataset (NLA at the frozen point), the TATT tests
# against tatt_des_y3.dataset (TATT at the TATT point). The stored
# references are zero up to the rounding of those vectors, which keep 9
# significant digits: chi2 = 1.8e-14 for NLA and for TATT. The four
# tests:
#
#   5. chi2 at the frozen fiducial point, within CHI2_TOLERANCE (0.2) of
#      the frozen reference value.
#   6. race check: on one model, the fiducial evaluated fresh and again
#      as the 10th of 10 cosmologies in a row must agree to
#      RACE_TOLERANCE (1e-4). A disagreement means state leaked between
#      evaluations (a table kept from an earlier cosmology) or OpenMP
#      threads raced (two of the CPU threads that share cosmolike's
#      loops wrote the same memory).
#   7. the same comparison as test 5 with the TATT intrinsic-alignment
#      model (IA_model: 1) and DES_A2_1 = 0.05, DES_BTA_1 = 0.05,
#      DES_A2_2 = -1.51541 replacing the NLA point's values.
#   8. the same race check as test 6 with the TATT model.
#
# NLA (nonlinear alignment) makes the intrinsic alignment of source
# galaxy shapes linear in the tidal field (amplitude A1). TATT (tidal
# alignment and tidal torquing) adds the torquing term, quadratic in the
# tidal field (amplitude A2), and the density weighting of the alignment
# term (BTA). The NLA point sets DES_A2_1 = DES_BTA_1 = 0, which switches
# those terms off; the TATT tests write cocoa_test_utils.TATT_POINT over
# the point instead.
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/des_cluster/tests/data_vector/test_examples.py::TestExample3CosmicShear
#
# The folder path ./projects/des_cluster/tests/data_vector in place of
# the file runs the whole data-vector sector.

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the chi2 + race test class for one frozen example; assigning its
# return value to the usual module-level name is what makes pytest
# collect it here, under the original test class names. The numbers name the
# methods and the printed reports; the label opens every report line, up
# to the IA model: the factory appends ", NLA)" or ", TATT)", which closes
# the parenthesis.
TestExample3CosmicShear = u.example_suite(
    u,
    name="TestExample3CosmicShear",
    example="example3",
    label="des_cluster example3 (cosmic shear",
    numbers=("5", "6"),
    tatt_numbers=("7", "8"),
)


# Unit tests 9-12: the 3x2pt likelihood on the frozen test data.
#
# 3x2pt combines three two-point correlations: cosmic shear, galaxy
# clustering, and galaxy-galaxy lensing; here it is the
# des_cluster.combo_3x2pt likelihood, one of the galaxy-only
# likelihoods of this project, evaluated on the frozen copy of
# example4's configuration.
#
# Terms used below:
#
#   frozen       stored once under tests/frozen/ and never edited by
#                hand: the complete configuration with its evaluation
#                point, the fiducial point of these tests
#                (frozen_config_example4.py, read by cobaya, the sampler
#                framework that loads the likelihoods), the tests' own
#                copy of the data files (data/), and the reference chi2
#                values (reference_chi2.json).
#                tests/manifest_sha256.json holds the SHA-256 hash of
#                each frozen file (a fingerprint that changes when any
#                byte changes); the tests refuse to run on a mismatch.
#   data vector  every measured value the likelihood compares with its
#                model, in one fixed order: here the 900 entries ss, gs,
#                gg (xi+ and xi-, gamma_t, w(theta)) of the DES Y3
#                placeholder data set. The 3x2pt likelihood keeps all
#                three blocks, and the scale-cut mask 3x2pt_baseline.mask
#                drops the smallest angular bins.
#   chi2         (d - m)^T C^-1 (d - m) over the kept entries, with d
#                the data vector, m the model vector and C their
#                covariance.
#   worker       a separate python process the harness starts for one
#                evaluation, waiting for its result: the cosmolike C
#                library keeps the data-vector size in global variables
#                and aborts a process that initializes a second data set
#                of another size, and this suite uses two (2812 and 900
#                entries).
#
# The shipped data vector of the DES Y3 placeholder is a real
# measurement, and the frozen point is not a fit to it: there the chi2
# sits far from its minimum, where a tiny numerical change of the model
# moves it linearly and reads as a large shift. The tests therefore
# evaluate against model vectors generated when the frozen state was
# created, from this configuration: the NLA tests against
# synthetic_des_y3.dataset (NLA at the frozen point), the TATT tests
# against tatt_des_y3.dataset (TATT at the TATT point). The stored
# references are zero up to the rounding of those vectors, which keep 9
# significant digits: chi2 = 2.9e-13 for NLA and 2.7e-13 for TATT. The
# four tests:
#
#   9. chi2 at the frozen fiducial point, within CHI2_TOLERANCE (0.2) of
#      the frozen reference value.
#  10. race check: on one model, the fiducial evaluated fresh and again
#      as the 10th of 10 cosmologies in a row must agree to
#      RACE_TOLERANCE (1e-4). A disagreement means state leaked between
#      evaluations (a table kept from an earlier cosmology) or OpenMP
#      threads raced (two of the CPU threads that share cosmolike's
#      loops wrote the same memory).
#  11. the same comparison as test 9 with the TATT intrinsic-alignment
#      model (IA_model: 1) and DES_A2_1 = 0.05, DES_BTA_1 = 0.05,
#      DES_A2_2 = -1.51541 replacing the NLA point's values.
#  12. the same race check as test 10 with the TATT model.
#
# NLA (nonlinear alignment) makes the intrinsic alignment of source
# galaxy shapes linear in the tidal field (amplitude A1). TATT (tidal
# alignment and tidal torquing) adds the torquing term, quadratic in the
# tidal field (amplitude A2), and the density weighting of the alignment
# term (BTA). The NLA point sets DES_A2_1 = DES_BTA_1 = 0, which switches
# those terms off; the TATT tests write cocoa_test_utils.TATT_POINT over
# the point instead.
#
# The class also checks two additional frozen points of example4, each in
# a process of its own (cocoa_test_utils describes both points):
#   - test_strong_tatt_frozen_point: TATT at the strong TATT point, the
#     DES Y6 cosmic-shear MAP point (tests/frozen/strong_tatt_example4.json);
#     the weak TATT_POINT of tests 11-12 checks the tidal second-order
#     terms only weakly;
#   - test_higher_order_frozen_point: NLA with nonzero b2, magnification
#     in the non-Limber galaxy-shear and point masses
#     (tests/frozen/higher_order_example4.json).
# Each passes when two numbers stay below CHI2_TOLERANCE (0.2):
#   - |chi2 - reference|, with the reference_chi2.json entry of the point;
#   - (d - d_ref)^T C^-1 (d - d_ref), with d the full predicted data
#     vector, d_ref its saved copy (frozen/data/<point>.modelvector) and
#     C^-1 the masked inverse covariance.
# The data sets were not generated at these points, so their chi2 is far
# from zero and responds linearly to small changes. The vector distance
# measures the change of the prediction itself: it is zero when the code
# and inputs reproduce the saved vector.
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/des_cluster/tests/data_vector/test_examples.py::TestExample4ThreeXTwo
#
# The folder path ./projects/des_cluster/tests/data_vector in place of
# the file runs the whole data-vector sector.

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the chi2 + race test class for one frozen example; assigning its
# return value to the usual module-level name is what makes pytest
# collect it here, under the original test class names. The numbers name the
# methods and the printed reports; the label opens every report line, up
# to the IA model: the factory appends ", NLA)" or ", TATT)", which closes
# the parenthesis.
TestExample4ThreeXTwo = u.example_suite(
    u,
    name="TestExample4ThreeXTwo",
    example="example4",
    label="des_cluster example4 (3x2pt",
    numbers=("9", "x10"),
    tatt_numbers=("x11", "x12"),
)


# Unit tests 13-16: the 2x2pt likelihood on the frozen test data.
#
# 2x2pt combines two of example4's three two-point correlations: galaxy
# clustering and galaxy-galaxy lensing (cosmic shear is dropped). The
# frozen configuration is example4's with the likelihood renamed to
# des_cluster.combo_2x2pt: same options, same data files, same
# evaluation point; only the probe selection inside cosmolike changes.
# The four tests mirror tests 9-12.
#
# Terms used below:
#
#   frozen       stored once under tests/frozen/ and never edited by
#                hand: the complete configuration with its evaluation
#                point, the fiducial point of these tests
#                (frozen_config_example4_2x2pt.py, read by cobaya, the
#                sampler framework that loads the likelihoods), the
#                tests' own copy of the data files (data/), and the
#                reference chi2 values (reference_chi2.json).
#                tests/manifest_sha256.json holds the SHA-256 hash of
#                each frozen file (a fingerprint that changes when any
#                byte changes); the tests refuse to run on a mismatch.
#   data vector  every measured value the likelihood compares with its
#                model, in one fixed order: here the 900 entries ss, gs,
#                gg (xi+ and xi-, gamma_t, w(theta)) of the DES Y3
#                placeholder data set. The 2x2pt likelihood keeps the gs
#                and gg blocks (cosmolike zeroes the mask of the ss
#                block), and the scale-cut mask 3x2pt_baseline.mask
#                drops the smallest angular bins.
#   chi2         (d - m)^T C^-1 (d - m) over the kept entries, with d
#                the data vector, m the model vector and C their
#                covariance.
#   worker       a separate python process the harness starts for one
#                evaluation, waiting for its result: the cosmolike C
#                library keeps the data-vector size in global variables
#                and aborts a process that initializes a second data set
#                of another size, and this suite uses two (2812 and 900
#                entries).
#
# The shipped data vector of the DES Y3 placeholder is a real
# measurement, and the frozen point is not a fit to it: there the chi2
# sits far from its minimum, where a tiny numerical change of the model
# moves it linearly and reads as a large shift. The tests therefore
# evaluate against model vectors generated when the frozen state was
# created, from the 3x2pt configuration (example4, which this one
# copies): the NLA tests against synthetic_des_y3.dataset (NLA at the
# frozen point), the TATT tests against tatt_des_y3.dataset (TATT at the
# TATT point). The stored references are zero up to the rounding of
# those vectors, which keep 9 significant digits: chi2 = 2.7e-13 for NLA
# and 2.5e-13 for TATT. The four tests:
#
#  13. chi2 at the frozen fiducial point, within CHI2_TOLERANCE (0.2) of
#      the frozen reference value.
#  14. race check: on one model, the fiducial evaluated fresh and again
#      as the 10th of 10 cosmologies in a row must agree to
#      RACE_TOLERANCE (1e-4). A disagreement means state leaked between
#      evaluations (a table kept from an earlier cosmology) or OpenMP
#      threads raced (two of the CPU threads that share cosmolike's
#      loops wrote the same memory).
#  15. the same comparison as test 13 with the TATT intrinsic-alignment
#      model (IA_model: 1) and DES_A2_1 = 0.05, DES_BTA_1 = 0.05,
#      DES_A2_2 = -1.51541 replacing the NLA point's values.
#  16. the same race check as test 14 with the TATT model.
#
# NLA (nonlinear alignment) makes the intrinsic alignment of source
# galaxy shapes linear in the tidal field (amplitude A1). TATT (tidal
# alignment and tidal torquing) adds the torquing term, quadratic in the
# tidal field (amplitude A2), and the density weighting of the alignment
# term (BTA). The NLA point sets DES_A2_1 = DES_BTA_1 = 0, which switches
# those terms off; the TATT tests write cocoa_test_utils.TATT_POINT over
# the point instead.
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/des_cluster/tests/data_vector/test_examples.py::TestExample4TwoXTwo
#
# The folder path ./projects/des_cluster/tests/data_vector in place of
# the file runs the whole data-vector sector.

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the chi2 + race test class for one frozen example; assigning its
# return value to the usual module-level name is what makes pytest
# collect it here, under the original test class names. The numbers name the
# methods and the printed reports; the label opens every report line, up
# to the IA model: the factory appends ", NLA)" or ", TATT)", which closes
# the parenthesis.
TestExample4TwoXTwo = u.example_suite(
    u,
    name="TestExample4TwoXTwo",
    example="example4_2x2pt",
    label="des_cluster example4 (2x2pt",
    numbers=("x13", "x14"),
    tatt_numbers=("x15", "x16"),
)


if "__main__" == __name__:
    unittest.main(verbosity=2)
