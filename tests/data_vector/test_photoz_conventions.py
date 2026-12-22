"""Unit test: the runtime n(z) photo-z conventions.

The likelihood reads each tomographic redshift distribution n(z) from
a table file (a z column, then one column per bin) and turns it into
the smooth function the Limber integrals evaluate. Two likelihood yaml
keys, read at run time, control that step; both default to 0, the
value the likelihood yamls of this project declare and the default of
cosmolike itself (structs.c):

  photoz_interpolation_type - the stage-1 interpolant of the two-stage
      n(z) scheme of cosmolike's redshift_spline.c. Stage 1 runs when
      the table is (re)built: a GSL interpolant through the nodes of
      the file, resampled on a fine uniform grid; stage 2, the hot
      path, evaluates cubic pieces on that grid. 0 = cubic spline (the
      default), 1 = linear, 2+ = Steffen monotone (no overshoot:
      between two non-negative nodes the stage-1 interpolant cannot
      dip below zero, which a cubic spline can do next to a sharp
      feature in the table).
  photoz_zmid_convention - how the z column of the n(z) file is read:
      0 = Z_LOW (the default; the column holds left bin edges, so the
      tabulated value belongs at the cell center z + dz/2), 1 = Z_MID
      (the column holds the sample points themselves). The two
      readings differ by a rigid dz/2 shift of every distribution. The
      source n(z) file of this data set has dz = 0.01, a shift of
      0.005 in redshift; with the same n(z) file, covariance and mask,
      the des_y3 project records delta chi2 = 0.30 between the two
      readings (its tests/data_vector/README.md).

Every likelihood of this project reads the two keys, the cluster
combinations included (their lens and source n(z) files hold Z_LOW
columns; the cluster selection table des_y6_cluster.nz has its own
reader, which the keys do not touch), and no other test of this
project moves them.

Terms used below: frozen means stored once under tests/frozen/ and
never edited by hand (the complete configuration with its evaluation
point, the fiducial point, the tests' own copy of the data files, and
the reference chi2 values), with every file pinned by its SHA-256 hash
(a fingerprint that changes when any byte changes) in
tests/manifest_sha256.json. The data vector is the list of every
measured value the likelihood compares with its model, and the
scale-cut mask marks the entries the chi2 uses; the other entries are
masked.

This test evaluates the frozen cosmic-shear fiducial (example3) under
five settings IN ONE PROCESS: the default, each alternative, and the
default again. Cosmic shear reads only the source n(z), so the test
probes that table. For each alternative it measures

    delta chi2 = delta^T C^-1 delta,
    delta = dv(alternative) - dv(default),

with dv the 900-entry model data vector the likelihood prints (zero at
the masked entries) and C^-1 the masked inverse covariance from the
compiled interface: the chi2 the alternative would score against a
data set whose data vector is the default prediction. delta is the
difference of two model vectors, so the number does not depend on the
data vector the likelihood reads.

Running everything in one process is the point, not a convenience:
cosmolike keeps the n(z) tables, and the tables built from them, in C
static memory, which survives from one model to the next, so each
model must rebuild them with its own setting. A dead flag (a key that
never reaches the C code) or an out-of-date table makes delta exactly zero,
which the floors DCHI2_FLOORS catch, and the final return to the
default must reproduce the first vector (the round-trip assertion),
which a table left in the state of an alternative fails. The vectors
are compared as the likelihood prints them (print_datavector, 9
significant digits), so the round trip is exact to that precision.

That one process is a python process of the test's own
(cocoa_test_utils.own_process): under pytest the collecting process
also holds the cluster models of test_cache_consistency.py (the
sector ladder, which builds its 2812-entry models in pytest's own
process), and cosmolike aborts a process that initializes two data
sets of different dimensions (here 2812 and 900 entries). In the
pytest process the decorated test method runs this file again
with the same python executable,

    python <this file> TestPhotozConventions.test_photoz_conventions

with COCOA_TESTS_OWN_PROCESS=1 and OMP_NUM_THREADS=4 in the child's
environment, and passes when the child exits with code 0; in the
child the method body runs.

To run (from the Cocoa/ folder, cocoa environment active,
start_cocoa.sh sourced):

    python -m pytest ./projects/des_cluster/tests/data_vector/test_photoz_conventions.py
"""

import os
import sys
import unittest

os.environ["OMP_NUM_THREADS"] = os.environ.get("COCOA_TEST_OMP_THREADS", "4")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cocoa_test_utils as u

# This cosmic-shear sweep runs in its own process because other cluster
# tests load data sets with a different native vector length.
TestPhotozConventions = u.photoz_conventions_suite(
    u,
    name="TestPhotozConventions",
    example="example3",
    zmid_floor=1.0e-2,
    own_process_file=__file__,
    write_record=False,
)

if __name__ == "__main__":
    unittest.main(verbosity=2)
