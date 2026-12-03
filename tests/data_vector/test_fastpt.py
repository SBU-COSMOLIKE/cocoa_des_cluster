"""Compare the C and Python perturbation calculations in the optical TATT models.

TATT (tidal alignment and tidal torquing) is an intrinsic-alignment
model with second-order tidal terms. Its perturbation-theory tables come
either from CFASTPT, the C implementation inside CosmoLike (IA_code 0),
or from the Python FAST-PT package (IA_code 1). The two must give the
same data vector.

Tests 17-19 use the frozen cosmic-shear, 3×2pt and 2×2pt configurations
of the DES Y3 placeholder data set, with their masks and covariance; the
cluster likelihoods use NLA and do not enter. The cosmology stays at
the frozen fiducial while the shared sweep moves the TATT parameters
over 30 points (shared_test_units.fastpt_comparison_points). At each point
the CFASTPT vector is the reference, so its own Delta chi^2 is zero.
The test reports Delta chi^2 = delta^T C^-1 delta of the Python vector
on the default grids (FASTPT_LOW_SETTINGS) and on doubled grids
(FASTPT_HIGH_SETTINGS), and fails when the largest default value
reaches FASTPT_COMPARISON_TOLERANCE = 0.2, the numerical-accuracy
target of the likelihoods. The doubled grids are advisory: they show
whether a difference comes from the Python grid resolution.
Clustering carries no intrinsic alignment, so the 2×2pt sweep scores
the TATT tables through galaxy-galaxy lensing alone. A failure points
first at a change of the FAST-PT settings or of the CFASTPT tables in
pt_cfastpt.c.

To run (from the Cocoa/ folder, Cocoa activated, Python FAST-PT
installed):

    python -m pytest -s ./projects/des_cluster/tests/data_vector/test_fastpt.py
"""

import os
from pathlib import Path
import sys

# OpenMP reads the thread count when the native library loads, so the
# count is set before the import below: COCOA_TEST_OMP_THREADS when the
# user exported it, else the 4 threads of the other checks.
os.environ["OMP_NUM_THREADS"] = os.environ.get("COCOA_TEST_OMP_THREADS", "4")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cocoa_test_utils as u


# fastpt_sweep_suite (shared_test_units/suites.py) builds a unittest class
# with one method per row: (method name, printed test number, key of
# u.EXAMPLES, opening of the report label). pytest collects the class
# through this module-level name.
TestCfastptVsFastptSweep = u.fastpt_sweep_suite(
    u,
    name="TestCfastptVsFastptSweep",
    cases=(
        (
            "test_x17_cfastpt_vs_fastpt_shear",
            17,
            "example3",
            "Cosmic shear (DES Y3",
        ),
        (
            "test_x18_cfastpt_vs_fastpt_3x2pt",
            18,
            "example4",
            "3×2pt (DES Y3",
        ),
        (
            "test_x19_cfastpt_vs_fastpt_2x2pt",
            19,
            "example4_2x2pt",
            "2×2pt (DES Y3",
        ),
    ),
)
