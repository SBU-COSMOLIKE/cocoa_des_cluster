"""Load the compiled library before pytest collects the data-vector checks.

pytest imports a file named conftest.py before it collects the tests of
its folder, and calls its pytest_configure function once at start-up.
This one fixes the thread counts while the compiled interface loads,
because some libraries read them only at that moment.
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cocoa_test_utils as u


def pytest_configure():
    """Limit BLAS to one thread and set the native OpenMP team of the tests.

    The OpenMP build of OpenBLAS caps its thread teams at the limit in
    force when it first loads, so the interface is imported with
    OPENBLAS_NUM_THREADS (and its MKL and Accelerate equivalents) at 1.
    CosmoLike's own loops then get REQUIRED_OMP_THREADS = 4 OpenMP threads
    (shared_test_units/), the count the race checks need.

    Arguments:
      none (pytest calls this hook without arguments).

    Returns:
      None. allow_missing=True returns without loading anything when the
      compiled interface is absent, so the tests that need it report
      their own import error.
    """
    u._cct_freeze.configure_nmodels_threads(u=u, allow_missing=True)
