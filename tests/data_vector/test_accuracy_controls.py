"""Check supported accuracy controls without running a cosmological model.

integration_accuracy is the global integration level of CosmoLike: a
higher level selects more integration nodes (the points where an
integrand is evaluated) in the fixed-order quadratures. The value is
signed. Every quadrature reads its magnitude, and the likelihood passes
-1 on its data-vector emulator path (use_emulator: 1). The shared core
accepts levels in [-126, 126]: at 126 the galaxy cross-bin rule reaches
its largest table of 8192 nodes, so a larger level would add nothing.

The checks read numbers and start short subprocesses only; no Cobaya
model is built and no CAMB call is made.
"""
from pathlib import Path
import os
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cocoa_test_utils as settings


def test_high_accuracy_uses_supported_ladder():
    """Check that the level of the high-accuracy checks is accepted.

    HIGH_ACCURACY_LIKELIHOOD (cocoa_test_utils.py) sets the level of the
    accuracy checks in test_accuracy.py. A value outside [0, 126] would
    stop the native initializer, so those checks would fail for a
    settings error rather than measure the numerical error.
    """
    assert 0 <= settings.HIGH_ACCURACY_LIKELIHOOD["integration_accuracy"] <= 126


def test_native_accuracy_guard():
    """Run the native initializer at valid and invalid levels.

    Each level runs in a fresh Python process, because the native code
    stops the whole process (exit(1)) on an invalid level. The levels
    -1, 10 and 62 must return exit status 0; -127 and 127, just outside
    the range, must fail with the error text of init_accuracy_boost.
    A failure on a valid level prints the child's output; a failure on
    an invalid level means the range check in generic_interface.cpp
    of cosmolike_core changed or was removed.
    """
    project = Path(__file__).resolve().parents[2]
    # one thread everywhere: the child only checks an argument, and the
    # copy of os.environ keeps the activated Cocoa paths
    environment = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
    )
    for level in (
        -1,
        10,
        62,
        -127,
        127,
    ):
        command = (
            "import sys; sys.path.insert(0, " + repr(str(project / "interface")) + "); "
            "import cosmolike_des_cluster_interface as ci; "
            "ci.initial_setup(); "
            "ci.init_accuracy_boost(accuracy_boost=1., integration_accuracy="
            + str(level) + ")"
        )
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                command,
            ],
            env=environment,
            capture_output=True,
            text=True,
        )
        if abs(level) <= 126:
            assert result.returncode == 0, result.stdout + result.stderr
        else:
            assert result.returncode != 0
            assert "must be in [-126, 126]" in result.stdout + result.stderr
