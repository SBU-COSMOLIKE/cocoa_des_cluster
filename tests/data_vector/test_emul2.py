"""E5: hybrid matter-emulator prediction accuracy on the 4×2pt+N benchmark.

The hybrid (EMUL2) examples replace CAMB with trained neural-network
emulators for distances and matter power spectra, while CosmoLike still
computes the data vector. E5 measures the price of that replacement.
At 50 fixed broad points and 25 fixed focused points of the CPL
dark-energy benchmark (tests/fisher_reference/w0wa/prior_50.txt and
focused_25.txt) it computes the data vector with the emulators and with
CAMB at the same cosmology and nuisance values, and scores the
difference with the benchmark mask and covariance:
E = (d_emul - d_CAMB)^T C^-1 (d_emul - d_CAMB). CAMB is the reference,
so E is zero for a perfect emulator; 0.2 is the usual accuracy target.

The comparison runs compare_emulator_camb.py in a separate process, so
the compiled likelihood state of the pytest process never meets it.
With --advisory, large values of E are reported, not failed. The test
fails only when the calculation is incomplete: a point table with the
wrong number of rows, missing CAMB predictions, or no valid emulator
vector. It is skipped when the emulator code or networks are not
installed. The saved Fisher contours of tests/fisher_reference/w0wa are
drawn on the plot and do not affect the verdict.

To run (from the Cocoa/ folder, Cocoa activated):

    python -m pytest ./projects/des_cluster/tests/data_vector/test_emul2.py -k e5
"""

import os
import sys
import unittest

# OpenMP reads the thread count when a native library loads; setdefault
# keeps a value the user exported, else COCOA_TEST_OMP_THREADS or 4. The
# child process inherits it.
os.environ.setdefault("OMP_NUM_THREADS", os.environ.get("COCOA_TEST_OMP_THREADS", "4"))

class TestHybridEmulator(unittest.TestCase):
    """E5: current hybrid matter emulator, with an optional saved Fisher overlay.

    This uses the saved benchmark point tables, not the frozen/ snapshot
    of the regression tests. It runs when the candidate code and networks
    are installed. Large errors and individual nonfinite candidate
    predictions are advisory. Missing CAMB predictions or a comparison
    with no valid vectors fail the test. Saved Fisher contours do not
    affect the numerical verdict.
    """

    def test_e5_hybrid_emulator_accuracy(self):
        """Compare the fixed broad and focused emulator accuracy points.

        EMULATOR_CODE_DIR and EMULATOR_DATA_DIR may point at candidate
        checkouts of the emulator code and of the trained networks; the
        defaults are the installed ones under external_modules/.
        """
        from datetime import datetime, timezone
        from pathlib import Path
        import subprocess

        project = Path(__file__).resolve().parents[2]
        root = project.parents[1]
        code = Path(
            os.environ.get(
                "EMULATOR_CODE_DIR",
                root / "external_modules/code/emulators/emultrf",
            ),
        )
        data = Path(
            os.environ.get(
                "EMULATOR_DATA_DIR",
                root / "external_modules/data/emultrf",
            ),
        )
        # The CLI uses the installed linear network and the selected hybrid
        # nonlinear network. Missing installations are a skip, while an
        # installed but broken numerical pipeline is a failed test.
        linear = root / "external_modules/data/emultrf/emulmps/npce_emul"
        nonlinear = data / "emulmps/w0wa_mead2020"
        required = [
            code / "emulmps/emulmps.py",
            code / "emulmps/emulmps_emul/emulmps_w0wa.py",
            linear / "emulator_npce.keras",
            linear / "metadata.joblib",
            nonlinear / "emulator_mead2020.keras",
            nonlinear / "metadata.joblib",
        ]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            self.skipTest(
                "Hybrid emulator inputs are not installed: " + ", ".join(
                    missing,
                ),
            )

        # Each invocation gets its own output folder, named by the UTC
        # time and the process id, so a run never overwrites the results
        # of an earlier run, including failed draws and their inputs.
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output = project / "chains/hybrid_emulator_tests" / (stamp + "_" + str(
            os.getpid(),
        ))
        # one BLAS thread in the child: OpenMP alone sets the parallelism
        environment = os.environ.copy()
        environment["OPENBLAS_NUM_THREADS"] = "1"
        environment["MKL_NUM_THREADS"] = "1"
        environment["VECLIB_MAXIMUM_THREADS"] = "1"
        print(
            "E5 hybrid emulator vector accuracy:",
            output,
            flush=True,
        )
        frozen = project / "tests/fisher_reference/w0wa"
        prior = frozen / "prior_50.txt"
        focused = frozen / "focused_25.txt"
        # The summary counts the points below each threshold out of 50 and
        # 25. A table with a missing row would change those denominators
        # silently, so the row counts are checked first. Rows that are
        # blank or start with # (the column header) are not points.
        for path, count in ((prior, 50), (focused, 25)):
            rows = [
                s
                for s in path.read_text().splitlines()
                if s.strip() and not s.startswith("#")
            ]
            self.assertEqual(
                len(rows),
                count,
                str(path),
            )
        # check=False: a nonzero exit status is returned, not raised, so
        # the assertion below can name the output folder to inspect
        result = subprocess.run(
            [
                sys.executable,
                str(project / "tests/compare_emulator_camb.py"),
                "--points",
                str(prior),
                "--local-points",
                str(focused),
                "--advisory",
                "--output",
                str(output),
            ],
            cwd=root,
            env=environment,
            check=False,
        )
        self.assertEqual(
            result.returncode,
            0,
            "Emulator vector comparison failed; inspect " + str(output),
        )


if "__main__" == __name__:
    unittest.main(verbosity=2)
