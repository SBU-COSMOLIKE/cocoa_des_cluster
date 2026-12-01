"""Screen CAMB Fisher FoM sensitivity at one fixed stencil spacing.

The figure of merit (FoM) measures how tightly a Fisher forecast
constrains the dark-energy pair (w0, wa) after every nuisance parameter
is marginalized: FoM = 1/sqrt(det C_w0wa), where C is the forecast
parameter covariance, the inverse of the Fisher matrix. Numerical noise
in a data-vector derivative can look like extra information and raise
the FoM, so the forecast must not depend on the accuracy settings.

The command builds one full Fisher matrix at the example's ordinary
accuracy. At two higher accuracy settings it recomputes only the
derivatives expected to contribute most to the numerical noise, and
reports the estimated fractional FoM change between successive
settings. The step is 2.5% of each nonzero fiducial value, shortened
near prior boundaries. The section "FoM convergence" of
tests/data_vector/README.md lists the three settings, the noise model
and the MPI commands.

This file is only the entry point: main(fisher=True) of
compare_emulator_camb.py parses the command line with the Fisher
options and runs the shared Cocoa test. Without --configuration it uses
EXAMPLE_EVALUATE5.yaml (6x2pt + N with w0 and wa sampled).
"""

from compare_emulator_camb import main


if __name__ == "__main__":
    main(fisher=True)
