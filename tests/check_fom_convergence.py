"""Screen CAMB Fisher FoM sensitivity at one fixed stencil spacing.

The figure of merit (FoM) measures how tightly a Fisher forecast
constrains the dark-energy pair (w0, wa) after every nuisance parameter
is marginalized: FoM = 1/sqrt(det C_w0wa), where C is the forecast
parameter covariance, the inverse of the Fisher matrix. Numerical noise
in a data-vector derivative can look like extra information and raise
the FoM, so the forecast must not depend on the accuracy settings.

The command builds one full Fisher matrix at the example's ordinary
accuracy. At three higher accuracy settings it recomputes only the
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

Without --ladder the settings are Default, Higher, Highest and
Highest+1, and the check compares Highest with Highest+1. --ladder
joint (cosmic shear) or radial_then_joint (probes with galaxy
clustering) runs a joint accuracy ladder instead (LADDERS below).
Every run reports three FoM targets from the same Fisher matrix: (w0,
wa); (10^9 A_s, Omega_m) with w0 and wa marginalized; and (10^9 A_s,
Omega_m) with w0 = -1 and wa = 0 fixed, which needs a fiducial at
w0 = -1, wa = 0. The run passes only when every target passes.
"""

from compare_emulator_camb import main

# Joint accuracy ladders for --ladder, based on those of DES Y6
# (projects/des_y6/tests/check_fom_convergence.py). Each rung is a pair
# of control dictionaries, CosmoLike then CAMB, applied to the ordinary
# settings of the YAML; the last two rungs decide the pass. "joint"
# raises every control together (cosmic shear); "radial_then_joint"
# first raises only the non-Limber radial grid (rungs 1-2), then climbs
# "joint" (rungs 3-5), for probes with galaxy clustering.
JOINT_LADDER = [
    (
        {
            "accuracyboost": 2.0,
            "integration_accuracy": 1,
            "nonlimber_accuracyboost": 16,
        },
        {"AccuracyBoost": 2.0, "k_per_logint": 50},
    ),
    (
        {
            "accuracyboost": 3.0,
            "integration_accuracy": 2,
            "nonlimber_accuracyboost": 32,
        },
        {"AccuracyBoost": 3.0, "k_per_logint": 75},
    ),
    (
        {
            "accuracyboost": 4.0,
            "integration_accuracy": 3,
            "nonlimber_accuracyboost": 64,
        },
        {"AccuracyBoost": 4.0, "k_per_logint": 100},
    ),
]
# The saved 4x2pt+N Fisher reference uses JOINT_LADDER. The live 6x2pt+N
# MCMC setting needs global integration level 2 on its focused bank, so
# its FoM ladder must never lower that control at a higher rung.
CLUSTER_JOINT_LADDER = [
    ({**native, "integration_accuracy": max(2, native["integration_accuracy"])}, camb)
    for native, camb in JOINT_LADDER
]
LADDERS = {
    "joint": JOINT_LADDER,
    "radial_then_joint": [
        ({"nonlimber_accuracyboost": 16}, {}),
        ({"nonlimber_accuracyboost": 32}, {}),
    ] + CLUSTER_JOINT_LADDER,
}


if "__main__" == __name__:
    main(fisher=True, ladders=LADDERS)
