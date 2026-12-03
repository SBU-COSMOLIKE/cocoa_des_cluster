"""Nautilus nested sampling of the hybrid 6x2pt + N w0wa example of des_cluster.

The hybrid example EXAMPLE_EMUL2_EVALUATE5.yaml runs the likelihood
des_cluster.combo_6x2pt_N with use_emulator: 2: trained neural-network
emulators replace the Boltzmann code (CAMB) for the background expansion
and the matter power spectra, while CosmoLike still computes the survey
projections. The likelihood data are synthetic. Case 5 is case 2 with
w0wa dark energy: w and w0pwa = w0 + wa are sampled.

This file is a thin launcher: it makes the shared CosmoLike core folder
importable and calls cocoa_hybrid_sampling.run with mode "nautilus" and
example number 5, so the run reads EXAMPLE_EMUL2_EVALUATE5.yaml. That run
runs nested sampling with the Nautilus package: a set of live points
shrinks from the prior toward high likelihood, which estimates the
Bayesian evidence and gives weighted posterior samples. The docstring of
cocoa_hybrid_sampling.py (printed by --help) lists every option.

Run from the cocoa/Cocoa folder after `source start_cocoa.sh`:

    python ./projects/des_cluster/mcmc/EXAMPLE_EMUL2_NAUTILUS5.py --check
    mpirun -n 2 --bind-to none python \
        ./projects/des_cluster/mcmc/EXAMPLE_EMUL2_NAUTILUS5.py \
        --nlive 1000 --neff 15000 \
        --outroot hybrid_nautilus5

--nlive is the number of live points and --neff the target number of
effective posterior samples; the values shown are the driver defaults.
--check evaluates the fiducial point of the YAML, prints the sampled-
parameter order and the scores, and stops. The emulators assume a neutrino
mass of 0.06 eV while the synthetic data were made with CAMB at 0.077 eV,
so the chi2 of the data at the fiducial point is not zero. The second
command starts one process per MPI rank (each builds its own Cobaya model)
and writes chains/hybrid_nautilus5.json and the Nautilus chain files in
the project folder.
"""

from pathlib import Path
import sys

# project = the des_cluster folder: resolve() makes the path of this file
# absolute, and parents[1] climbs two folders (parents[0] is mcmc/,
# parents[1] is des_cluster/). core = Cocoa/external_modules/code/
# cosmolike_core, which holds cocoa_hybrid_sampling.py; putting it
# first on the import path (sys.path) lets the import below find it.
project = Path(__file__).resolve().parents[1]
core = project.parents[1]/"external_modules/code/cosmolike_core"
sys.path.insert(0, str(core))

from cocoa_hybrid_sampling import run


# Python sets __name__ to "__main__" only in the file named on the command
# line (each MPI rank runs it that way), so importing this file starts
# no run.
if "__main__" == __name__:
    run(mode="nautilus", project=project, example=5)
