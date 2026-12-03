"""Measure the error from using total-matter power for the cold field.

The halo statistics of the cluster likelihood (mass function, halo bias)
use the linear power of the cold field, cold dark matter plus baryons
(P_cb, CAMB's delta_nonu). Massive neutrinos do not cluster below their
free-streaming scale, so P_cb differs from the total-matter power P_mm.
This script measures, with CAMB in every run, how much the data vector
moves when the cold spectrum is replaced by an approximation:

  exact    = CAMB's own P_cb, the reference (run this mode first);
  total    = P_mm in place of P_cb;
  rescaled = P_mm/(1 - f_nu)^2, the small-scale limit, with
             f_nu = Omega_nu/Omega_m the neutrino fraction;
  eh       = P_mm times the Eisenstein-Hu cold/total power ratio
             (eh_cold_power_ratio below).

Use the same --output folder for every mode. Each command starts a fresh
Cobaya and native state, so no cached table survives from another mode.
Only the cold spectrum changes; background, neutrino density, total
power, nuisance parameters and covariance stay fixed. The points are the
fiducial of the configuration and the same point at Omega_m = 0.25 and
0.40, with mnu fixed at 0.06 eV. For every mode except exact the script
writes the distance
E = (d_mode - d_exact)^T C^-1 (d_mode - d_exact) of each point, the
covariance-weighted size of the change. It is not a difference between
two fits to the observed data.
"""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["COBAYA_NOMPI"] = "1"
project = Path(__file__).resolve().parents[1]
root = project.parents[1]
sys.path.insert(0, str(root / "cobaya"))
sys.path.insert(0, str(root / "external_modules/code/cosmolike_core"))
sys.path.insert(0, str(project / "interface"))

import numpy as np
from cobaya.model import get_model
from cobaya.yaml import yaml_load_file, yaml_dump
import cosmolike_des_cluster_interface as ci

def eh_cold_power_ratio(
    k,  # wavenumbers in physical 1/Mpc (no h), 1D array
    z,  # redshifts, 1D array
    omega_m,  # Omega_m, total matter density today
    h,  # H0/100
    fraction,  # neutrino fraction of the total matter density
    species,  # number of massive neutrino species
    temperature=2.7255,  # CMB temperature in K
):
    """Return (T_cb/T_cbnu)^2 from Eisenstein and Hu's mixed-DM fit.

    T_cb and T_cbnu are the transfer functions of the cold field (cold
    dark matter plus baryons) and of all matter including neutrinos, in
    the same massive-neutrino cosmology. The authors' power.c factors
    each transfer function into tf_master * growth_field / growth_k0, so
    tf_master and growth_k0 cancel in the ratio, and so does the common
    factor growth_k0**(1-p_cb). Only the two scale-dependent growth
    factors remain: neutrinos stop growing below their free-streaming
    scale, and the cold field grows with the reduced exponent p_cb.

    Source: https://background.uchicago.edu/~whu/transfer/power.c
    (TFmdm_set_cosm and TFmdm_onek_mpc) and the paper astro-ph/9710252,
    its growth-suppression fit of the cold and cold-plus-neutrino
    fields. The CMB temperature comes from CAMB instead of the 2.728 K
    fixed in power.c. The growth expression assumes flat LCDM; it is not
    a w0-wa prescription.

    Arguments:
      k           = wavenumbers in physical 1/Mpc (no h), 1D array.
      z           = redshifts, 1D array.
      omega_m     = Omega_m, total matter density today.
      h           = H0/100.
      fraction    = f_nu = Omega_nu/Omega_m; 0 returns ones.
      species     = number of massive neutrino species.
      temperature = CMB temperature in K.

    Returns:
      array (len(z), len(k)) of the power ratio P_cb/P_mm.
    """
    if fraction == 0:
        return np.ones((len(z), len(k)))
    # theta = T_CMB/2.7 K; equality = 1 + z_eq, the redshift of
    # matter-radiation equality
    theta = temperature / 2.7
    equality = 25000 * omega_m * h**2 / theta**4
    denominator = omega_m * (1 + z)**3 + (1 - omega_m)
    matter_z = omega_m * (1 + z)**3 / denominator
    lambda_z = (1 - omega_m) / denominator
    # growth = the linear growth factor D_1(z), normalized to
    # (1 + z_eq)/(1 + z) during matter domination
    growth = equality / (1 + z) * 2.5 * matter_z / (
        matter_z**(4 / 7) - lambda_z
        + (1 + matter_z / 2) * (1 + lambda_z / 70)
    )
    # exponent = p_cb, the growth exponent of the cold field; q = the
    # wavenumber in units of the equality scale; free_streaming = y_fs,
    # which grows as q^2 and passes 1 near the neutrino free-streaming
    # scale, where the growth of the two fields separates
    exponent = (5 - np.sqrt(1 + 24 * (1 - fraction))) / 4
    q = k * theta**2 / (omega_m * h**2)
    free_streaming = (17.2 * fraction * (1 + 0.488 * fraction**(-7 / 6))
                      * (species * q / fraction)**2)
    transition = (growth[:, None] / (1 + free_streaming[None, :]))**0.7
    # The square converts the transfer-amplitude ratio to a power ratio.
    return ((1 + transition) /
            ((1 - fraction)**(0.7 / exponent) + transition))**(2 * exponent / 0.7)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=[
            "exact",
            "total",
            "rescaled",
            "eh",
        ],
        required=True,
    )
    parser.add_argument("--configuration", default="EXAMPLE_EVALUATE1.yaml")
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.chdir(root)
    info = yaml_load_file(str(project / args.configuration))
    fiducial = dict(info.pop("sampler")["evaluate"]["override"])
    info.pop("output", None)
    info["params"]["mnu"] = {"value": 0.06}
    fiducial.pop("mnu", None)
    # The exact same physical calculation feeds every mode: the CAMB
    # settings of the configuration are read here, printed, and used
    # unchanged by every route, so their numerical error cancels in the
    # difference between two modes.
    camb = info["theory"]["camb"]["extra_args"]
    name = next(iter(info["likelihood"]))
    info["likelihood"][name]["print_datavector"] = False
    # Every later mode must run exactly the configuration of the exact
    # run; the saved text of that run is the check.
    configuration = yaml_dump(info)
    if args.mode != "exact":
        assert configuration == (output / "exact_configuration.yaml").read_text()
    (output / (args.mode + "_configuration.yaml")).write_text(configuration)
    print(f"Effective CAMB settings: {camb}", flush=True)
    points = [
        fiducial,
        dict(fiducial, omegam=0.25),
        dict(fiducial, omegam=0.40),
    ]
    np.savetxt(
        output / "points.txt",
        [[p[k] for k in fiducial] for p in points],
        header=" ".join(fiducial),
    )
    model = get_model(info)
    likelihood = model.likelihood[name]
    original = model.provider.get_Pk_interpolator
    cold_requests = []

    def read_power(
        var_pair=("delta_tot", "delta_tot"),  # requested pair of CAMB transfer variables
        **kwargs,  # power-spectrum query options
    ):
        # This test-only substitution intercepts the provider request,
        # not the likelihood or native implementation. It replaces the
        # provider's get_Pk_interpolator below, records every cold-power
        # request, and in total mode answers it with total power. A new
        # process for each route prevents a cached native table hiding
        # the change.
        if tuple(var_pair) == ("delta_nonu", "delta_nonu"):
            assert kwargs.get("nonlinear", False) is False
            cold_requests.append(args.mode)
            if args.mode == "total":
                var_pair = ("delta_tot", "delta_tot")
        return original(var_pair=var_pair, **kwargs)

    model.provider.get_Pk_interpolator = read_power
    if args.mode in ("rescaled", "eh"):
        def rescaled_neutrino_inputs(
            lnPL,  # flattened log linear matter power table
            h,  # Hubble constant in units of 100 km/s/Mpc
        ):
            # Replace the likelihood's cold spectrum by an approximation
            # of P_mm, and keep CAMB everywhere else, so the distance
            # isolates the error of the approximation alone. rescaled:
            # ln P_cb = ln P_mm - 2 ln(1 - f_nu). eh: the Eisenstein-Hu
            # ratio, the conversion the emulmps option cold_power:
            # eisenstein_hu applies on the EMUL2 route.
            cold_requests.append(args.mode)
            omega_nu_h2 = model.provider.get_param("omnuh2")
            fraction = omega_nu_h2 / (model.provider.get_param("omegam") * h**2)
            if args.mode == "rescaled":
                return omega_nu_h2, lnPL - 2 * np.log1p(-fraction)
            # log10k_interp_2D is the physical k grid on this likelihood
            # route. Flatten exactly as lnPL does: z index runs fastest.
            ratio = eh_cold_power_ratio(
                k=10.0**likelihood.log10k_interp_2D,
                z=likelihood.z_interp_2D,
                omega_m=model.provider.get_param("omegam"),
                h=h,
                fraction=fraction,
                species=camb["num_massive_neutrinos"],
                temperature=camb.get("TCMB", 2.7255),
            )
            return omega_nu_h2, lnPL + np.log(ratio).flatten(order="F")

        likelihood.get_neutrino_inputs = rescaled_neutrino_inputs
    np.savetxt(
        output / "blocks.txt",
        np.column_stack(
            (
                ci.compute_data_vector_cluster_starts(),
                ci.compute_data_vector_cluster_sizes(),
            ),
        ),
        fmt="%d",
        header="start size; rows: ss gs gg cg N cc cs",
    )
    # vectors and full_vectors hold the same full-length vectors; both are
    # saved, under the names *_vectors.npy and *_full_vectors.npy
    vectors = []
    full_vectors = []
    for index, point in enumerate(points):
        posterior = model.logposterior(params_values=point, cached=False)
        if not np.isfinite(posterior.loglike):
            raise ValueError("Likelihood failed; no previous vector may be reused.")
        # cached=False above forces a new evaluation; get_datavector then
        # recomputes the full-layout vector (masked entries zero) from the
        # input parameters of that point, sampled values plus the derived
        # inputs of the likelihood
        inputs = model.parameterization.to_input(
            sampled_params_values=model.parameterization.check_sampled(point),
        )
        full = likelihood.get_datavector(**inputs)
        vector = full
        precision = np.asarray(ci.get_inv_cov_masked_cluster())
        assert precision.shape == (len(vector), len(vector))
        assert np.all(np.isfinite(vector))
        full_vectors.append(full.copy())
        vectors.append(vector.copy())
        # Inspect the two true CAMB spectra even in the substitution run.
        # These k values are physical 1/Mpc, with no h rescaling.
        k = np.geomspace(
            1e-4,
            10.0,
            301,
        )
        z = np.array([
            0.0,
            0.5,
            1.0,
            2.0,
        ])
        cold = original(var_pair=("delta_nonu", "delta_nonu"), nonlinear=False)
        total = original(var_pair=("delta_tot", "delta_tot"), nonlinear=False)
        ratio = total.P(z, k) / cold.P(z, k) - 1.0
        np.savetxt(
            output / (args.mode + f"_power_{index}.txt"),
            np.column_stack((k, ratio.T)),
            header="k_per_Mpc Pmm_over_Pcb_minus1_z0 z0p5 z1 z2",
        )
        fraction = (
            model.provider.get_param("omnuh2")
                / (point["omegam"] * (point["H0"] / 100)**2)
        )
        eh_ratio = eh_cold_power_ratio(
            k=k,
            z=z,
            omega_m=point["omegam"],
            h=point["H0"] / 100,
            fraction=fraction,
            species=camb["num_massive_neutrinos"],
            temperature=camb.get("TCMB", 2.7255),
        )
        np.savetxt(
            output / (args.mode + f"_eh_power_residual_{index}.txt"),
            np.column_stack((k, ((1 + ratio) * eh_ratio - 1).T)),
            header="k_per_Mpc Pmm_times_EH_over_Pcb_minus1_z0 z0p5 z1 z2",
        )
        print(
            args.mode,
            index,
            "f_nu",
            fraction,
            "power_fraction_range",
            ratio.min(),
            ratio.max(),
            flush=True,
        )
    assert cold_requests, "The test must actually exercise a cold-power request."
    np.save(output / (args.mode + "_vectors.npy"), vectors)
    np.save(output / (args.mode + "_full_vectors.npy"), full_vectors)
    # The exact run saves the precision; every other mode requires the
    # same matrix bit for bit and then writes E for each point.
    if args.mode == "exact":
        np.save(output / "precision.npy", precision)
    else:
        np.testing.assert_array_equal(precision, np.load(output / "precision.npy"))
        reference = np.load(output / "exact_vectors.npy")
        difference = np.asarray(vectors) - reference
        distances = np.einsum(
            "ni,ij,nj->n",
            difference,
            precision,
            difference,
        )
        np.savetxt(
            output / (args.mode + "_distances.txt"),
            distances,
            header="direct_vector_delta_chi2",
        )
        print(
            "Direct-vector distances:",
            distances,
            flush=True,
        )
    # provenance: the mode, the number of cold-power requests, the SHA-256
    # fingerprint of the compiled interface and the git revisions of the
    # project, the core and CAMB
    native = Path(ci.__file__)
    record = [
        "mode " + args.mode,
        "cold_requests " + str(len(cold_requests)),
        "native_sha256 " + hashlib.sha256(native.read_bytes()).hexdigest(),
    ]
    for repo in [
        project,
        root / "external_modules/code/cosmolike_core",
        root / "external_modules/code/CAMB",
    ]:
        revision = subprocess.check_output(
            [
                "git",
                "-C",
                str(repo),
                "rev-parse",
                "HEAD",
            ],
            text=True,
        ).strip()
        record.append(str(repo) + " " + revision)
    (output / (args.mode + "_provenance.txt")).write_text("\n".join(record) + "\n")
    model.close()
