"""Notebook wrappers for the des_cluster Cosmolike interface.

The EXAMPLE_EVALUATE notebooks drive the compiled interface
(cosmolike_des_cluster_interface) through the same steps as the
likelihoods combo_4x2pt_N and combo_6x2pt_N: run CAMB once
(cnu.get_camb_cosmology), push the power spectra, growth and distances
into the interface with set_cosmology, set the nuisance parameters, and
read off a cluster observable, a halo-model ingredient, or the masked
data vector and its chi2. This module holds those steps once, so every
notebook of this project imports the same wrappers:

    import cosmolike_des_cluster_notebook_wrappers as nw
    nw.init_cosmolike(CLprobe="6x2pt_N", with_data=True)
    N = nw.N_cluster()                       # (richness bin, z bin)
    theta, gammat = nw.gamma_t_cluster()     # (theta, richness, z, source)
    nw.get_chi2(omegam=0.31)

Three layers of state matter here:

- The compiled interface is a C library with global state: every
  init_* and set_* call replaces part of it, and the observables read
  whatever was set last. Each wrapper therefore sets everything it
  depends on (tables, accuracy, cosmology, nuisances) on every call,
  so no call depends on which wrapper ran before it. Resetting the
  accuracy draws a new table key, so cosmolike rebuilds its tables on
  every call (a fraction of a second); the CAMB run is the expensive
  part, and this module keeps the last one (_camb_cosmology), so
  repeated calls at one cosmology cost one CAMB run.
- The project fiducial point lives in this module as plain constants
  (DES_CL_LNLAMBDA0, ...): Table I of arXiv 2503.13631, the point of
  the synthetic data vector (scripts/make_synthetic_data.py). A
  notebook overrides any of them per call
  (nw.N_cluster(MOR=[4.3, 0.943, 0.15, 0.207])).
- The values that mirror the likelihood yaml (the lmax of the internal
  C_ell tables, the integration accuracy, the cluster model switches)
  live in _CONFIG and are set once per notebook with configure(),
  before init_cosmolike.

Array layouts (the cluster wrappers of cosmo2D_wrapper_cluster.cpp):
the first axis is the angular bin or the multipole, the others are the
bins in the order (richness bin, cluster z bin, source or lens bin);
w_cc carries (richness bin 1, richness bin 2, cluster z bin).
cluster_blocks and data_cluster_blocks return the cluster blocks of
a joint vector (a theory vector, the data, its errors) in these same
layouts, so a model and the data go to the plotting functions
(cosmolike_notebook_utils.plot_datavectors_cluster) side by side. The
3x2pt blocks of 6x2pt + N (xi, gamma_t, w_theta) come back in the
layouts of the galaxy plotting functions (cnu.plot_xi, ...).

Every wrapper accepts the same accuracy arguments and combines them as
the other Cocoa notebooks do: CLAccuracyBoost is multiplied by
AccuracyBoost, the integration accuracy grows by |3 (CLAccuracyBoost - 1)|,
and the C_ell table reaches lmax + 20000 (CLAccuracyBoost - 1).

Baryonic feedback (the bfmt section of EXAMPLE_EVALUATE2):
get_baryon_suppression evaluates the suppression S(k, z) of the bfmt
theory block (the nonlinear matter power with feedback divided by the
one without it) on a (z, k) grid through a minimal Cobaya model, and
compute_probes returns every block of the joint vector, the masked
data vector and its chi2 at the fiducial point, with S applied to the
nonlinear power as the likelihood applies it. The linear spectra, which
the cluster counts and the halo model read, do not change.

Run the notebooks after `source start_cocoa.sh`, which sets ROOTDIR (the
cocoa/Cocoa folder) and puts interface/ on the Python path.
"""

import os
import sys

import numpy as np
from getdist import IniFile

# the shared notebook utilities live in cosmolike_core; the compiled
# interface is on the path already (each project's interface/
# directory is part of the Cocoa PYTHONPATH); ROOTDIR is the cocoa/Cocoa
# folder, set by start_cocoa.sh
sys.path.insert(0, os.environ["ROOTDIR"] + "/external_modules/code/cosmolike_core")
import cosmolike_notebook_utils as cnu
from cosmolike_notebook_utils.fisher import nonlimber_derivative_mode
import cosmolike_des_cluster_interface as ci


# ----------------------------------------------------------------------
# Project fiducial point: Table I of arXiv 2503.13631, the evaluate
# override of EXAMPLE_EVALUATE1/2.yaml and the point of the synthetic
# data (FIDUCIAL_* of scripts/make_synthetic_data.py)
# ----------------------------------------------------------------------
As_1e9 = 2.19
ns = 0.96859
H0 = 69.0
omegab = 0.048
omegam = 0.3
# one massive eigenstate; the examples fix mnu = 0.06 eV (Table I has
# Omega_nu h^2 = 0.00083)
mnu = 0.06
w = -1.0
w0pwa = -1.0

# sources (4 bins): photo-z shift, shear calibration, NLA (a1, eta1)
DES_DZ_S1 = 0.034
DES_DZ_S2 = 0.028
DES_DZ_S3 = 0.011
DES_DZ_S4 = -0.010
DES_M1 = 0.0
DES_M2 = 0.0
DES_M3 = 0.0
DES_M4 = 0.0
DES_A1_1 = 0.0
DES_A1_2 = 0.0

# MagLim lenses (6 bins): photo-z shift and stretch, linear bias,
# magnification (fixed), point mass
DES_DZ_L1 = 0.005
DES_DZ_L2 = 0.003
DES_DZ_L3 = 0.001
DES_DZ_L4 = -0.002
DES_DZ_L5 = 0.001
DES_DZ_L6 = 0.008
DES_DZ2_L1 = 1.0
DES_DZ2_L2 = 1.0
DES_DZ2_L3 = 1.0
DES_DZ2_L4 = 1.0
DES_DZ2_L5 = 1.0
DES_DZ2_L6 = 1.0
DES_B1_1 = 1.42
DES_B1_2 = 1.66
DES_B1_3 = 1.70
DES_B1_4 = 1.62
DES_B1_5 = 1.78
DES_B1_6 = 1.75
DES_BMAG_1 = -1.57
DES_BMAG_2 = -1.70
DES_BMAG_3 = -0.25
DES_BMAG_4 = 1.50
DES_BMAG_5 = 2.22
DES_BMAG_6 = 2.80
DES_PM1 = 0.0
DES_PM2 = 0.0
DES_PM3 = 0.0
DES_PM4 = 0.0
DES_PM5 = 0.0
DES_PM6 = 0.0

# clusters: mass-observable relation (eqs 18-19) and selection bias
# (eq 23; DES_CL_BSZ is the power of (1 + zbar)/1.45, 0 in the paper)
DES_CL_LNLAMBDA0 = 4.26
DES_CL_A_LAMBDA = 0.943
DES_CL_SIGMA_INT = 0.15
DES_CL_B_LAMBDA = 0.207
DES_CL_BS1 = 1.1
DES_CL_BS2 = 0.2
DES_CL_R0 = 30.0
DES_CL_BSZ = 0.0

# default nuisance vectors built from the constants above; wrappers
# take None and fall back to these, so a call overrides one vector
# without retyping the rest. The entries a model does not use are the
# values the likelihood sends (params_source_y6.yaml,
# params_lens_maglim.yaml): NLA reads A1 only.
A1_FID = [DES_A1_1, DES_A1_2, 0, 0]
A2_FID = [0, 0, 0, 0]
BTA_FID = [1.0, 0, 0, 0]
SHEAR_PHOTOZ_FID = [DES_DZ_S1, DES_DZ_S2, DES_DZ_S3, DES_DZ_S4]
M_FID = [DES_M1, DES_M2, DES_M3, DES_M4]
LENS_PHOTOZ_FID = [DES_DZ_L1, DES_DZ_L2, DES_DZ_L3,
                   DES_DZ_L4, DES_DZ_L5, DES_DZ_L6]
LENS_STRETCH_FID = [DES_DZ2_L1, DES_DZ2_L2, DES_DZ2_L3,
                    DES_DZ2_L4, DES_DZ2_L5, DES_DZ2_L6]
B1_FID = [DES_B1_1, DES_B1_2, DES_B1_3, DES_B1_4, DES_B1_5, DES_B1_6]
BMAG_FID = [DES_BMAG_1, DES_BMAG_2, DES_BMAG_3,
            DES_BMAG_4, DES_BMAG_5, DES_BMAG_6]
ZEROS6 = [0, 0, 0, 0, 0, 0]
PM_FID = [DES_PM1, DES_PM2, DES_PM3, DES_PM4, DES_PM5, DES_PM6]
# cluster.mor order: ln lambda_0, A_lambda, sigma_int, B_lambda
MOR_FID = [DES_CL_LNLAMBDA0, DES_CL_A_LAMBDA,
           DES_CL_SIGMA_INT, DES_CL_B_LAMBDA]
# cluster.selection order (Y6 model): b_s1, b_s2, r_0 [Mpc/h], s3
SELECTION_FID = [DES_CL_BS1, DES_CL_BS2, DES_CL_R0, DES_CL_BSZ]

# c/H0 in Mpc/h: cosmolike works with distances in c/H0, so k [h/Mpc]
# = k [code] / COVERH0 and P [(Mpc/h)^3] = P [code] * COVERH0^3
COVERH0 = 2997.92458

# ----------------------------------------------------------------------
# Per-notebook configuration
# ----------------------------------------------------------------------
# The options of likelihood/combo_6x2pt_N.yaml (same defaults), plus
# where the dataset lives. Set them with configure() BEFORE
# init_cosmolike: the init sequence reads them.
_CONFIG = {
    "nonlimber_accuracyboost": 1.0,
    "nonlimber_lowrank_gg": 0,
    "nonlimber_lowrank_rank": 5,
    "nonlimber_lowrank_lmax": 150,
    # Base early-exit tolerances; Fisher reads temporarily use zero.
    "nonlimber_tolerance_gg": 0.002,
    "nonlimber_tolerance_gs": 0.01,
    "nonlimber_tolerance_ss": 0.0002,
    # FKEM multipole cap, separate from the low-rank engine cap.
    "lmax_nonlimber": 150,
    # Upper redshift, independent of sampling; matches this project YAML.
    "nonlimber_zmax": 4.0,
    "lmax": 75000,              # base of the internal C_ell tables
    "accuracyboost": 1.0,
    "integration_accuracy": 1,  # 1 for the Y6 inputs (see the yaml)
    "non_linear_emul": 2,       # 1 = EuclidEmulator2, 2 = halofit
    "path": "../../external_modules/data/des_cluster",
    "data_file": "des_cluster_y6_6x2ptN.dataset",
    "IA_model": 0,              # NLA (cluster lensing has no TATT)
    "IA_redshift_evolution": 3,
    "IA_code": 0,               # 0 = C FASTPT (NLA always uses 0)
    # [b1, b2, bs2, b3, bmag] evolution flags (see bias.c)
    "bias_model": [0, 0, 0, 1, 0],
    # n(z) photo-z conventions: interpolation 0 = cspline, 1 = linear,
    # 2+ = Steffen monotone; z column 0 = Z_LOW, 1 = Z_MID
    "photoz_histogram_akima": 0,
    "photoz_histogram_akima_factor": 3,  # 3, 5 or 7; independent of accuracy
    "photoz_interpolation_type": 0,
    "photoz_zmid_convention": 0,
    # C-FAST-PT internal (convolution) grid / output grid; 1.0 = equal
    "internal_accuracyboost": 1.0,
    "adopt_limber_gs": 1,
    "adopt_limber_ss": 1,
    "adopt_limber_gg": 0,
    "include_HOD_GX": 0,
    "include_halo_IA": 0,
    # cluster model (structs_cluster.h; the likelihood yaml documents
    # every switch)
    "cluster_kernel_mode": 0,       # 0 = volume, 1 = abundance weighted
    "cluster_selection_model": 2,   # 0 = none, 1 = Y1, 2 = Y6 (eq 23)
    "cluster_ytransform": 1,        # 1 = Sigma = Y gamma_t (eq 15)
    "cluster_include_ia": 1,
    "cluster_magnification": -2.0,  # C_c (eq 28); 0 switches it off
    "cluster_hmf_alpha_mode": 0,    # 0 = Tinker alpha fixed at 0.368
    "cluster_adopt_limber_cc": 0,   # w_cc: 0 = non-Limber + RSD, 1 = Limber
    "cluster_adopt_limber_cg": 0,   # w_cg: 0 = non-Limber + RSD, 1 = Limber
}

# filled by init_cosmolike from the .dataset file: the angular binning
# and the bin edges of the loaded data (get_datavector needs the
# binning back after a wrapper re-binned)
_DATASET = {}

# the last CAMB run: (arguments, tuple of cnu.get_camb_cosmology)
_CAMB_CACHE = {"key": None, "value": None}


def configure(**overrides):
    """Sets this notebook's yaml-mirroring values, once per notebook.

    Every keyword must already exist in _CONFIG; an unknown name is
    almost always a typo, so it raises instead of being stored
    silently. Call it before init_cosmolike (the init sequence reads
    the model switches).

    The endpoint can also change after initialization. Updating the compiled
    setting here makes the next prediction rebuild the affected projections,
    including helpers that prepare CAMB directly instead of using _set_state.
    It must be finite and at least 4.0; invalid values leave _CONFIG intact.

    Arguments:
      overrides = keyword form of any _CONFIG entry, e.g.
                  configure(cluster_ytransform=0).

    Returns:
      nothing; later wrapper calls read the stored values.

    Raises:
      KeyError naming the unknown keyword and the valid names.
      ValueError for a nonfinite endpoint or one below 4.0.
    """
    if "nonlimber_zmax" in overrides:
        endpoint = float(overrides["nonlimber_zmax"])
        if not np.isfinite(endpoint) or 4.0 > endpoint:
            raise ValueError(f"nonlimber_zmax = {endpoint}; choose a finite value >= 4.0")

    if overrides.get("photoz_histogram_akima", 0) not in (0, 1):
        raise ValueError("photoz_histogram_akima must be 0 or 1")

    for name, value in overrides.items():
        if name not in _CONFIG:
            raise KeyError(
                f"configure() got unknown option '{name}'; valid options: "
                + ", ".join(sorted(_CONFIG)),
            )
        _CONFIG[name] = value
    if "nonlimber_zmax" in overrides:
        ci.init_nonlimber_zmax(zmax=endpoint)


def _ini_list(
    ini,  # getdist IniFile holding the .dataset entries
    key,  # the entry name
    tp,   # conversion applied to each piece (float or int)
):
    """Read one list-valued .dataset entry, e.g. `richness_edges = 20, 30, 45`.

    Commas become spaces, the text is split at whitespace, and the list
    comprehension converts each piece with tp (the same helper as in
    likelihood/_cosmolike_prototype_base.py).

    Arguments:
      ini = the getdist IniFile holding the .dataset entries
      key = the entry name, a string
      tp  = the conversion applied to each piece (float or int)

    Returns:
      a Python list of tp values, in file order.
    """
    return [tp(x) for x in ini.string(key).replace(",", " ").split()]


def _vector(x):
    """A fresh float64 copy of x for the compiled interface.

    carma (the C++ layer that turns numpy arrays into the Armadillo
    vectors of the compiled code) borrows the buffer of a numpy array
    handed to an armadillo argument and refuses one it cannot own (a
    slice such as z[::2], a read-only array); a copy is always accepted.

    Arguments:
      x = a number sequence or numpy array

    Returns:
      a new, contiguous float64 numpy array with the values of x.
    """
    return np.array(x, dtype=np.float64)


def init_cosmolike(
    CLprobe="6x2pt_N",  # probe name of ci.init_probes_cluster ("6x2pt_N", ...)
    with_data=False,    # True also loads covariance, mask and data vector
    lmax=None,          # base lmax of the C_ell tables; None = _CONFIG
):
    """One-time interface setup, in the order the likelihood runs it.

    The init chain of likelihood/_cosmolike_prototype_base.py
    (initialize, then init_cluster_related) for the cluster combos:
    probes, binning, photo-z and Limber conventions, accuracy, the
    lens and source n(z), then the cluster part (survey area, model
    switches, richness bins, selection kernels <phi_i|z>, pairs), the
    IA model and the galaxy-bias model. The cluster file's z column uses
    cluster_zmid_convention (1 for sample positions, 0 for left edges);
    an optional cluster_area_file supplies the count area against z.
    Without it, an empty area table clears any previous sample's table.
    The chi2 machinery (mask, data
    vector, covariance of the joint vector) only loads when asked: the
    covariance file is large, and the plotting-only notebooks never
    need it.

    Arguments:
      CLprobe   = a probe name of ci.init_probes_cluster: "6x2pt_N" (every
                  block), "4x2pt_N" (gg + cg + N + cc + cs), "N", "N_cc",
                  "N_cs", "cs", "cc", "cg", "3x2pt". It fixes which blocks
                  enter the masked data vector; the observable wrappers work
                  with any of them.
      with_data = True also loads covariance, mask, and data vector, which
                  get_datavector and get_chi2 need.
      lmax      = base lmax of the internal C_ell tables, or None for the
                  configure()d value.

    Returns:
      the parsed IniFile, for notebooks that read extra entries.

    Side effects:
      replaces the compiled interface's global state and records the
      dataset's binning and bin edges in this module (_DATASET).
    """
    if lmax is None:
        lmax = _CONFIG["lmax"]
    ini = IniFile(os.path.normpath(os.path.join(_CONFIG["path"], _CONFIG["data_file"])))

    dataset_values = dict(
        ntheta=int(ini.int("n_theta")),
        theta_min_arcmin=ini.float("theta_min_arcmin"),
        theta_max_arcmin=ini.float("theta_max_arcmin"),
        lens_ntomo=int(ini.int("lens_ntomo")),
        source_ntomo=int(ini.int("source_ntomo")),
        cluster_ntomo=int(ini.int("cluster_ntomo")),
        cluster_zbin_edges=np.array(
            _ini_list(
                ini,
                "cluster_zbin_edges",
                float,
            ),
        ),
        richness_edges=np.array(
            _ini_list(
                ini,
                "richness_edges",
                float,
            ),
        ),
        survey_area_deg2=ini.float("survey_area_deg2"),
        cg_lens_bins=_ini_list(
            ini,
            "cg_lens_bins",
            int,
        ),
    )
    cluster_zmid_convention = ini.int("cluster_zmid_convention", 1)
    if cluster_zmid_convention not in (0, 1):
        raise ValueError(
            f"cluster_zmid_convention={cluster_zmid_convention}; expected 0 or 1 "
            "in the dataset file"
        )
    cluster_area_file = (
        ini.relativeFileName("cluster_area_file")
        if ini.hasKey("cluster_area_file") else None
    )
    area = np.zeros((0, 2))
    if cluster_area_file is not None:
        area = np.loadtxt(cluster_area_file)
        if 2 != area.ndim or 2 != area.shape[1]:
            raise ValueError(
                f"{cluster_area_file}: expected two columns (z, area in deg^2)"
            )

    _DATASET.clear()
    _DATASET.update(dataset_values)
    ci.initial_setup()
    ci.init_nonlimber_zmax(zmax=float(_CONFIG["nonlimber_zmax"]))
    ci.init_nonlimber_tolerance(
        gg_tol=float(_CONFIG["nonlimber_tolerance_gg"]),
        gs_tol=float(_CONFIG["nonlimber_tolerance_gs"]),
    )
    ci.init_nonlimber_tolerance_ss(ss_tol=float(_CONFIG["nonlimber_tolerance_ss"]))
    ci.init_lmax_nonlimber(lmax=int(_CONFIG["lmax_nonlimber"]))
    ci.init_nonlimber_accuracy_boost(
        nonlimber_boost=float(_CONFIG["nonlimber_accuracyboost"]),
    )
    ci.init_lowrank_nonlimber_gg(
        flag=int(_CONFIG["nonlimber_lowrank_gg"]),
        nrank=int(_CONFIG["nonlimber_lowrank_rank"]),
        lmax=int(_CONFIG["nonlimber_lowrank_lmax"]),
    )
    ci.reset_cluster()  # cluster defaults + fresh cluster cache keys
    ci.init_probes_cluster(possible_probes=CLprobe)
    ci.init_binning(
        _DATASET["ntheta"],
        _DATASET["theta_min_arcmin"],
        _DATASET["theta_max_arcmin"],
    )
    ci.set_log_level_info()
    ci.init_photoz_histogram_akima(
        enabled=int(_CONFIG["photoz_histogram_akima"]),
        preparation_factor=int(_CONFIG["photoz_histogram_akima_factor"]),
    )
    ci.init_photoz_conventions(
        interpolation_type=int(_CONFIG["photoz_interpolation_type"]),
        zmid_convention=int(_CONFIG["photoz_zmid_convention"]),
    )
    ci.init_fpt_internal_boost(internal_boost=float(_CONFIG["internal_accuracyboost"]))
    ci.init_adopt_limber_gs(adopt_limber_gs=int(_CONFIG["adopt_limber_gs"]))
    ci.init_adopt_limber_ss(adopt_limber_ss=int(_CONFIG["adopt_limber_ss"]))
    ci.init_adopt_limber_gg(adopt_limber_gg=int(_CONFIG["adopt_limber_gg"]))
    ci.init_include_HOD_GX(include_HOD_GX=int(_CONFIG["include_HOD_GX"]))
    ci.init_include_halo_IA(include_halo_IA=int(_CONFIG["include_halo_IA"]))

    ci.init_ntable_lmax(lmax=int(lmax))
    ci.init_accuracy_boost(
        accuracy_boost=float(_CONFIG["accuracyboost"]),
        integration_accuracy=int(_CONFIG["integration_accuracy"]),
    )
    ci.init_cosmo_runmode(is_linear=False)
    ci.init_redshift_distributions_from_files(
        lens_multihisto_file=ini.relativeFileName('nz_lens_file'),
        lens_ntomo=_DATASET["lens_ntomo"],
        source_multihisto_file=ini.relativeFileName('nz_source_file'),
        source_ntomo=_DATASET["source_ntomo"],
    )

    # cluster model, richness bins, selection kernels and pairs: they
    # fix the block sizes of the joint vector (init_cluster_related of
    # the likelihood)
    # survey area (deg^2) of the counts, eq (16); sigma_e is read only
    # by the covariance code
    ci.init_survey_parameters(
        surveyname="DES",
        area=_DATASET["survey_area_deg2"],
        sigma_e=ini.float("sigma_e", 0.0),
    )
    ci.init_cluster_model(
        mor_model=0,  # lognormal, eqs (18)-(19)
        kernel_mode=int(_CONFIG["cluster_kernel_mode"]),
        selection_model=int(_CONFIG["cluster_selection_model"]),
        ytransform=int(_CONFIG["cluster_ytransform"]),
        include_ia=int(_CONFIG["cluster_include_ia"]),
        magnification=float(_CONFIG["cluster_magnification"]),
    )
    ci.init_cluster_hmf_alpha_mode(hmf_alpha_mode=int(_CONFIG["cluster_hmf_alpha_mode"]))
    ci.init_cluster_adopt_limber(
        adopt_limber_cc=int(_CONFIG["cluster_adopt_limber_cc"]),
        adopt_limber_cg=int(_CONFIG["cluster_adopt_limber_cg"]),
    )
    ci.init_cluster_richness_bins(
        lambda_min=_DATASET["richness_edges"][:-1].copy(),
        lambda_max=_DATASET["richness_edges"][1:].copy(),
    )
    # columns: z, then <phi_i|z> of each cluster redshift bin
    nz_cluster = np.loadtxt(ini.relativeFileName('nz_cluster_file'))
    ci.set_cluster_zdist(
        nofz=nz_cluster,
        zbin_min=_DATASET["cluster_zbin_edges"][:-1].copy(),
        zbin_max=_DATASET["cluster_zbin_edges"][1:].copy(),
        zmid_convention=cluster_zmid_convention,
    )
    ci.set_cluster_area(area=area)
    ci.init_cluster_pairs(cg_lens_bin=_DATASET["cg_lens_bins"])

    if with_data:
        ci.init_data_cluster(
            ini.relativeFileName('cov_file'),
            ini.relativeFileName('mask_file'),
            ini.relativeFileName('data_file'),
        )

    ci.init_IA(
        ia_model=int(_CONFIG["IA_model"]),
        ia_redshift_evolution=int(_CONFIG["IA_redshift_evolution"]),
        ia_code=int(_CONFIG["IA_code"]),
    )
    ci.init_bias(bias_model=_CONFIG["bias_model"])
    return ini


def dataset_info():
    """Binning and bin edges of the dataset init_cosmolike loaded.

    Returns:
      dict (a copy) with ntheta, theta_min_arcmin, theta_max_arcmin,
      lens_ntomo, source_ntomo, cluster_ntomo, cluster_zbin_edges,
      richness_edges, survey_area_deg2 and cg_lens_bins (the lens bin
      paired with each cluster redshift bin in w_cg, -1 = none).
    """
    return dict(_DATASET)


def _camb_cosmology(**kwargs):
    """cnu.get_camb_cosmology with a one-entry memory.

    Every wrapper rebuilds the full interface state, so a notebook
    that reads ten observables at one point would otherwise run CAMB
    ten times.

    Arguments:
      kwargs = the arguments of cnu.get_camb_cosmology.

    Returns:
      its tuple (log10k_2D, z_2D, lnPL, lnPNL, G, z_G, z_1D, chi,
      omegan2, lnPL_cb).

    Side effects:
      replaces the stored run (_CAMB_CACHE) when any argument changed.
    """
    # the key lists the arguments as (name, value) pairs sorted by name, so
    # the same call written in another argument order gives the same key
    key = tuple(sorted(kwargs.items()))
    if _CAMB_CACHE["key"] != key:
        _CAMB_CACHE["value"] = cnu.get_camb_cosmology(**kwargs)
        _CAMB_CACHE["key"] = key
    return _CAMB_CACHE["value"]


def _apply_baryon_suppression(
    lnPNL,        # ln P_nonlinear flattened (n_z*n_k entries)
    z_interp_2D,  # the n_z redshift nodes of the table
    sup,          # {z node: S over the n_k wavenumbers}
):
    """Returns a copy of the nonlinear ln P table with ln S(k, z) added.

    This is the operation the likelihood applies when
    external_baryon_suppression is set: the baryonic suppression S of
    the bfmt theory block multiplies the nonlinear matter power, so
    ln S is added to ln P_nonlinear, and the linear tables (which the
    cluster counts and the halo model read) stay as they are. The
    table is flattened with the redshift running fastest (Fortran
    order: entry i + j*n_z holds redshift i and wavenumber j), so the
    slice [i :: n_z] holds every wavenumber of redshift i.

    The whole dictionary is checked before the copy changes: a missing
    redshift or a non-positive S would otherwise surface only as a NaN
    chi2. The input table is never modified, because it belongs to the
    module's stored CAMB run (_camb_cosmology), which later wrapper
    calls must find unchanged.

    Arguments:
      lnPNL       = 1D array, ln P_nonlinear flattened as above (n_z*n_k
                    entries).
      z_interp_2D = 1D array of the n_z redshift nodes of the table.
      sup         = dict {redshift node: 1D array of S over the n_k
                    wavenumbers}, as get_baryon_suppression returns it.

    Returns:
      a new 1D array: lnPNL plus ln S at every (z, k) node.

    Raises:
      ValueError naming the first redshift node that has no S array, or
      whose S is not positive and finite everywhere.
    """
    for z_val in z_interp_2D:
        # {float(z_val)!r} prints the node as a plain Python float with
        # every digit needed to reproduce it, so the message shows the
        # exact value a dictionary key must equal
        if z_val not in sup:
            raise ValueError(
                f"sup has no suppression at z = {float(z_val)!r}, a node of "
                "the CAMB redshift grid; compute sup with "
                "get_baryon_suppression on the z_grid that compute_probes "
                "returns (the lookup needs exactly equal redshifts)",
            )
        suppression = np.asarray(sup[z_val])
        if not (np.all(np.isfinite(suppression)) and np.all(0.0 < suppression)):
            raise ValueError(
                f"sup at z = {float(z_val)!r} holds a value of S that is not "
                "positive and finite; ln S needs 0 < S < infinity: check "
                "the feedback parameters handed to get_baryon_suppression",
            )
    # a private copy of ln P_nonlinear, modified in place below
    lnPNL = np.array(lnPNL, copy=True)
    for i, z_val in enumerate(z_interp_2D):
        # every k row of redshift z_i sits at stride len(z) in the
        # flattened table, the layout set_cosmology expects; sup[z_val]
        # looks the redshift up by exact float equality, which holds
        # because sup was computed on this same z grid
        lnPNL[i :: len(z_interp_2D)] += np.log(sup[z_val])
    return lnPNL


def _set_state(
    omegam,                    # total matter density today, Omega_m
    omegab,                    # baryon density today, Omega_b
    H0,                        # Hubble constant today [km/s/Mpc]
    ns,                        # primordial spectral index, n_s
    As_1e9,                    # 10^9 A_s, primordial amplitude
    w,                         # dark-energy equation of state today, w0
    w0pwa,                     # w0 + wa (equal to w when wa = 0)
    mnu,                       # sum of the neutrino masses [eV]
    AccuracyBoost,             # overall accuracy multiplier (CAMB and CosmoLike)
    kmax,                      # largest wavenumber of the CAMB P(k) table [1/Mpc]
    k_per_logint,              # CAMB wavenumbers per log interval
    CAMBAccuracyBoost,         # CAMB accuracy multiplier
    CLAccuracyBoost,           # CosmoLike table-density multiplier
    CLIntegrationAccuracy,     # CosmoLike integration-accuracy level
    non_linear_emul,           # nonlinear P(k): 1 = EE2, 2 = halofit
    binning=None,              # (ntheta, theta_min, theta_max); None = dataset's
    M=None,                    # shear calibration m per source bin; None = fiducial
    shear_photoz_bias=None,    # source photo-z shifts per bin; None = fiducial
    A1=None,                   # IA amplitude slots; None = A1_FID
    A2=None,                   # TATT tidal-torquing slots; None = A2_FID
    BTA=None,                  # TATT density-weighting slots b_TA; None = BTA_FID
    lens_photoz_bias=None,     # lens photo-z shifts per bin; None = fiducial
    lens_photoz_stretch=None,  # lens photo-z stretches, one per bin; None = fiducial
    B1=None,                   # linear galaxy bias b1 per lens bin; None = B1_FID
    B2=None,                   # second-order bias b2 per lens bin; None = zeros
    B_MAG=None,                # magnification bias per lens bin; None = BMAG_FID
    B3nl=None,                 # third-order nonlocal bias per lens bin; None = zeros
    BK=None,                   # k^2 (derivative) bias per lens bin; None = zeros
    PM=None,                   # point-mass amplitudes per lens bin; None = PM_FID
    MOR=None,                  # mass-observable relation [ln lambda_0, A, sigma, B]
    SEL=None,                  # selection bias in active model slot order
    sup=None,                  # baryon suppression {z: S over k}, or None
):
    """Runs CAMB and pushes one complete state into the interface.

    This is the body every wrapper shares: the accuracy folds and
    lookup tables, the angular binning, the cosmology (power spectra,
    growth, distances from one CAMB run), and the nuisance parameters
    in the order the likelihood sets them (lens, source, cluster).
    None vectors fall back to the module fiducials, so every call
    sets the complete state.

    The growth factor goes in on the dense 1D redshift grid, as the
    likelihood sends it (z_G of ci.set_cosmology): cosmolike reads G
    linearly in z, and the cluster abundance amplifies a growth error
    5-15x, so the coarse grid of the power spectra is not enough.
    cnu.get_camb_cosmology returns G on that dense grid, with its z
    nodes (z_growth).

    Arguments:
      omegam ... non_linear_emul = the cosmology and accuracy
                 arguments, forwarded to cnu.get_camb_cosmology
                 (kmax in 1/Mpc; see its docstring for the grids).
      binning  = (ntheta, theta_min_arcmin, theta_max_arcmin) of the
                 real-space statistics, or None for the dataset's.
      M, shear_photoz_bias, A1, A2, BTA = source nuisance vectors.
      lens_photoz_bias, lens_photoz_stretch, B1, B2, B_MAG, B3nl, BK,
                 PM = lens nuisance vectors.
      MOR      = mass-observable relation {ln lambda_0, A_lambda,
                 sigma_int, B_lambda}.
      SEL      = selection bias: Y6 {b_s1, b_s2, r_0 [Mpc/h], s3};
                 Y1 {b_s0, b_s1, redshift power, unused}.
      sup      = None, or the baryonic suppression {z: S array over k}
                 of get_baryon_suppression, computed on the z grid of
                 this CAMB run (compute_probes returns it as z_grid):
                 S multiplies the nonlinear power handed to
                 set_cosmology (_apply_baryon_suppression), as the
                 likelihood applies it with external_baryon_suppression.

    Returns:
      (z_interp_2D, log10k_interp_2D): the redshift nodes and the log10
      of the wavenumbers [h/Mpc] of the power-spectrum tables just
      installed; the interface state itself is the main result.

    Raises:
      ValueError from _apply_baryon_suppression when sup does not fit
      the redshift grid.
    """
    ci.init_nonlimber_zmax(zmax=float(_CONFIG["nonlimber_zmax"]))
    (
        log10k_interp_2D,
        z_interp_2D,
        lnPL,
        lnPNL,
        G_growth,
        z_growth,
        z_interp_1D,
        chi,
        omegan2,
        lnPL_cb,
    ) = _camb_cosmology(
        omegam=omegam,
        omegab=omegab,
        H0=H0,
        ns=ns,
        As_1e9=As_1e9,
        w=w,
        w0pwa=w0pwa,
        mnu=mnu,
        AccuracyBoost=AccuracyBoost,
        kmax=kmax,
        k_per_logint=k_per_logint,
        CAMBAccuracyBoost=CAMBAccuracyBoost,
        CLAccuracyBoost=CLAccuracyBoost,
        non_linear_emul=non_linear_emul,
    )
    if sup is not None:
        # only the nonlinear table changes: lnPL and lnPL_cb, the linear
        # spectra of the halo model and the cluster counts, stay as CAMB
        # returned them
        lnPNL = _apply_baryon_suppression(
            lnPNL=lnPNL,
            z_interp_2D=z_interp_2D,
            sup=sup,
        )
    # CAMB (and other libraries) may call omp_set_num_threads: restore
    # the thread count of cosmolike's parallel regions, as the
    # likelihood does before every interface call
    ci.set_omp_threads(int(os.environ.get("OMP_NUM_THREADS", 1)))

    # the accuracy combination shared with the other Cocoa notebooks: the
    # overall boost multiplies the cosmolike boost, and the integration
    # accuracy and the C_ell table length grow with it
    CLAccuracyBoost = CLAccuracyBoost * AccuracyBoost
    CLIntegrationAccuracy = max(0, CLIntegrationAccuracy + abs(3*(CLAccuracyBoost - 1.0)))
    ci.init_ntable_lmax(lmax=int(_CONFIG["lmax"] + 20000*(CLAccuracyBoost - 1)))
    cnu.set_notebook_accuracy(
        ci,
        accuracy_boost=CLAccuracyBoost,
        integration_accuracy=int(CLIntegrationAccuracy),
        internal_accuracyboost=_CONFIG["internal_accuracyboost"],
    )
    ci.init_photoz_histogram_akima(
        enabled=int(_CONFIG["photoz_histogram_akima"]),
        preparation_factor=int(_CONFIG["photoz_histogram_akima_factor"]),
    )
    ci.init_photoz_conventions(
        interpolation_type=int(_CONFIG["photoz_interpolation_type"]),
        zmid_convention=int(_CONFIG["photoz_zmid_convention"]),
    )
    if binning is None:
        binning = (_DATASET["ntheta"], _DATASET["theta_min_arcmin"],
                   _DATASET["theta_max_arcmin"])
    # init_binning draws a new table key when the number of bins or the
    # angular range changes, so the cached Legendre kernels rebuild
    ci.init_binning(
        int(binning[0]),
        binning[1],
        binning[2],
    )
    ci.init_bias(bias_model=_CONFIG["bias_model"])

    # Halo statistics need the cold spectrum at every redshift, together
    # with Omega_nu h^2 for their cold-matter mass-radius relation.
    ci.set_cosmology(
        omegam=omegam,
        omegab=omegab,
        H0=H0,
        log10k_2D=log10k_interp_2D,
        z_2D=z_interp_2D,
        lnP_linear=lnPL,
        lnP_nonlinear=lnPNL,
        G=G_growth,
        z_G=z_growth,
        z_1D=z_interp_1D,
        chi=chi,
        omegan2=omegan2,
        lnP_linear_cb=lnPL_cb,
    )

    # lens, source and cluster nuisances, in the likelihood's order
    ci.set_point_mass(PMV=PM_FID if PM is None else PM)
    ci.set_nuisance_bias(
        B1=B1_FID if B1 is None else B1,
        B2=ZEROS6 if B2 is None else B2,
        B_MAG=BMAG_FID if B_MAG is None else B_MAG,
        B3nl=ZEROS6 if B3nl is None else B3nl,
        BK=ZEROS6 if BK is None else BK,
    )
    ci.set_nuisance_clustering_photoz(
        bias=LENS_PHOTOZ_FID if lens_photoz_bias is None else lens_photoz_bias,
        stretch=(LENS_STRETCH_FID if lens_photoz_stretch is None
                 else lens_photoz_stretch),
    )
    ci.set_nuisance_shear_calib(M=M_FID if M is None else M)
    ci.set_nuisance_shear_photoz(
        bias=SHEAR_PHOTOZ_FID if shear_photoz_bias is None
        else shear_photoz_bias,
    )
    ci.set_nuisance_ia(
        A1=A1_FID if A1 is None else A1,
        A2=A2_FID if A2 is None else A2,
        B_TA=BTA_FID if BTA is None else BTA,
    )
    ci.set_nuisance_cluster_mor(MOR=MOR_FID if MOR is None else MOR)
    if SEL is None:
        SEL = SELECTION_FID
        if 1 == int(_CONFIG["cluster_selection_model"]):
            # Y1 reads the redshift exponent in slot 2 and ignores slot 3.
            SEL = [DES_CL_BS1, DES_CL_BS2, DES_CL_BSZ, 0.0]
    ci.set_nuisance_cluster_selection(SEL=SEL)
    ci.reset_bary_struct()
    # the grids of the tables just installed: compute_probes hands them
    # on to get_baryon_suppression
    return (z_interp_2D, log10k_interp_2D)


def _state(
    ntheta=None,                 # number of log-spaced angular bins; None = dataset's
    theta_min_arcmin=None,       # smallest angular bin edge [arcmin]; None = dataset's
    theta_max_arcmin=None,       # largest angular bin edge [arcmin]; None = dataset's
    omegam=omegam,               # total matter density today, Omega_m
    omegab=omegab,               # baryon density today, Omega_b
    H0=H0,                       # Hubble constant today [km/s/Mpc]
    ns=ns,                       # primordial spectral index, n_s
    As_1e9=As_1e9,               # 10^9 A_s, primordial amplitude
    w=w,                         # dark-energy equation of state today, w0
    w0pwa=w0pwa,                 # w0 + wa (equal to w when wa = 0)
    mnu=mnu,                     # sum of the neutrino masses [eV]
    AccuracyBoost=1.0,           # overall accuracy multiplier (CAMB and CosmoLike)
    kmax=10.0,                   # largest wavenumber of the CAMB P(k) table [1/Mpc]
    k_per_logint=12,             # CAMB wavenumbers per log interval
    CAMBAccuracyBoost=1.0,       # CAMB accuracy multiplier
    CLAccuracyBoost=None,        # CosmoLike table-density multiplier; None = _CONFIG
    CLIntegrationAccuracy=None,  # CosmoLike integration level; None = _CONFIG
    non_linear_emul=None,        # nonlinear P(k): 1 = EE2, 2 = halofit; None = _CONFIG
    sup=None,                    # baryon suppression {z: S over k}, or None
    **nuisance,                  # nuisance vectors of _set_state (M, A1, B1, MOR, ...)
):
    """The keyword interface every public wrapper shares.

    Fills the defaults that live in _CONFIG or in the dataset and
    calls _set_state.

    Arguments:
      ntheta, theta_min_arcmin, theta_max_arcmin = angular binning of the
          real-space statistics; None for the dataset's. It can change between
          calls without restarting the kernel.
      omegam, omegab, H0, ns, As_1e9, w, w0pwa, mnu = cosmology
          (default: module fiducials).
      AccuracyBoost, kmax, k_per_logint, CAMBAccuracyBoost, CLAccuracyBoost,
      CLIntegrationAccuracy = accuracy knobs; kmax and k_per_logint default to
          the camb block of the example yamls, the cosmolike ones to the
          configure()d likelihood values.
      non_linear_emul = 1 EuclidEmulator2, 2 halofit; None for the configure()d
                        value.
      sup             = None, or the baryonic suppression {z: S array over k}
                        of get_baryon_suppression, applied to the nonlinear
                        power (see _set_state); a public wrapper forwards it
                        like any other keyword, e.g. w_cc(selection_bias=True,
                        sup=sup).
      nuisance        = any nuisance vector of _set_state (M, A1, B1, MOR, SEL,
                        ...).

    Returns:
      (z_interp_2D, log10k_interp_2D) of _set_state: the grids of the
      power-spectrum tables just installed (log10 of k in h/Mpc); the
      interface state itself is the main result.
    """
    if non_linear_emul is None:
        non_linear_emul = _CONFIG["non_linear_emul"]
    if CLAccuracyBoost is None:
        CLAccuracyBoost = _CONFIG["accuracyboost"]
    if CLIntegrationAccuracy is None:
        CLIntegrationAccuracy = _CONFIG["integration_accuracy"]
    binning = (_DATASET["ntheta"] if ntheta is None else ntheta,
               (_DATASET["theta_min_arcmin"] if theta_min_arcmin is None
                else theta_min_arcmin),
               (_DATASET["theta_max_arcmin"] if theta_max_arcmin is None
                else theta_max_arcmin))
    return _set_state(
        omegam,
        omegab,
        H0,
        ns,
        As_1e9,
        w,
        w0pwa,
        mnu,
        AccuracyBoost,
        kmax,
        k_per_logint,
        CAMBAccuracyBoost,
        CLAccuracyBoost,
        CLIntegrationAccuracy,
        non_linear_emul,
        binning=binning,
        sup=sup,
        **nuisance,
    )


# ----------------------------------------------------------------------
# Cluster observables (real space and counts)
# ----------------------------------------------------------------------
def N_cluster(**kwargs):
    """Expected cluster counts per richness and redshift bin (eq 16).

    Arguments:
      kwargs = cosmology, accuracy and nuisance arguments of _state.

    Returns:
      2D array (n_richness, n_cluster_z): the counts in the survey
      area of the dataset.
    """
    _state(**kwargs)
    return np.array(ci.N_cluster_tomo())


def gamma_t_cluster(**kwargs):
    """Cluster tangential shear gamma_t on the theta grid.

    This is gamma_t BEFORE the Y transform, the selection bias and the
    shear calibration, which the likelihood applies on the data vector
    (sigma_cluster returns that form).

    Arguments:
      kwargs = binning, cosmology, accuracy and nuisance arguments of _state.

    Returns:
      (theta, gammat): theta in arcmin, gammat a 4D array
      (n_theta, n_richness, n_cluster_z, n_source).
    """
    _state(**kwargs)
    return (np.array(ci.get_binning_real_space()),
            np.array(ci.w_gammat_cluster_tomo()))


def sigma_cluster(**kwargs):
    """Cluster lensing as the data vector holds it, without the mask.

    Sigma = T gamma_t (the Y transform of eq 15; gamma_t itself when
    cluster_ytransform = 0), times the selection bias of eq (23) and
    the shear calibration (1 + m). With the Y transform the last
    angular bin is identically zero (the likelihood masks it), and the
    transform needs at least five angular bins.

    Arguments:
      kwargs = binning, cosmology, accuracy and nuisance arguments of _state.

    Returns:
      (theta, sigma): theta in arcmin, sigma a 4D array
      (n_theta, n_richness, n_cluster_z, n_source).
    """
    _state(**kwargs)
    return (np.array(ci.get_binning_real_space()),
            np.array(ci.w_sigma_cluster_tomo()))


def w_cc(
    selection_bias=False,  # True multiplies by B(theta)^2 (selection bias)
    limber=None,           # None = configured; 1 = Limber, 0 = non-Limber + RSD
    **kwargs,              # binning, cosmology, accuracy, nuisance args of _state
):
    """Cluster-cluster angular correlation w_cc on the theta grid.

    Arguments:
      selection_bias = True multiplies by B(theta)^2, the selection bias of eq
                       (23) as the data vector carries it (one factor per
                       cluster leg); False returns the model before it.
      limber         = None uses the configured cluster_adopt_limber_cc (the
                       likelihood's choice); 1 forces Limber at every
                       multipole, 0 non-Limber with redshift-space distortions
                       below l = 150.
      kwargs         = binning, cosmology, accuracy and nuisance arguments of
                       _state.

    Returns:
      (theta, wcc): theta in arcmin, wcc a 4D array (n_theta,
      n_richness, n_richness, n_cluster_z), symmetric in the two
      richness bins.
    """
    _state(**kwargs)
    if limber is None:
        limber = _CONFIG["cluster_adopt_limber_cc"]
    wcc = np.array(ci.w_cc_tomo(limber=int(limber)))
    if selection_bias:
        # B is (cluster z bin, theta): move theta to the front and
        # let it broadcast over the two richness axes
        B = np.array(ci.get_cluster_selection_factor())
        wcc = wcc * (B.T ** 2)[:, None, None, :]
    return (np.array(ci.get_binning_real_space()), wcc)


def w_cg(
    selection_bias=False,  # True multiplies by B(theta) (selection bias)
    limber=None,           # None = configured; 1 = Limber, 0 = non-Limber + RSD
    **kwargs,              # binning, cosmology, accuracy, nuisance args of _state
):
    """Cluster x galaxy angular correlation w_cg on the theta grid.

    Arguments:
      selection_bias = True multiplies by B(theta), the selection bias of eq
                       (23) as the data vector carries it; False returns the
                       model before it.
      limber         = None uses the configured cluster_adopt_limber_cg (the
                       likelihood's choice); 1 forces Limber at every
                       multipole, 0 non-Limber with redshift-space distortions
                       below l = 150.
      kwargs         = binning, cosmology, accuracy and nuisance arguments of
                       _state.

    Returns:
      (theta, wcg): theta in arcmin, wcg a 4D array (n_theta,
      n_richness, n_cluster_z, n_lens); only the pairs of the
      dataset's cg_lens_bins are filled (ci.get_cg_redshift_bins
      lists them), the others are zero.
    """
    _state(**kwargs)
    if limber is None:
        limber = _CONFIG["cluster_adopt_limber_cg"]
    wcg = np.array(ci.w_cg_tomo(limber=int(limber)))
    if selection_bias:
        B = np.array(ci.get_cluster_selection_factor())
        # B.T is (theta, cluster z bin); the None axes let it broadcast over
        # the richness axis (1) and the lens axis (3) of wcg
        wcg = wcg * B.T[:, None, :, None]
    return (np.array(ci.get_binning_real_space()), wcg)


# ----------------------------------------------------------------------
# Cluster observables (Fourier space, Limber)
# ----------------------------------------------------------------------
def C_cs_tomo_limber(
    ell,       # 1D array of multipoles
    **kwargs,  # cosmology, accuracy and nuisance arguments of _state
):
    """Cluster-lensing spectra C_cs at multipoles ell (exact Limber).

    Arguments:
      ell    = 1D float array of multipoles.
      kwargs = cosmology, accuracy and nuisance arguments of _state.

    Returns:
      4D array (n_ell, n_richness, n_cluster_z, n_source).
    """
    _state(**kwargs)
    return np.array(ci.C_cs_tomo_limber(l=_vector(ell)))


def C_cc_tomo_limber(
    ell,       # 1D array of multipoles
    **kwargs,  # cosmology, accuracy and nuisance arguments of _state
):
    """Cluster-clustering spectra C_cc at multipoles ell (exact Limber).

    Arguments:
      ell    = 1D float array of multipoles.
      kwargs = cosmology, accuracy and nuisance arguments of _state.

    Returns:
      4D array (n_ell, n_richness, n_richness, n_cluster_z).
    """
    _state(**kwargs)
    return np.array(ci.C_cc_tomo_limber(l=_vector(ell)))


def C_cg_tomo_limber(
    ell,       # 1D array of multipoles
    **kwargs,  # cosmology, accuracy and nuisance arguments of _state
):
    """Cluster x galaxy spectra C_cg at multipoles ell (exact Limber).

    Arguments:
      ell    = 1D float array of multipoles.
      kwargs = cosmology, accuracy and nuisance arguments of _state.

    Returns:
      4D array (n_ell, n_richness, n_cluster_z, n_lens); pairs outside
      the dataset's cg_lens_bins are zero.
    """
    _state(**kwargs)
    return np.array(ci.C_cg_tomo_limber(l=_vector(ell)))


# ----------------------------------------------------------------------
# Galaxy observables: the 3x2pt blocks of 6x2pt + N (real space)
# ----------------------------------------------------------------------
# The same state, read through the galaxy functions of the interface.
# The return layouts are those of the galaxy plotting functions
# (cnu.plot_xi, cnu.plot_gammat_tomo_limber, cnu.plot_wtheta_tomo).
def xi(**kwargs):
    """Real-space shear correlations xi_plus/minus on the theta grid.

    Arguments:
      kwargs = binning, cosmology, accuracy and nuisance arguments of _state.

    Returns:
      (theta, xi_plus, xi_minus): theta in arcmin, the xi 3D arrays
      (n_theta, n_source, n_source).
    """
    _state(**kwargs)
    (xip, xim) = ci.xi_pm_tomo()
    return (np.array(ci.get_binning_real_space()),
            np.array(xip), np.array(xim))


def gamma_t(**kwargs):
    """Galaxy-galaxy lensing gamma_t on the theta grid.

    Arguments:
      kwargs = binning, cosmology, accuracy and nuisance arguments of _state.

    Returns:
      (theta, gammat): theta in arcmin, gammat a 3D array
      (n_theta, n_lens, n_source).
    """
    _state(**kwargs)
    return (np.array(ci.get_binning_real_space()),
            np.array(ci.w_gammat_tomo()))


def w_theta(**kwargs):
    """Galaxy clustering w(theta) on the theta grid.

    Arguments:
      kwargs = binning, cosmology, accuracy and nuisance arguments of _state.

    Returns:
      (theta, wtheta): theta in arcmin, wtheta a 3D array
      (n_theta, n_lens, n_lens); the auto-correlations are on the
      diagonal.
    """
    _state(**kwargs)
    return (np.array(ci.get_binning_real_space()),
            np.array(ci.w_gg_tomo()))


# ----------------------------------------------------------------------
# Halo-model ingredients and radial kernels
# ----------------------------------------------------------------------
# These take redshifts, masses in Msun/h and wavenumbers in h/Mpc and
# return number densities in (h/Mpc)^3 and power spectra in (Mpc/h)^3;
# the compiled functions work with the scale factor and with c/H0 as
# the unit of length (COVERH0 converts).
def prob_richness_bin_given_m(
    M,         # 1D array of halo masses M200m [Msun/h]
    z,         # 1D array of redshifts
    **kwargs,  # arguments of _state (only MOR matters)
):
    """P(richness bin | M, z) of the mass-observable relation.

    Arguments:
      M      = 1D array of halo masses in Msun/h (M200m).
      z      = 1D array of redshifts.
      kwargs = cosmology, accuracy and nuisance arguments of _state (only MOR
               matters: the relation needs no cosmology).

    Returns:
      3D array (n_M, n_z, n_richness): the probability that a halo of
      mass M at redshift z has observed richness in each bin.
    """
    _state(**kwargs)
    return np.array(ci.prob_richness_bin_given_m(lnM=np.log(_vector(M)), z=_vector(z)))


def ncl_richness(
    z,         # 1D array of redshifts
    **kwargs,  # cosmology, accuracy and nuisance arguments of _state
):
    """Comoving number density of the clusters of each richness bin.

    Arguments:
      z      = 1D array of redshifts.
      kwargs = cosmology, accuracy and nuisance arguments of _state.

    Returns:
      2D array (n_z, n_richness) in (h/Mpc)^3; 0 outside the redshift
      range of the cluster bins (the tables cover their support).
    """
    _state(**kwargs)
    a = 1.0/(1.0 + _vector(z))
    return np.array(ci.ncl_richness(a=a))/COVERH0**3


def bcl_richness(
    z,         # 1D array of redshifts
    **kwargs,  # cosmology, accuracy and nuisance arguments of _state
):
    """Richness-weighted linear bias of each richness bin (eq 21).

    Arguments:
      z      = 1D array of redshifts.
      kwargs = cosmology, accuracy and nuisance arguments of _state.

    Returns:
      2D array (n_z, n_richness); 0 outside the redshift range of the
      cluster bins.
    """
    _state(**kwargs)
    a = 1.0/(1.0 + _vector(z))
    return np.array(ci.bcl_richness(a=a))


def pcm_1h_richness(
    k,         # 1D array of wavenumbers [h/Mpc]
    z,         # 1D array of redshifts
    **kwargs,  # cosmology, accuracy and nuisance arguments of _state
):
    """One-halo cluster-matter power spectrum of each richness bin.

    Arguments:
      k      = 1D array of wavenumbers in h/Mpc.
      z      = 1D array of redshifts.
      kwargs = cosmology, accuracy and nuisance arguments of _state.

    Returns:
      3D array (n_k, n_z, n_richness) in (Mpc/h)^3; 0 outside the
      redshift range of the cluster bins.
    """
    _state(**kwargs)
    a = 1.0/(1.0 + _vector(z))
    k_code = _vector(k)*COVERH0
    return np.array(ci.pcm_1h_richness(k=k_code, a=a))*COVERH0**3


def phi_cluster(z):
    """Selection kernels <phi_i|z> of the cluster redshift bins.

    The probability that a cluster at true redshift z lands in each
    z_lambda bin: the table of the dataset's nz_cluster_file, no
    cosmology (only init_cosmolike is needed).

    Arguments:
      z = 1D array of true redshifts.

    Returns:
      2D array (n_z, n_cluster_z).
    """
    return np.array(ci.phi_cluster(z=_vector(z)))


def nz_cluster(
    z,         # 1D array of redshifts
    **kwargs,  # cosmology, accuracy and nuisance arguments of _state
):
    """Normalized true-redshift distribution of the cluster bins.

    n(z) ~ dV/dz <phi_i|z> (times n_richness(z) for the
    abundance-weighted kernel), per unit z.

    Arguments:
      z      = 1D array of redshifts.
      kwargs = cosmology, accuracy and nuisance arguments of _state.

    Returns:
      3D array (n_z, n_cluster_z, n_richness); the same for every
      richness bin with the volume kernel (cluster_kernel_mode = 0).
    """
    _state(**kwargs)
    return np.array(ci.nz_cluster(z=_vector(z)))


def W_cluster(
    z,         # 1D array of redshifts, z > 0
    **kwargs,  # cosmology, accuracy and nuisance arguments of _state
):
    """Radial kernels of the cluster bins at redshifts z > 0.

    Arguments:
      z      = 1D array of redshifts, z > 0.
      kwargs = cosmology, accuracy and nuisance arguments of _state.

    Returns:
      (W, W_mag, g): three 3D arrays (n_z, n_cluster_z, n_richness).
      W is the density kernel n(z) H/H0 per unit comoving distance
      (in c/H0), W_mag the magnification kernel 1.5 Omega_m f_K/a g
      (without the coefficient C_c), g the lensing efficiency of the
      cluster distribution.
    """
    _state(**kwargs)
    a = 1.0/(1.0 + _vector(z))
    return (np.array(ci.W_cluster(a=a)),
            np.array(ci.W_mag_cluster(a=a)),
            np.array(ci.g_cluster(a=a)))


# ----------------------------------------------------------------------
# Data vector and chi2
# ----------------------------------------------------------------------
def get_datavector(**kwargs):
    """Masked joint theory vector (masked entries are zero).

    Requires init_cosmolike(with_data=True). The layout is ss, gs, gg,
    cg, N, cc, cs (ci.compute_data_vector_cluster_sizes and _starts
    give the blocks); the binning is always the dataset's, the one of
    the mask.

    Arguments:
      kwargs = cosmology, accuracy and nuisance arguments of _state (binning
               arguments are not accepted).

    Returns:
      1D numpy array, the full data-vector length.
    """
    for name in ("ntheta", "theta_min_arcmin", "theta_max_arcmin"):
        if name in kwargs:
            raise TypeError(
                f"get_datavector() does not take '{name}': the data "
                "vector uses the binning of the dataset",
            )
    _state(**kwargs)
    return np.array(ci.compute_data_vector_cluster_masked())


def get_fisher_datavector(
    param,              # shape (2,) array [10^9 A_s, Omega_m], positive
    AccuracyBoost=1.0,  # accuracy multiplier, applied once (docstring)
):
    """Return a joint vector for a two-parameter conditional Fisher example.

    Only the primordial amplitude and matter density vary. All remaining
    cosmology, galaxy nuisances, mass-richness parameters and selection
    parameters stay at this module's fiducial values. Consequently a Fisher
    matrix built from this function is conditional on those fixed values;
    it is not a marginalized cluster-survey forecast.

    Arguments:
      param         = shape (2,) array [10^9 A_s, Omega_m], both finite and
                      positive.
      AccuracyBoost = overall multiplier passed once to get_datavector, which
                      splits it between CosmoLike and CAMB. The CosmoLike table
                      boost is B = _CONFIG["accuracyboost"]*AccuracyBoost. The
                      integration level rises by |3 (B - 1)| above
                      _CONFIG["integration_accuracy"] (never below 0, truncated
                      to an integer), and the C_ell table reaches
                      _CONFIG["lmax"] + 20000 (B - 1). CAMB gets a third of the
                      excess: its boost is 1 + (AccuracyBoost - 1)/3. Example:
                      AccuracyBoost = 2 with the yaml boost 1 and level 1 gives
                      B = 2, level 4, lmax + 20000, and CAMB boost 4/3.

    Returns:
      1D float64 masked joint vector in the currently initialized probe layout.

    Side effects:
      Replaces cosmology and nuisance state. Disables the galaxy non-Limber
      early exits during the read and restores their configured bases even
      on error. The cluster projections follow the gg tolerance, so the
      same derivative setting disables their early exits.

    Raises:
      ValueError before state changes for a nonfinite, nonpositive or
      incorrectly shaped parameter vector.
    """
    param = np.asarray(param, dtype=float)
    if param.shape != (2,) or not np.all(np.isfinite(param)):
        raise ValueError(
            "param must contain two finite values [10^9 A_s, Omega_m]; "
            "supply the conditional Fisher parameter vector",
        )
    if np.any(0.0 >= param):
        raise ValueError(
            "10^9 A_s and Omega_m must be positive; choose a physical "
            "conditional Fisher point",
        )
    with nonlimber_derivative_mode(
        interface=ci,
        production_gg=_CONFIG["nonlimber_tolerance_gg"],
        production_gs=_CONFIG["nonlimber_tolerance_gs"],
        production_ss=_CONFIG["nonlimber_tolerance_ss"],
    ):
        return get_datavector(
            As_1e9=float(param[0]),
            omegam=float(param[1]),
            AccuracyBoost=AccuracyBoost,
        )


def get_chi2(**kwargs):
    """chi2 of the masked theory vector against the loaded data.

    Requires init_cosmolike(with_data=True). The synthetic data vector
    is the likelihood's model at the module fiducial, so chi2 is small
    there (not zero: this module's CAMB run is not the cobaya one).
    chi2 = (m - d)^T C^-1 (m - d) over the entries the mask keeps.

    Arguments:
      kwargs = cosmology, accuracy and nuisance arguments of _state, as for
               get_datavector (binning arguments are not accepted).

    Returns:
      float chi2.
    """
    return ci.compute_chi2_cluster(get_datavector(**kwargs))


def cluster_blocks(vector):
    """The cluster blocks of a joint vector as bin-indexed arrays.

    The joint vector is flat (ss, gs, gg, cg, N, cc, cs); this puts
    its four cluster blocks back into the array layouts of the
    observable wrappers, so a data vector, its errors or a masked
    theory vector can be compared with N_cluster, sigma_cluster, w_cc
    and w_cg bin by bin. Requires init_cosmolike (the pair lists and
    the block positions come from the interface).

    Arguments:
      vector = 1D array of the full data-vector length (the layout of
               get_datavector).

    Returns:
      dict of arrays:
        "N"  (n_richness, n_cluster_z),
        "cs" (n_theta, n_richness, n_cluster_z, n_source),
        "cc" (n_theta, n_richness, n_richness, n_cluster_z), filled
             symmetrically in the two richness bins,
        "cg" (n_theta, n_richness, n_cluster_z, n_lens).
      Bin combinations the data vector does not hold are NaN.
    """
    vector = np.asarray(vector, dtype=np.float64)
    sizes = np.array(ci.compute_data_vector_cluster_sizes()).astype(int)
    starts = np.array(ci.compute_data_vector_cluster_starts()).astype(int)
    # block order of the joint vector: ss, gs, gg, cg, N, cc, cs. The dict
    # comprehension maps each block name (enumerate gives its index i) to
    # the slice of vector that starts at starts[i] and holds sizes[i] entries.
    block = {name: vector[starts[i]:starts[i] + sizes[i]]
             for i, name in enumerate(("ss", "gs", "gg", "cg", "N", "cc", "cs"))}

    ntheta = _DATASET["ntheta"]
    nrichness = len(_DATASET["richness_edges"]) - 1
    ncluster = _DATASET["cluster_ntomo"]
    nsource = _DATASET["source_ntomo"]
    nlens = _DATASET["lens_ntomo"]
    # row n of each list is one pair of the block, in block order
    cs_pairs = np.array(ci.get_cs_redshift_bins()).astype(int)
    cc_pairs = np.array(ci.get_cc_richness_bins()).astype(int)
    cg_pairs = np.array(ci.get_cg_redshift_bins()).astype(int)

    # N block: [cluster z bin][richness bin]
    N = block["N"].reshape(ncluster, nrichness).T.copy()

    # cs block: [(cluster z, source) pair][richness bin][theta]
    cs = np.full((ntheta, nrichness, ncluster, nsource), np.nan)
    rows = block["cs"].reshape(
        len(cs_pairs),
        nrichness,
        ntheta,
    )
    # n counts the pairs; (ni, ns_) = (cluster z bin, source bin) of pair n;
    # rows[n].T turns [richness][theta] into [theta][richness]
    for n, (ni, ns_) in enumerate(cs_pairs):
        cs[:, :, ni, ns_] = rows[n].T

    # cc block: [cluster z bin][richness pair (nl1 <= nl2)][theta]
    cc = np.full((ntheta, nrichness, nrichness, ncluster), np.nan)
    rows = block["cc"].reshape(
        ncluster,
        len(cc_pairs),
        ntheta,
    )
    for n, (nl1, nl2) in enumerate(cc_pairs):
        cc[:, nl1, nl2, :] = rows[:, n, :].T
        cc[:, nl2, nl1, :] = rows[:, n, :].T

    # cg block: [(cluster z, lens) pair][richness bin][theta]
    cg = np.full((ntheta, nrichness, ncluster, nlens), np.nan)
    rows = block["cg"].reshape(
        len(cg_pairs),
        nrichness,
        ntheta,
    )
    for n, (ni, ng) in enumerate(cg_pairs):
        cg[:, :, ni, ng] = rows[n].T

    return {"N": N, "cs": cs, "cc": cc, "cg": cg}


def data_cluster_blocks():
    """The cluster data and their 1-sigma errors, bin by bin.

    Requires init_cosmolike(with_data=True). The errors are the square
    roots of the covariance diagonal. Entries the mask removes (the
    scale cuts) are NaN in both, which is how the plotting functions
    of plot_datavectors_cluster skip them.

    Returns:
      (data, error): two dicts in the layout of cluster_blocks.
    """
    mask = np.array(ci.get_mask_cluster()).astype(bool)
    data = np.array(ci.get_dv_masked_cluster(), dtype=np.float64)
    error = np.sqrt(np.diag(np.array(ci.get_cov_masked_cluster())))
    data[~mask] = np.nan
    error[~mask] = np.nan
    return cluster_blocks(data), cluster_blocks(error)


# ----------------------------------------------------------------------
# Baryonic feedback via the bfmt theory block
# ----------------------------------------------------------------------
def get_baryon_suppression(
    theory_options,  # bfmt options dict, e.g. {"baryon_model": 2}
    point,           # {name: value} of the feedback parameters
    z_grid,          # redshifts of the evaluation grid
    log10k_grid,     # log10 of the wavenumbers, k in [1/Mpc]
):
    """Return the suppression S(k, z) of the bfmt theory block on a grid.

    S = P(k) with baryonic feedback / P(k) without it. Builds a minimal
    Cobaya model (CAMB + bfmt + the likelihood "one", which returns
    ln L = 0 and only makes the model complete), requests the
    baryon_suppression product at the given grid (k in 1/Mpc, as the
    Cosmolike likelihoods send it; the block converts to h/Mpc
    internally), evaluates it at this module's fiducial cosmology, and
    returns {z: S array over k}.

    Arguments:
      theory_options = bfmt options dict, e.g. {"baryon_model": 2}.
      point          = {parameter name: value} for the method's feedback
                       parameters, fixed in the model.
      z_grid         = redshifts of the evaluation grid.
      log10k_grid    = log10 of the wavenumbers, read as k in 1/Mpc.

    Returns:
      {z: 1D S array over k}, one entry per z_grid value.
    """
    from cobaya.model import get_model
    # Cobaya model description: CAMB at this module's fiducial
    # cosmology (tau = 0.0543, a Planck 2018 value, only completes
    # CAMB's input; omch2 subtracts the massive-neutrino density),
    # bfmt with the caller's options and feedback parameters, and
    # debug = 50 (logging.CRITICAL: only critical messages print)
    info = {
        "likelihood": {"one": None},
        "theory": {
            # no "path" for camb: the session already imported it,
            # and cobaya accepts the loaded module as is
            "camb": {"extra_args": {"halofit_version": "mead2020",
                                    "dark_energy_model": "ppf",
                                    "num_massive_neutrinos": 1,
                                    "nnu": 3.046,
                                    "standard_neutrino_neff": 3.046}},
            "bfmt": dict(
                {"python_path": os.environ["ROOTDIR"]
                 + "/external_modules/code/baryon_suppression"},
                **theory_options,
            ),
        },
        "params": dict(
            {
 "As": {"value": As_1e9*1e-9},
 "ns": ns, "H0": H0, "mnu": mnu, "tau": 0.0543,
 "w": w,
 "ombh2": omegab*(H0/100)**2,
 "omch2": (omegam-omegab)*(H0/100)**2
          - (mnu*(3.046/3)**0.75)/94.0708,
 "omegam": {"derived": True, "latex": r"\Omega_m"},
},
            **point,
        ),
        "debug": 50,
    }
    model = get_model(info)
    model.add_requirements(
        {"baryon_suppression": {
"z": z_grid, "k": np.power(10.0, log10k_grid)}},
    )
    # every parameter is fixed, so the point to evaluate is the empty
    # dictionary; the call runs CAMB and bfmt once
    model.logposterior({})
    return model.provider.get_baryon_suppression()


def compute_probes(sup=None):
    """Compute every block, the data vector and its chi2 at the fiducial point.

    The bfmt section of EXAMPLE_EVALUATE2 calls it once without
    baryonic feedback and once per feedback method. One call sets the
    complete interface state through _state, as every wrapper of this
    module does: CAMB at the module fiducial, the accuracy and the
    angular binning of the dataset, set_cosmology, every nuisance
    setter at its fiducial value (the mass-richness relation and the
    selection bias included) and reset_bary_struct, with S(k, z) folded
    into the nonlinear power when sup is given, the way the likelihood
    folds it. It then reads every block from that one state, in the
    layouts of the observable wrappers (N_cluster, sigma_cluster,
    gamma_t_cluster, w_cc and w_cg with selection_bias = True, xi,
    gamma_t, w_theta), so the call without sup gives the reference
    model of the notebook. Requires init_cosmolike(with_data=True); dv
    and chi2 cover the blocks of its CLprobe.

    S multiplies the nonlinear matter power only. The galaxy blocks,
    w_cc, w_cg and the two-halo term of cluster lensing integrate that
    power; the counts and the one-halo term of cluster lensing come
    from the halo mass function and the NFW profile, which read the
    linear cold dark matter + baryon power, so they do not change.

    Arguments:
      sup = None for the prediction without feedback, or the {z: S array}
            dictionary of get_baryon_suppression, computed on the z_grid and
            log10k_grid that an earlier call returned.

    Returns:
      dict with (theta in arcmin)
        N              = counts, 2D array (n_richness, n_cluster_z);
        sigma          = (theta, array (n_theta, n_richness,
                         n_cluster_z, n_source)): cluster lensing as
                         the data vector holds it, Sigma = Y gamma_t
                         times the selection bias and the shear
                         calibration;
        gammat_cluster = (theta, array of the same shape): the cluster
                         tangential shear before those factors;
        wcc            = (theta, array (n_theta, n_richness,
                         n_richness, n_cluster_z)), times B(theta)^2;
        wcg            = (theta, array (n_theta, n_richness,
                         n_cluster_z, n_lens)), times B(theta);
        xi             = (theta, xi_plus, xi_minus), each (n_theta,
                         n_source, n_source);
        gammat         = (theta, array (n_theta, n_lens, n_source));
        wtheta         = (theta, array (n_theta, n_lens, n_lens));
        dv             = 1D masked joint vector (masked entries zero);
        chi2           = its chi2 against the loaded data, a float;
        z_grid         = redshift nodes of the CAMB tables;
        log10k_grid    = log10 of their wavenumbers in 1/Mpc, the unit
                         get_baryon_suppression takes; the notebook
                         feeds both grids to that function.
    """
    # one complete state; the returned grids are those of the tables
    # just installed, log10 k in h/Mpc (the unit of set_cosmology)
    (z_interp_2D, log10k_interp_2D) = _state(sup=sup)
    theta = np.array(ci.get_binning_real_space())
    N = np.array(ci.N_cluster_tomo())
    sigma = np.array(ci.w_sigma_cluster_tomo())
    gammat_cluster = np.array(ci.w_gammat_cluster_tomo())
    # B(theta), the selection bias of eq (23), shape (cluster z bin,
    # theta): the data vector carries one factor per cluster leg, so
    # w_cc takes B^2 and w_cg takes B, as the wrappers w_cc and w_cg
    # return them with selection_bias = True
    selection = np.array(ci.get_cluster_selection_factor())
    wcc_model = np.array(ci.w_cc_tomo(limber=int(_CONFIG["cluster_adopt_limber_cc"])))
    # selection.T is (theta, cluster z bin); the None axes let it
    # broadcast over the two richness axes (1 and 2) of wcc_model
    wcc = wcc_model * (selection.T ** 2)[:, None, None, :]
    wcg_model = np.array(ci.w_cg_tomo(limber=int(_CONFIG["cluster_adopt_limber_cg"])))
    # the None axes broadcast selection.T over the richness axis (1)
    # and the lens axis (3) of wcg_model
    wcg = wcg_model * selection.T[:, None, :, None]
    (xip, xim) = ci.xi_pm_tomo()
    gammat = np.array(ci.w_gammat_tomo())
    wtheta = np.array(ci.w_gg_tomo())
    dv = np.array(ci.compute_data_vector_cluster_masked())
    chi2 = ci.compute_chi2_cluster(dv)
    return {"N": N,
            "sigma": (theta, sigma),
            "gammat_cluster": (theta, gammat_cluster),
            "wcc": (theta, wcc),
            "wcg": (theta, wcg),
            "xi": (theta, np.array(xip), np.array(xim)),
            "gammat": (theta, gammat),
            "wtheta": (theta, wtheta),
            "dv": dv,
            "chi2": chi2,
            "z_grid": z_interp_2D,
            # get_baryon_suppression takes k in 1/Mpc, but the CAMB helper
            # returns this grid in h/Mpc: convert here, at the one place
            # that links the two, so S(k) is evaluated at the physical k.
            "log10k_grid": log10k_interp_2D + np.log10(H0/100.0)}
