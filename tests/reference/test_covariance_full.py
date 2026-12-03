"""Tests of the joint-vector Gaussian covariance (ref_covariance_full.py).

Run from Cocoa/ (cocoa environment, start_cocoa.sh sourced):

    python -m pytest ./projects/des_cluster/tests/reference/test_covariance_full.py -s

One reference model (CAMB, halo model and the spectra of every field
pair at the Table I fiducial, with the settings of
scripts/make_synthetic_data.py: Limber, plus the non-Limber correction
with redshift-space distortions of C_gg, C_cc and C_cg below l = 150 when
the likelihood yaml computes them that way) and one set of band matrices
are shared by the module (about 8 minutes in all). The layout test builds the des_cluster
likelihood through cobaya in a subprocess (no evaluation).

  test_xi_kernels_vs_wigner        G+/- against quadrature of Wigner d^l_{2,+/-2}
  test_layout_*                    joint layout = compiled code (sizes,
                                   starts, pair maps) and = the likelihood mask
  test_symmetry                    the unsymmetrized assembly is symmetric
  test_positive_definite_on_masks  in-memory matrix and data/des_cluster_y6_cov.npy
  test_reduction_to_ref_covariance cluster-only blocks = ref_covariance.py
  test_bruteforce_*                single elements against direct l sums
  test_selection_modes             none / jacobian / signal relations

The covariance under test (ref_covariance_full.FullGaussianCovariance) is
the Gaussian covariance of the joint vector ss, gs, gg, cg, N, cc, cs:
for two angular statistics, Cov = sum_l K_i(l) K_j(l) [products of
spectra plus noise]/((2l+1) f_sky), with K the bin-averaged projection
kernels and f_sky the observed sky fraction. Band matrices hold those
l sums once for every pair of kernels. The counts block is Poisson plus
sample variance, with zero covariance between counts and two-point
entries. Functions marked @pytest.fixture build the shared objects
once per module; a test receives them by naming them as
arguments.
"""

import json
import os
import subprocess
import sys

# OpenMP gets the worker team: 3 threads unless the user set
# OMP_NUM_THREADS (setdefault keeps an existing value). The BLAS
# libraries always get one thread, as in the production covariance
# calculation, so OpenMP is the only parallelism. Both settings must come
# before NumPy is imported, because its BLAS reads them when it loads.
os.environ.setdefault("OMP_NUM_THREADS", "3")
for _var in (
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_var] = "1"

import numpy as np                                                    # noqa: E402
import pytest
from scipy.interpolate import CubicSpline
from scipy.special import eval_jacobi, gammaln, roots_legendre

HERE = os.path.dirname(os.path.abspath(__file__))
PRJ = os.path.dirname(os.path.dirname(HERE))
SCRIPTS = os.path.join(PRJ, "scripts")
DATA = os.path.join(PRJ, "data")
for p in (HERE, SCRIPTS):
    if p not in sys.path:
        sys.path.insert(0, p)

import make_synthetic_data as msd                                    # noqa: E402
from reference_cluster import ClusterReference                       # noqa: E402
from ref_covariance import GaussianCovariance, cc_pairs, counts_covariance  # noqa: E402
from ref_covariance_full import (FullGaussianCovariance, band_matrices,  # noqa: E402
                                 full_covariance, joint_layout, kernels,
                                 xi_pm_kernels)
from ref_projection import theta_edges                                # noqa: E402

# Tolerances: the reduction test compares the same sums assembled two ways
# (rounding only); the brute-force tests repeat one element's sum directly
# with the same interpolation; the xi kernels come from a recursion and are
# compared with an independent quadrature of Wigner d functions.
TOL_REDUCTION = 1e-12     # |delta C_ij| / sqrt(C_ii C_jj)
TOL_BRUTE = 1e-10         # element vs direct l sum (same interpolation)
TOL_XI_KERNEL = 2e-9      # |delta G_l| / max_l |G_l| per theta bin


# ----------------------------------------------------------------------
# fixtures
# ----------------------------------------------------------------------
@pytest.fixture(scope="module")
def setup():
    """The shared reference model, band matrices and counts covariance.

    The reference uses the settings of scripts/make_synthetic_data.py
    (every lens bin, as the covariance of CL+3x2pt needs) at the Table I
    fiducial; one CAMB run and one set of band matrices serve the module.

    Returns:
      dict(ds = the dataset entries, settings, ref = the ClusterReference
      with its spectra, M = the band matrices, cN = the counts covariance,
      info = its intermediate quantities).
    """
    ds = msd.load_dataset()
    lik = msd.load_yaml(os.path.join(
        PRJ,
        "likelihood",
        "combo_6x2pt_N.yaml",
    ))
    settings = msd.reference_settings(ds, lik)
    ref = ClusterReference(None, settings)
    ref.spectra()
    M = band_matrices(
        ref.spectra()["ells"],
        ref.edges,
        settings["lmax"],
    )
    cN, info = counts_covariance(ref)
    return dict(
        ds=ds,
        settings=settings,
        ref=ref,
        M=M,
        cN=cN,
        info=info,
    )


def make_fc(
    setup,  # reference model, band matrices and count covariance
    mode="signal",  # selection_mode: "signal", "jacobian" or "none"
    selection="ref",  # reference selection factor or a supplied array
    noise="exact",  # noise summation mode, exact or lsum
    spectra=None,  # None (the reference spectra) or a replacement dict
):
    """Build a FullGaussianCovariance from the shared reference.

    Arguments:
      setup     = the module fixture.
      mode      = selection_mode: "signal", "jacobian" or "none".
      selection = "ref" (the reference's selection factor B) or an array
                  B (nzc, ntheta).
      noise     = "exact" (noise x noise summed to l = infinity) or
                  "lsum" (the LMAX-truncated sum).
      spectra   = None (the reference spectra) or a replacement dict.

    Returns:
      the FullGaussianCovariance object (nothing assembled yet).
    """
    ref, s = setup["ref"], setup["settings"]
    B = ref.selection() if isinstance(selection, str) else selection
    return FullGaussianCovariance(
        ref.spectra() if spectra is None else spectra,
        ref.counts(),
        ref.cluster.Omega_s,
        ref.edges,
        ref.T,
        s["lmax"],
        selection=B,
        shear_m=ref.params["shear_m"],
        n_lens_arcmin2=ref.settings["n_lens_arcmin2"],
        n_src_arcmin2=ref.settings["n_src_arcmin2"],
        sigma_e=ref.settings["sigma_e"],
        cg_lens_bins=setup["ds"]["cg_lens_bins"],
        selection_mode=mode,
        counts_cov=setup["cN"],
        noise=noise,
    )


@pytest.fixture(scope="module")
def cov_signal(setup):
    """(object, full matrix) of the default "signal" selection mode.

    Arguments:
      setup = the module fixture.
    """
    fc = make_fc(setup, "signal")
    return fc, fc.full(setup["M"])


@pytest.fixture(scope="module")
def cov_none(setup):
    """(object, full matrix) without any data-vector factor ("none" mode).

    Arguments:
      setup = the module fixture.
    """
    fc = make_fc(setup, "none")
    return fc, fc.full(setup["M"])


def scaled(C):
    """Return sqrt(|C_ii| |C_jj|), the scale that turns C_ij into a correlation.

    Differences divided by it are relative to the standard deviations of
    the two entries, so blocks with very different units compare fairly.

    Arguments:
      C = square matrix.

    Returns:
      the outer product of sqrt(|diag(C)|) with itself.
    """
    d = np.sqrt(np.abs(np.diag(C)))
    return np.outer(d, d)


def effective_mask(
    path,  # mask file ("index value" lines)
    lay,  # joint layout describing the observable of each row
):
    """Read a mask file and drop the last angular bin of every cs row.

    That bin of the Y statistic is zero by construction (zero variance),
    so the likelihood drops it whatever the mask file says.

    Arguments:
      path = mask file ("index value" lines).
      lay  = the joint layout (ref_covariance_full.joint_layout).

    Returns:
      boolean array over the joint vector.
    """
    m = 0.5 < np.loadtxt(path)[:, 1]
    return msd.effective_mask(m, lay)


def obs_index(
    lay,  # the joint layout
    block,  # block name, e.g. "cs"
    label,  # observable row label within the block
):
    """Return the position in lay["obs"] of the row with this block and label.

    Arguments:
      lay   = the joint layout.
      block = block name, e.g. "cs".
      label = the row label of that block, e.g. (cluster bin, source bin,
              richness bin) for cs.

    Raises:
      KeyError when no row matches.
    """
    for o, ob in enumerate(lay["obs"]):
        if ob[0] == block and ob[3] == label:
            return o
    raise KeyError((block, label))


def spline_sum(
    ells,  # multipole nodes of the spectra
    nodes,  # the function of l on those nodes, splined in ln l
    Ki,  # first multipole kernel row
    Kj,  # second multipole kernel row
    lmax,  # upper end (exclusive) of the sum
):
    """sum_{l=1}^{lmax-1} K_i(l) K_j(l) spline(nodes)(l)/(2l+1), directly.

    Arguments:
      ells   = multipole nodes of the spectra.
      nodes  = the function of l on those nodes, splined in ln l.
      Ki, Kj = kernel rows over l = 0 ... lmax - 1.
      lmax   = upper end (exclusive) of the sum.

    Returns:
      a float.
    """
    l = np.arange(
        1,
        lmax,
        dtype=float,
    )
    g = CubicSpline(np.log(ells), nodes)(np.log(l))
    return float(np.sum(Ki[1:] * Kj[1:] * g / (2.0 * l + 1.0)))


# ----------------------------------------------------------------------
# kernels
# ----------------------------------------------------------------------
def test_xi_kernels_vs_wigner():
    """G+/-_i(l) = (2l+1)/(4 pi) (l+2)!/(l-2)!/[l(l+1)]^2 <d^l_{2,+/-2}>_bin,
    d^l_{22} = ((1+x)/2)^2 P^{(0,4)}_{l-2}(x), d^l_{2,-2} = ((1-x)/2)^2
    P^{(4,0)}_{l-2}(x) (Jacobi), bin average by Gauss-Legendre in x.

    The kernels of xi_+ and xi_- are computed by a recursion; this checks
    them at 4 angular bins and multipoles from 2 to LMAX - 1 against an
    independent 400-point average of the Wigner d functions, written with
    Jacobi polynomials, to TOL_XI_KERNEL relative to the largest kernel
    value of the bin."""
    edges = theta_edges(
        20,
        2.5,
        250.0,
    )
    lmax = 75000
    Gp, Gm = xi_pm_kernels(edges, lmax)
    xg, wg = roots_legendre(400)
    xe = np.cos(edges)
    worst = 0.0
    for i in (
        0,
        5,
        10,
        19,
    ):
        a, b = xe[i + 1], xe[i]
        x = 0.5 * (b - a) * xg + 0.5 * (b + a)
        w = 0.5 * (b - a) * wg
        for l in (
            2,
            3,
            5,
            10,
            30,
            100,
            300,
            1000,
            3000,
            10000,
            30000,
            lmax - 1,
        ):
            fac = ((2 * l + 1) / (4 * np.pi) * np.exp(gammaln(l + 3) - gammaln(l - 1))
                   / (l * (l + 1.0)) ** 2)
            dp = ((1 + x) / 2) ** 2 * eval_jacobi(
                l - 2,
                0,
                4,
                x,
            )
            dm = ((1 - x) / 2) ** 2 * eval_jacobi(
                l - 2,
                4,
                0,
                x,
            )
            for G, d in ((Gp, dp), (Gm, dm)):
                exact = fac * np.sum(w * d) / (b - a)
                worst = max(worst, abs(G[i, l] - exact) / np.max(np.abs(G[i])))
    print(f"\nxi+/- kernels vs Wigner d: max |dG|/max|G| = {worst:.2e}")
    assert worst < TOL_XI_KERNEL


# ----------------------------------------------------------------------
# layout
# ----------------------------------------------------------------------
# Python source that the compiled_layout fixture runs with `python -c` in a
# child process: it builds the 6x2pt + N likelihood through cobaya on a
# placeholder dataset (all-ones mask, zero data vector, identity covariance)
# and prints the layout of the compiled library as one "LAYOUT_JSON" line.
# {scripts!r} is filled with the scripts folder by str.format.
LAYOUT_WORKER = r"""
import json, os, sys, tempfile
sys.path.insert(0, {scripts!r})
import make_synthetic_data as msd
import cosmolike_des_cluster_interface as ci
from cobaya.model import get_model
tmp = tempfile.mkdtemp(prefix="des_cluster_layout_")
name = msd.write_placeholder_dataset(tmp)
os.chdir(os.environ["ROOTDIR"])
model = get_model(msd.cobaya_info("6x2pt_N", tmp, name))
out = dict(sizes=list(ci.compute_data_vector_cluster_sizes()),
           starts=list(ci.compute_data_vector_cluster_starts()),
           mask=list(ci.get_mask_cluster()),
           gs=[list(map(int, x)) for x in ci.get_gs_redshift_bins()],
           cs=[list(map(int, x)) for x in ci.get_cs_redshift_bins()],
           cg=[list(map(int, x)) for x in ci.get_cg_redshift_bins()],
           cc=[list(map(int, x)) for x in ci.get_cc_richness_bins()])
print("LAYOUT_JSON " + json.dumps(out))
"""


@pytest.fixture(scope="module")
def compiled_layout():
    """The layout of the compiled library: block sizes, starts, mask, pair maps.

    Runs LAYOUT_WORKER in a fresh process (one thread), so the library's
    global state never meets the rest of the test session.

    Returns:
      dict decoded from the worker's JSON line.

    Raises:
      AssertionError with the end of the worker's output when it fails;
      the test is skipped when start_cocoa.sh was not sourced (no ROOTDIR).
    """
    if "ROOTDIR" not in os.environ:
        pytest.skip("start_cocoa.sh not sourced")
    code = LAYOUT_WORKER.format(scripts=SCRIPTS)
    r = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
        ],
        capture_output=True,
        text=True,
        env=dict(
            os.environ,
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            VECLIB_MAXIMUM_THREADS="1",
        ),
    )
    line = [x for x in r.stdout.splitlines() if x.startswith("LAYOUT_JSON ")]
    assert 0 == r.returncode and line, r.stdout[-3000:] + r.stderr[-3000:]
    return json.loads(line[0][len("LAYOUT_JSON "):])


def test_layout_sizes_starts(compiled_layout):
    """The Python joint layout equals the compiled one, entry by entry.

    Block sizes and starts must agree, the vector has 2812 entries, every
    two-point entry and count has exactly one joint index, and the all-ones
    mask, as the library applies it, keeps everything except the last
    angular bin of each cluster-lensing row.

    Arguments:
      compiled_layout = the fixture above.
    """
    ds = msd.load_dataset()
    lay = joint_layout(
        ds["cluster_ntomo"],
        len(ds["richness_edges"]) - 1,
        ds["source_ntomo"],
        ds["lens_ntomo"],
        ds["n_theta"],
        ds["cg_lens_bins"],
    )
    blocks = (
        "ss",
        "gs",
        "gg",
        "cg",
        "N",
        "cc",
        "cs",
    )
    assert compiled_layout["sizes"] == [lay["sizes"][b] for b in blocks]
    assert compiled_layout["starts"] == [lay["starts"][b] for b in blocks]
    assert 2812 == lay["ndata"]
    # every 2pt entry and every count has exactly one joint index
    allidx = np.concatenate([lay["index"].ravel(), lay["N_index"].ravel()])
    assert np.array_equal(np.sort(allidx), np.arange(lay["ndata"]))
    # the all-ones mask keeps everything but the last theta bin of each cs row
    me = msd.effective_mask(np.ones(lay["ndata"], dtype=bool), lay)
    assert np.array_equal(np.asarray(compiled_layout["mask"], dtype=bool), me)


def test_layout_pair_maps(compiled_layout):
    """The bin pairs of gs, cs, cg and cc rows come in the compiled order.

    Arguments:
      compiled_layout = the fixture above.
    """
    ds = msd.load_dataset()
    lay = joint_layout(
        ds["cluster_ntomo"],
        len(ds["richness_edges"]) - 1,
        ds["source_ntomo"],
        ds["lens_ntomo"],
        ds["n_theta"],
        ds["cg_lens_bins"],
    )
    gs = [ob[3] for ob in lay["obs"] if "gs" == ob[0]]
    assert [tuple(x) for x in compiled_layout["gs"]] == gs
    cs = [(ob[3][0], ob[3][1]) for ob in lay["obs"] if "cs" == ob[0] and 0 == ob[3][2]]
    assert [tuple(x) for x in compiled_layout["cs"]] == cs
    assert [tuple(x) for x in compiled_layout["cg"]] == lay["cg_pairs"]
    assert [tuple(x) for x in compiled_layout["cc"]] == cc_pairs(4)


def test_layout_masks_match_blocks():
    """The scale-cut masks switch whole probes off where the combos do.

    The 4x2pt + N mask keeps no entry of cosmic shear (ss) or
    galaxy-galaxy lensing (gs).
    """
    ds = msd.load_dataset()
    lay = joint_layout(
        ds["cluster_ntomo"],
        len(ds["richness_edges"]) - 1,
        ds["source_ntomo"],
        ds["lens_ntomo"],
        ds["n_theta"],
        ds["cg_lens_bins"],
    )
    m4 = np.loadtxt(os.path.join(DATA, msd.MASKS["4x2pt_N"]))[:, 1]
    for b in ("ss", "gs"):
        s = lay["starts"][b]
        assert 0 == m4[s:s + lay["sizes"][b]].sum()


# ----------------------------------------------------------------------
# matrix properties
# ----------------------------------------------------------------------
def test_symmetry(setup):
    """The assembled two-point covariance is symmetric before symmetrization.

    Cov(a, b) and Cov(b, a) are computed separately in the assembly; they
    must agree to 1e-13 in units of sqrt(C_ii C_jj), which catches a
    swapped pairing of spectra in any block.

    Arguments:
      setup = the module fixture.
    """
    fc = make_fc(setup, "signal")
    c2 = fc.twopoint(setup["M"], symmetrize=False)
    asym = np.max(np.abs(c2 - c2.T) / np.maximum(scaled(c2), 1e-300))
    print(f"\nmax |C - C^T|/sqrt(C_ii C_jj) before symmetrization: {asym:.2e}")
    assert 1e-13 > asym


def test_positive_definite_on_masks(cov_signal):
    """The covariance is positive definite under both likelihood masks.

    For the matrix assembled here and for the shipped file
    data/des_cluster_y6_cov.npy (when present), restricted to each mask
    (the last cs angular bin dropped), the smallest eigenvalue of the
    correlation matrix must be positive and the Cholesky factorization
    must succeed. The eigenvalue range and condition number are printed.

    Arguments:
      cov_signal = the fixture (object, matrix) of the signal mode.
    """
    fc, cov = cov_signal
    lay = fc.layout
    covs = {"in-memory": cov}
    path = os.path.join(DATA, msd.COV_FILE)
    if os.path.exists(path):
        covs["file"] = msd.read_covariance(path, lay["ndata"])
    for label, C in covs.items():
        for combo, mf in msd.MASKS.items():
            me = effective_mask(os.path.join(DATA, mf), lay)
            idx = np.where(me)[0]
            Cm = C[np.ix_(idx, idx)]
            corr = Cm / scaled(Cm)
            ev = np.linalg.eigvalsh(corr)
            print(
                f"\n{label} {combo}: {idx.size} points, corr eigenvalues "
                f"[{ev[0]:.3e}, {ev[-1]:.3e}], cond {ev[-1] / ev[0]:.3e}",
            )
            assert 0 < ev[0]
            np.linalg.cholesky(Cm)


def test_counts_block_and_zero_cross(
    cov_signal,  # covariance object and matrix for signal selection
    setup,  # reference model and count covariance cN
):
    """The counts block is the counts covariance, and N x 2pt is exactly zero.

    Arguments:
      cov_signal = the fixture (object, matrix) of the signal mode.
      setup      = the module fixture (its counts covariance cN).
    """
    fc, cov = cov_signal
    lay = fc.layout
    iN = lay["N_index"].ravel()
    assert np.array_equal(cov[np.ix_(iN, iN)], setup["cN"])
    other = np.setdiff1d(np.arange(lay["ndata"]), iN)
    assert not np.any(cov[np.ix_(iN, other)])


# ----------------------------------------------------------------------
# reduction to ref_covariance.py on the cluster blocks
# ----------------------------------------------------------------------
def test_reduction_to_ref_covariance(setup):
    """noise = "lsum" (the LMAX-truncated noise sum of ref_covariance.py).

    Restricted to the cluster blocks, without selection factors, the
    joint covariance must equal the cluster-only covariance of
    ref_covariance.py to 1e-12 in units of sqrt(C_ii C_jj); the rows of
    the last cs angular bin (zero variance) must be exactly zero, and the
    counts block must equal counts_covariance.

    Arguments:
      setup = the module fixture.
    """
    fc = make_fc(
        setup,
        "none",
        noise="lsum",
    )
    cov = fc.full(setup["M"])
    ref, s = setup["ref"], setup["settings"]
    lay = fc.layout
    cg = setup["ds"]["cg_lens_bins"]
    sp = ref.spectra()
    sub = dict(
        sp,
        C_cg=sp["C_cg"][:, :, cg],
        C_gg=sp["C_gg"][np.ix_(cg, cg)],
        C_gs=sp["C_gs"][cg],
    )
    gc = GaussianCovariance(
        sub,
        ref.counts(),
        ref.cluster.Omega_s,
        ref.edges,
        ref.T,
        s["lmax"],
        n_lens_arcmin2=[ref.settings["n_lens_arcmin2"][g] for g in cg],
        n_src_arcmin2=ref.settings["n_src_arcmin2"],
        sigma_e=ref.settings["sigma_e"],
        lens_bins=list(
            range(len(cg)),
        ),
    )
    c2, obs = gc.twopoint(y_transform=True)

    def label(o):
        """Return the joint-layout label of a ref_covariance observable o.

        Arguments:
          o = an observable tuple (block, legs, kernel, label) of
              ref_covariance.

        Returns:
          the label tuple of the joint layout.
        """
        # ref_covariance labels cg by (i, A); the joint layout by (i, g, A)
        return (
            o[3][0],
            cg[o[3][0]],
            o[3][1],
        ) if "cg" == o[0] else o[3]

    idx = np.concatenate([lay["index"][obs_index(
        lay,
        o[0],
        label(o),
    )] for o in obs])
    mine = cov[np.ix_(idx, idx)]
    ok = np.outer(0 < np.diag(c2), 0 < np.diag(c2))
    d = np.max(np.abs(mine - c2)[ok] / scaled(c2)[ok])
    zero = np.max(np.abs(mine[~ok])) if np.any(~ok) else 0.0
    print(
        f"\ncluster 2pt blocks vs ref_covariance.py: max |dC|/sqrt(CiiCjj) = {d:.2e}; "
        f"rows with zero variance (last cs bin) max |C| = {zero:.1e}",
    )
    assert d < TOL_REDUCTION
    assert 0.0 == zero
    iN = lay["N_index"].ravel()
    cN_ref, _ = counts_covariance(ref)
    assert np.max(np.abs(cov[np.ix_(iN, iN)] - cN_ref) / scaled(cN_ref)) < TOL_REDUCTION


# ----------------------------------------------------------------------
# brute-force elements
# ----------------------------------------------------------------------
def test_bruteforce_xi_xi(
    setup,  # reference model, band matrices and count covariance
    cov_signal,  # covariance object and matrix for signal selection
):
    """xi+(s1 s1) x xi+(s1 s1) and xi+ x xi-: E-mode 2 (S + N)^2 +/- B-mode
    2 N^2. The pieces with signal are summed over every integer l < LMAX;
    the noise x noise piece (2 N^2 E + 2 N^2 B for ++, 0 for +-) is the
    all-l value, delta_ij/(8 pi^2 Delta x_i f_sky).

    Elements at an off-diagonal (3, 11) and a diagonal (3, 3) pair of
    angular bins must agree with the direct sums to TOL_BRUTE. The last
    check splines C_l instead of the product of spectra: a different
    interpolation, so only 1e-3 agreement is expected.

    Arguments:
      setup      = the module fixture.
      cov_signal = the fixture (object, matrix) of the signal mode.
    """
    fc, cov = cov_signal
    ref, lay = setup["ref"], fc.layout
    sp, lmax = ref.spectra(), setup["settings"]["lmax"]
    K = kernels(ref.edges, lmax)
    j = 1
    N = fc.sigma_e**2 / fc.n_src[j]
    S = sp["C_ss"][j, j]
    op = obs_index(
        lay,
        "ss",
        (
            "xip",
            j,
            j,
        ),
    )
    om = obs_index(
        lay,
        "ss",
        (
            "xim",
            j,
            j,
        ),
    )
    xe = np.cos(ref.edges)
    for ti, tj in ((3, 11), (3, 3)):
        for (
            o2,
            K2,
            sgn,
        ) in ((
            op,
            K["xip"],
            1.0,
        ), (
            om,
            K["xim"],
            -1.0,
        )):
            nodes = 2.0 * S**2 + 4.0 * S * N
            direct = spline_sum(
                sp["ells"],
                nodes,
                K["xip"][ti],
                K2[tj],
                lmax,
            ) / fc.fsky
            if ti == tj and 0 < sgn:
                direct += 4.0 * N**2 / (8 * np.pi**2 * (xe[ti] - xe[ti + 1])) / fc.fsky
            el = cov[lay["index"][op][ti], lay["index"][o2][tj]]
            rel = abs(el / direct - 1.0)
            print(
                f"\nxi+ x {'xi+' if sgn > 0 else 'xi-'} (s{j}s{j}, bins {ti},{tj}): "
                f"assembled {el:.10e}, direct {direct:.10e}, rel {rel:.1e}",
            )
            assert rel < TOL_BRUTE
    ti, tj = 3, 11
    # interpolating the spectrum instead of the product: an accuracy statement
    l = np.arange(
        1,
        lmax,
        dtype=float,
    )
    Sl = CubicSpline(np.log(sp["ells"]), S)(np.log(l))
    alt = np.sum(
        K["xip"][ti, 1:] * K["xip"][tj, 1:] * (2 * Sl**2 + 4 * Sl * N)
                 / (2 * l + 1),
    ) / fc.fsky
    el = cov[lay["index"][op][ti], lay["index"][op][tj]]
    print(f"spline of C_l instead of the product: rel {abs(el / alt - 1):.1e}")
    assert 1e-3 > abs(el / alt - 1.0)


def test_bruteforce_gs_cs(
    setup,  # reference model, band matrices and count covariance
    cov_signal,  # covariance object and matrix for signal selection
):
    """Cov(gamma_t[g1 s2](theta_i), Sigma[c(1,A=1) s2](theta_j)) =
    B_1(theta_j) sum_k T_jk sum_l Pg_i Pg_k [C_gc (C_ss + N_s) + C_gs C_sc]/((2l+1) f_sky)
    (the cluster leg never meets its own shot noise here, so it always
    carries B).

    Arguments:
      setup      = the module fixture.
      cov_signal = the fixture (object, matrix) of the signal mode.
    """
    fc, cov = cov_signal
    ref, lay = setup["ref"], fc.layout
    sp, lmax = ref.spectra(), setup["settings"]["lmax"]
    K = kernels(ref.edges, lmax)
    (
        g,
        j,
        i,
        A,
    ) = (
        1,
        2,
        1,
        1,
    )
    Ns = fc.sigma_e**2 / fc.n_src[j]
    nodes = (sp["C_cg"][i, A, g] * (sp["C_ss"][j, j] + Ns)
             + sp["C_gs"][g, j] * sp["C_cs"][i, A, j])
    ti, tj = 7, 9
    gam = np.array(
        [spline_sum(
            sp["ells"],
            nodes,
            K["gt"][ti],
            K["gt"][k],
            lmax,
        )
                    for k in range(fc.nt)],
    ) / fc.fsky
    direct = fc.B[i, tj] * (1.0 + fc.m[j]) * (ref.T[tj] @ gam) * (1.0 + fc.m[j])
    o1 = obs_index(
        lay,
        "gs",
        (g, j),
    )
    o2 = obs_index(
        lay,
        "cs",
        (
            i,
            j,
            A,
        ),
    )
    el = cov[lay["index"][o1][ti], lay["index"][o2][tj]]
    rel = abs(el / direct - 1.0)
    print(f"\ngs x cs element: assembled {el:.10e}, direct {direct:.10e}, rel {rel:.1e}")
    assert rel < TOL_BRUTE


def test_bruteforce_cc_selection(
    setup,  # reference model, band matrices and count covariance
    cov_signal,  # covariance object and matrix for signal selection
):
    """w_cc(i, A, A) auto: 2 (B_i(t) B_i(t') C + N)^2 per l (signal mode);
    the 2 N^2 piece is the all-l value (zero off the diagonal).

    N = Omega_s/N_iA is the cluster shot noise (one over the number per
    steradian); in the signal mode only the signal leg carries B.

    Arguments:
      setup      = the module fixture.
      cov_signal = the fixture (object, matrix) of the signal mode.
    """
    fc, cov = cov_signal
    ref, lay = setup["ref"], fc.layout
    sp, lmax = ref.spectra(), setup["settings"]["lmax"]
    K = kernels(ref.edges, lmax)
    i, A = 2, 3
    S = sp["C_cc"][i, A, i, A]
    N = fc.Omega_s / fc.N[i, A]
    xe = np.cos(ref.edges)
    o = obs_index(
        lay,
        "cc",
        (
            i,
            A,
            A,
        ),
    )
    for ti, tj in ((12, 15), (12, 12)):
        bi, bj = fc.B[i, ti], fc.B[i, tj]
        direct = (2 * bi**2 * bj**2 * spline_sum(
            sp["ells"],
            S**2,
            K["w"][ti],
            K["w"][tj],
            lmax,
        )
                  + 4 * bi * bj * N * spline_sum(
                      sp["ells"],
                      S,
                      K["w"][ti],
                      K["w"][tj],
                      lmax,
                  )
                  ) / fc.fsky
        if ti == tj:
            direct += 2 * N**2 / (8 * np.pi**2 * (xe[ti] - xe[ti + 1])) / fc.fsky
        el = cov[lay["index"][o][ti], lay["index"][o][tj]]
        rel = abs(el / direct - 1.0)
        print(
            f"\ncc auto element with selection (bins {ti},{tj}): assembled {el:.10e}, "
            f"direct {direct:.10e}, rel {rel:.1e}",
        )
        assert rel < TOL_BRUTE


def test_pure_noise_is_pair_count_variance(setup):
    """With every spectrum set to zero the covariance is noise x noise
    alone and must equal the real-space pair-count variances:
      xi+/- auto (s_j s_j): 2 sigma_e^4 / (n_j^2 Omega pi Dx), cross: half;
      gamma_t (g_k s_j): sigma_e^2/(n_k n_j Omega 2 pi Dx);
      w auto: 1/(n^2 Omega pi Dx);  w_cg: 1/(n_c n_g Omega 2 pi Dx);
      Sigma: T diag(sigma_e^2/(n_c n_s Omega 2 pi Dx)) T^T,
    Dx = cos(theta_lo) - cos(theta_hi); diagonal in theta except through T.

    The dict comprehension copies the spectra dict with every "C_" array
    replaced by zeros (other entries, such as ells, kept).

    Arguments:
      setup = the module fixture.
    """
    ref = setup["ref"]
    zero = {k: (np.zeros_like(v) if k.startswith("C_") else v)
        for k, v in ref.spectra().items()}
    fc = make_fc(
        setup,
        "signal",
        spectra=zero,
    )
    c2 = fc.twopoint(setup["M"]).reshape(
        len(fc.layout["obs"]),
        fc.nt,
        len(fc.layout["obs"]),
        fc.nt,
    )
    xe = np.cos(ref.edges)
    Dx = xe[:-1] - xe[1:]
    Om = fc.Omega_s
    se2 = fc.sigma_e**2
    Nc = fc.N / Om
    worst = 0.0
    for o, (
        block,
        legs,
        kind,
        lab,
    ) in enumerate(fc.layout["obs"]):
        if "ss" == block:
            (
                _,
                i,
                j,
            ) = lab
            v = (
                se2**2 / (fc.n_src[i] * fc.n_src[j] * Om * np.pi * Dx)
                    * (2 if i == j else 1)
            )
        elif "gs" == block:
            k, j = lab
            v = se2 / (fc.n_lens[k] * fc.n_src[j] * Om * 2 * np.pi * Dx)
        elif "gg" == block:
            (k,) = lab
            v = 1 / (fc.n_lens[k] ** 2 * Om * np.pi * Dx)
        elif "cg" == block:
            (
                i,
                g,
                A,
            ) = lab
            v = 1 / (Nc[i, A] * fc.n_lens[g] * Om * 2 * np.pi * Dx)
        elif "cc" == block:
            (
                i,
                A,
                B,
            ) = lab
            v = 1 / (Nc[i, A] * Nc[i, B] * Om * (np.pi if A == B else 2 * np.pi) * Dx)
        else:
            (
                i,
                j,
                A,
            ) = lab
            v0 = se2 / (Nc[i, A] * fc.n_src[j] * Om * 2 * np.pi * Dx)
            expect = ref.T @ np.diag(v0) @ ref.T.T
            got = c2[o, :, o, :]
            worst = max(worst, np.max(np.abs(got - expect)) / np.max(np.abs(expect)))
            continue
        got = c2[o, :, o, :]
        worst = max(worst, np.max(np.abs(got - np.diag(v))) / np.max(v))
    print(f"\npure noise vs pair-count variances: max |dC|/max C = {worst:.2e}")
    assert 1e-12 > worst


# ----------------------------------------------------------------------
# selection modes
# ----------------------------------------------------------------------
def test_selection_modes(
    setup,  # reference model, band matrices and count covariance
    cov_signal,  # covariance object and matrix for signal selection
    cov_none,  # covariance object and matrix without selection factors
):
    """The three selection modes obey their defining relations.

    "jacobian" equals R C_none R with R the diagonal of the whole model
    factor (B for each cluster leg, 1 + m for each shear leg, 1 for the
    counts); "signal" with B = 1 equals "none"; and on the diagonal the
    signal mode lies between "none" and "jacobian", since only its signal
    pieces carry B (here B >= 1). All to 1e-13 in units of
    sqrt(C_ii C_jj).

    Arguments:
      setup      = the module fixture.
      cov_signal = the fixture (object, matrix) of the signal mode.
      cov_none   = the fixture (object, matrix) of the none mode.
    """
    fcs, cs = cov_signal
    fcn, cn = cov_none
    # jacobian = D (none) D with D = the model's data-vector factor
    fcj = make_fc(setup, "jacobian")
    cj = fcj.full(setup["M"])
    lay = fcj.layout
    D = np.ones(lay["ndata"])
    for o, ob in enumerate(lay["obs"]):
        f = np.ones(fcj.nt)
        for leg in ob[1]:
            if "c" == leg[0]:
                f = f * fcj.B[leg[1]]
            elif "s" == leg[0]:
                f = f * (1.0 + fcj.m[leg[1]])
        D[lay["index"][o]] = f
    iN = lay["N_index"].ravel()
    D[iN] = 1.0
    ok = 0 < scaled(cj)
    assert 1e-13 > np.max(np.abs(cj - D[:, None] * cn * D[None, :])[ok] / scaled(cj)[ok])
    # signal with B = 1 is the selection-free covariance
    fc1 = make_fc(
        setup,
        "signal",
        selection=np.ones_like(fcs.B),
    )
    c1 = fc1.full(setup["M"])
    ok = 0 < scaled(cn)
    assert 1e-13 > np.max(np.abs(c1 - cn)[ok] / scaled(cn)[ok])
    # the signal mode sits between none and jacobian on the cluster diagonals
    dg = np.diag(cs)
    assert np.all(dg <= np.diag(cj) * (1 + 1e-12)) and np.all(
        dg >= np.diag(cn) * (1 - 1e-12),
    )


def test_full_covariance_wrapper(
    setup,  # reference model, band matrices and count covariance
    cov_signal,  # covariance object and matrix for signal selection
):
    """full_covariance(ref) = the class assembled here.

    The convenience function used by scripts/make_synthetic_data.py must
    give the same matrix as the class built in this module (to 1e-13).

    Arguments:
      setup      = the module fixture.
      cov_signal = the fixture (object, matrix) of the signal mode.
    """
    fc, cov = cov_signal
    c2, info = full_covariance(
        setup["ref"],
        "signal",
        cg_lens_bins=setup["ds"]["cg_lens_bins"],
        M=setup["M"],
    )
    ok = 0 < scaled(cov)
    assert 1e-13 > np.max(np.abs(c2 - cov)[ok] / scaled(cov)[ok])
