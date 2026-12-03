"""Check covariance of cluster counts with counts, matter and two-point observables.

The function under test, count_statistics of
cosmolike_notebook_utils/covariance/counts_cluster.py, integrates supplied
radial "shells" of a cluster sample. For count bin i at transverse
comoving distance f_K, with survey solid angle Omega:

  mean    N_i = integral dchi Omega f_K^2 n_i        (an absolute number)
  Poisson C_ij = N_i delta_ij
  SSC     C_ij = integral dchi sigma_b^2 Phi_i Phi_j,
          Phi_i = Omega f_K^2 dn_i/d(delta_b)

Counts are absolute numbers of clusters, so their Poisson (shot) noise is
the mean count. The observed bins are exclusive (each cluster lands in
one richness/redshift bin), so the Poisson part is diagonal, while the
super-sample covariance (SSC, the response of every bin to one density
mode delta_b larger than the survey, of variance sigma_b^2) correlates
all bins. The count x two-point SSC block uses the response Phi_AB of a
two-point function to the same mode.

Polynomial shell integrals have closed forms, so these tests need no
other covariance code as a reference: Gauss-Legendre quadrature with n
nodes integrates polynomials up to degree 2n - 1 exactly, so the only
error is floating-point rounding. They check the distance powers,
exclusive-bin Poisson noise, unit invariance, common-mode positivity,
supplied signed responses and one-to-eight-thread consistency. No
cosmological model or survey-accuracy prescription is calibrated here.

Run from the cocoa/Cocoa folder: python -m pytest
projects/des_cluster/tests/covariance/test_counts.py
"""

from pathlib import Path
import sys
import numpy as np
from abort_check import assert_aborts
import pytest
from scipy.special import roots_legendre

# project = projects/des_cluster; the shared core (cosmolike_notebook_utils)
# and interface/ (the compiled library) go first on the import path

project = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project.parents[1]/"external_modules/code/cosmolike_core"))
sys.path.insert(0, str(project/"interface"))

import cosmolike_des_cluster_interface as ci
from cosmolike_notebook_utils.covariance.counts_cluster import count_statistics
from scipy.stats import poisson
from cosmolike_notebook_utils.covariance.counts_cluster import count_matter_cross


def shell_inputs(nnode=9):
    """Supply constant selected abundances on a radial interval [0.2,0.8].

    Three count bins with constant densities n = 0.4, 0.2, 0.1 (L^-3) and
    linear biases b = 1.5, 2.0, 2.5, so dn/d(delta_b) = b n; solid angle
    0.7 sr; background variance sigma_b^2 = 0.03 (L) at every node. The
    Gauss-Legendre nodes x in [-1, 1] map to distances 0.5 + 0.3 x, and
    the weights scale by the half-width 0.3. L is an arbitrary length unit.

    Arguments:
      nnode = number of Gauss-Legendre nodes, a positive integer.

    Returns:
      a dict of the keyword arguments of count_statistics: distance and
      dchi [nnode], density and derivative [3, nnode], area_sr (float),
      background_variance [nnode].
    """
    nodes, weights = roots_legendre(n=nnode)
    distance = 0.5+0.3*nodes
    dchi = 0.3*weights
    number = np.array([
        0.4,
        0.2,
        0.1,
    ])
    bias = np.array([
        1.5,
        2.0,
        2.5,
    ])
    # number[:, None] is a [3, 1] column; repeat copies it into nnode
    # columns, giving the [count bin, node] layout
    density = np.repeat(
        number[:, None],
        nnode,
        axis=1,
    )
    return {
        "distance": distance,
        "dchi": dchi,
        "density": density,
        "derivative": density*bias[:, None],
        "area_sr": 0.7,
        "background_variance": np.full(nnode, 0.03),
    }


def two_point_shell(distance):
    """Construct Phi_AB=A/f_K^2 using the production two-point response.

    covariance_ssc_shell_response returns, per two-point row and node,
    Phi_AB = W_A W_B D((l+1/2)/f_K)/f_K^2 - (U_A + U_B) C_AB. With a unit
    pair window W_A W_B = 1, no mean subtraction (U = 0) and a constant
    power response D = A, it reduces to A/f_K^2. One amplitude is negative:
    a response may have either sign.

    Arguments:
      distance = transverse distances f_K of the shell nodes, float [nnode].

    Returns:
      float array [2, nnode]: Phi_AB of two two-point rows, amplitudes
      0.02 and -0.07.
    """
    amplitude = np.array([0.02, -0.07])
    shape = (2, len(distance))
    return ci.covariance_ssc_shell_response(
        distance=distance,
        signal=np.zeros(2),
        pair_window=np.ones(shape),
        mean_window=np.zeros(shape),
        power_response=np.repeat(
            amplitude[:, None],
            len(distance),
            axis=1,
        ),
    )


def test_counts_and_cross_ssc_against_closed_integrals():
    """Volume powers cancel only in the count-two-point cross integral.

    With constant densities the integrands are polynomials in chi (chi^2
    for the mean, chi^4 for the count SSC, chi^0 for the cross term), so
    9 Gauss-Legendre nodes give the closed forms below exactly; rtol =
    2e-14, about a hundred double-precision rounding units, leaves room
    for summation order only.

    Arguments:
      none.

    Returns:
      nothing; a failed assertion fails the test.
    """
    inputs = shell_inputs()
    other = two_point_shell(distance=inputs["distance"])
    actual = count_statistics(
        interface=ci,
        two_point_response=other,
        **inputs,
    )
    number = np.array([
        0.4,
        0.2,
        0.1,
    ])
    biased_number = number*np.array([
        1.5,
        2.0,
        2.5,
    ])

    # Integral chi^2 dchi gives a volume; the count SSC contains chi^4.
    expected_mean = 0.7*number*(0.8**3-0.2**3)/3.0
    expected_ssc = (0.7**2*0.03*(0.8**5-0.2**5)/5.0
                    *np.outer(biased_number, biased_number))

    # Phi_N contains chi^2 and Phi_AB contains chi^-2. Their product is
    # constant here. A cross term computed without the 1/f_K^2 of Phi_AB
    # would grow as chi^2 and fail this check.
    expected_cross = (0.7*0.03*(0.8-0.2)
                      *np.outer(biased_number, np.array([0.02, -0.07])))
    np.testing.assert_allclose(
        actual["mean"],
        expected_mean,
        rtol=2.e-14,
    )
    np.testing.assert_allclose(
        actual["poisson"],
        np.diag(expected_mean),
        rtol=2.e-14,
    )
    np.testing.assert_allclose(
        actual["ssc"],
        expected_ssc,
        rtol=2.e-14,
    )
    np.testing.assert_allclose(
        actual["cross_ssc"],
        expected_cross,
        rtol=2.e-14,
    )
    assert 0.0 < np.linalg.eigvalsh(actual["total"])[0]

    # The joint SSC comes from one background field. Negative cross entries
    # are allowed; every joint variance must remain nonnegative to roundoff.
    # covariance_project sums weight*left_i*right_j over the nodes, so
    # other_ssc is the two-point SSC block, and np.block assembles the
    # 2x2 arrangement of blocks into one [5, 5] matrix. Its smallest
    # eigenvalue may fall below zero only by rounding relative to the
    # largest one.
    other_ssc = ci.covariance_project(
        left=other,
        right=other,
        weight=inputs["dchi"]*inputs["background_variance"],
    )
    joint = np.block(
        [
            [actual["ssc"], actual["cross_ssc"]],
            [actual["cross_ssc"].T, other_ssc],
        ],
    )
    eigenvalues = np.linalg.eigvalsh(joint)
    assert eigenvalues[0] > -2.e-15*eigenvalues[-1]


def test_length_units_and_observable_transform():
    """Changing length units or linearly combining measurements is consistent.

    Every result is a number of clusters or a dimensionless covariance, so
    rescaling every length by the same factor must leave it unchanged.

    Arguments:
      none.

    Returns:
      nothing; a failed assertion fails the test.
    """
    inputs = shell_inputs()
    other = two_point_shell(distance=inputs["distance"])
    original = count_statistics(
        interface=ci,
        two_point_response=other,
        **inputs,
    )

    # A larger numerical distance unit scales n and dn by its inverse cube,
    # Phi by its inverse, and the collapsed background variance by its length.
    # The factor 3000 is close to c/H0 in Mpc/h (2997.9), the length unit of
    # cosmolike. dict(inputs) copies the dict, so inputs keeps its values.
    factor = 3000.0
    converted = dict(inputs)
    converted["distance"] = inputs["distance"]*factor
    converted["dchi"] = inputs["dchi"]*factor
    converted["density"] = inputs["density"]/factor**3
    converted["derivative"] = inputs["derivative"]/factor**3
    converted["background_variance"] = inputs["background_variance"]*factor
    actual = count_statistics(
        interface=ci,
        two_point_response=other/factor,
        **converted,
    )
    for key in (
        "mean",
        "poisson",
        "ssc",
        "total",
        "cross_ssc",
    ):
        np.testing.assert_allclose(
            actual[key],
            original[key],
            rtol=2.e-14,
        )

    # Counts have one index; only the two-point side receives this transform.
    # A linear map T of the two-point rows (an angular-bin average and the Y
    # localization are such maps) turns the cross block X into X T^t; here T
    # is a [3, 2] matrix and @ is the matrix product.
    transform = np.array([
        [1.0, 0.4],
        [0.2, -0.3],
        [-0.5, 1.0],
    ])
    combined = count_statistics(
        interface=ci,
        two_point_response=transform @ other,
        **inputs,
    )
    np.testing.assert_allclose(
        combined["cross_ssc"],
        original["cross_ssc"] @ transform.T,
        rtol=2.e-14,
    )


@pytest.mark.parametrize("nnode", [
    1,
    6,
    9,
])
def test_threads_tails_and_output_ownership(nnode):
    """Single, paired and odd shell arrays repeat bitwise with owned outputs.

    The C code processes two shell nodes at a time (SIMD lanes) and treats
    an odd last node separately, so nnode = 1, 6 and 9 test the single,
    paired and odd cases. Every output must be identical bit for bit at
    1, 2, 4 and 8 OpenMP threads: .view(np.uint64) reads each float64 as
    its raw 64-bit pattern, so even a last-digit difference fails. Without
    a two-point response the cross block has zero columns, shape (3, 0).
    The ownership check calls again with doubled densities and requires
    the first result to stay unchanged: each call returns arrays of its
    own, not views of a buffer that a later call overwrites.

    Arguments:
      nnode = number of shell nodes, set by @pytest.mark.parametrize,
              which runs the test once per listed value.

    Returns:
      nothing; a failed assertion fails the test.

    Side effects:
      sets the OpenMP thread count of the compiled library.
    """
    inputs = shell_inputs(nnode=nnode)
    baseline = None
    for threads in (
        1,
        2,
        4,
        8,
    ):
        ci.set_omp_threads(n=threads)
        actual = count_statistics(interface=ci, **inputs)
        assert actual["cross_ssc"].shape == (3, 0)
        if baseline is None:
            baseline = actual
        for key in actual:
            np.testing.assert_array_equal(
                actual[key].view(np.uint64),
                baseline[key].view(np.uint64),
            )

    saved = baseline["shell_density"].copy()
    changed_inputs = dict(inputs)
    changed_inputs["density"] = inputs["density"]*2.0
    changed = count_statistics(interface=ci, **changed_inputs)
    np.testing.assert_array_equal(baseline["shell_density"], saved)
    np.testing.assert_array_equal(changed["shell_density"], 2.0*saved)


def test_zero_response_and_validation():
    """A nonresponding catalog has Poisson noise only; malformed inputs stop.

    With dn/d(delta_b) = 0 the SSC term vanishes and the total equals the
    Poisson diagonal. Each malformed case replaces one input of a copy of
    the valid inputs: zero or more than full-sky area (4 pi sr), a zero
    distance, a negative density, a density with one node missing, a NaN
    response, a zero quadrature weight, a negative background variance,
    and a two-point response with 8 nodes instead of 9. Each must be refused: assert_aborts runs the call in a
    forked child and requires a nonzero exit status
    (abort_check.py explains both refusal paths).

    Arguments:
      none.

    Returns:
      nothing; a failed assertion fails the test.
    """
    inputs = shell_inputs()
    inputs["derivative"] = np.zeros_like(inputs["derivative"])
    result = count_statistics(interface=ci, **inputs)
    np.testing.assert_array_equal(result["total"], result["poisson"])
    np.testing.assert_array_equal(result["ssc"], np.zeros((3, 3)))

    for key, bad in (
        ("area_sr", 0.0),
        ("area_sr", 4*np.pi+0.1),
        ("distance", np.zeros(9)),
        ("density", -inputs["density"]),
        ("density", inputs["density"][:, :-1]),
        ("derivative", np.full((3, 9), np.nan)),
        ("dchi", np.zeros(9)),
        ("background_variance", np.full(9, -1.0)),
        ("two_point_response", np.zeros((2, 8))),
    ):
        malformed = dict(inputs)
        malformed[key] = bad
        def attempt():
            count_statistics(interface=ci, **malformed)
        assert_aborts(attempt)


# Non-SSC count-matter projection: area cancellation, units and pair factors.
#
# The function under test, count_matter_cross of
# cosmolike_notebook_utils/covariance/counts_cluster.py, computes the part of
# the covariance between a cluster count N_i and a projected matter spectrum
# C_AB that does not come from super-survey modes (Schaan, Takada & Spergel
# 2014, arXiv:1406.3330, Eq. 35):
#
#   Cov(N_i, C_AB) = integral dchi W_A W_B/f_K^2
#                    [J02_i(k,k) + 2 P_lin(k) I11(k) J11_i(k)],
#   k = (l + 1/2)/f_K.
#
# The one-halo term J02 puts both matter points of the spectrum in a counted
# halo; the two-halo term pairs a counted halo with another halo, and either
# leg of the spectrum may sit in the counted halo, hence the factor 2. J11
# and J02 are mass integrals over the selected clusters (profile moments),
# I11 the same one-profile moment over all halos. The survey area of the
# absolute count cancels the inverse area of the spectrum's covariance.
#
# The tests use polynomial inputs with closed-form integrals, a change of
# length unit, an exact enumeration of a toy Poisson halo population, and
# malformed inputs.
#
# Run from the cocoa/Cocoa folder: python -m pytest
# projects/des_cluster/tests/covariance/test_counts.py

def inputs():
    """Supply polynomial shell moments over chi in [1,2].

    8 Gauss-Legendre nodes on [1, 2], two count bins with selected weights
    0.2 and 0.7, and nk = 3 wavenumber samples. J11 = chi^2 times the
    selected weight; J02 is chi^2 times the weight times 1, 2, 3 on its
    K = Q entries and zero elsewhere (J02 stores the nk(nk+1)/2 = 6
    pairs K <= Q of the triangle). Two observables with pair windows
    W_A W_B = 0.4 and 1.1, transfers [1, 1, 1] and [0.5, 0.9, 0.99],
    P_lin = 0.03, 0.02, 0.01 and I11 = 0.7 at every node.

    Arguments:
      none.

    Returns:
      a dict of the keyword arguments of count_matter_cross.
    """
    nodes, weights = roots_legendre(n=8)
    distance = 1.5+0.5*nodes
    nk = 3
    selected = np.array([0.2, 0.7])
    first, second = np.triu_indices(n=nk)
    single = np.zeros(shape=(
        2,
        8,
        2,
        nk,
    ))
    pair = np.zeros(shape=(
        3,
        8,
        2,
        len(first),
    ))
    single[1] = distance[:, None, None]**2*selected[None, :, None]
    # A selected covariance kernel proportional to chi^2 cancels the
    # projection's chi^-2, leaving a constant integrand whose integral is
    # the interval length, 1. Only single[1] and pair[0] are used: the
    # moments are views that start inside larger arrays.
    diagonal = np.flatnonzero(first == second)
    for mode, index in enumerate(diagonal):
        pair[0, :, :, index] = distance[:, None]**2*selected*(mode+1.0)
    return {
        'interface': ci,
        'distance': distance,
        'dchi': 0.5*weights,
        'pair_window': np.repeat(
            np.array([[0.4], [1.1]]),
            8,
            axis=1,
        ),
        'transfer': np.array([[
            1.,
            1.,
            1.,
        ], [
            0.5,
            0.9,
            0.99,
        ]]),
        'linear_power': np.repeat(
            np.array([[
                0.03,
                0.02,
                0.01,
            ]]),
            8,
            axis=0,
        ),
        'i11': np.full(shape=(8, nk), fill_value=0.7),
        'moments': {'J11': single[1], 'J02': pair[0]},
    }


def test_closed_projection_and_thread_repeatability():
    """Both halo terms include their own factors and shared field transfers.

    With the inputs above the integrals are exact (Gauss-Legendre on a
    constant integrand), so the expected arrays [count, observable, k]
    are: one-halo = weight x window x transfer x (1, 2, 3); two-halo =
    weight x window x transfer x 2 x 0.7 x P_lin. rtol = 2e-14 allows
    rounding only. The results must also be identical bit for bit
    (.view(np.uint64) compares raw 64-bit patterns) at 1, 2, 4 and 8
    OpenMP threads.

    Arguments:
      none.

    Returns:
      nothing; a failed assertion fails the test.

    Side effects:
      sets the OpenMP thread count of the compiled library.
    """
    values = inputs()
    selected = np.array([0.2, 0.7])
    window = np.array([0.4, 1.1])
    common = selected[:, None, None]*window[None, :, None]*values['transfer']
    expected_one = common*np.array([
        1.,
        2.,
        3.,
    ])
    expected_two = common*1.4*np.array([
        0.03,
        0.02,
        0.01,
    ])
    baseline = None
    for threads in (
        1,
        2,
        4,
        8,
    ):
        ci.set_omp_threads(n=threads)
        actual = count_matter_cross(**values)
        np.testing.assert_allclose(
            actual['one_halo'],
            expected_one,
            rtol=2.e-14,
        )
        np.testing.assert_allclose(
            actual['two_halo'],
            expected_two,
            rtol=2.e-14,
        )
        np.testing.assert_allclose(
            actual['total'],
            expected_one+expected_two,
            rtol=2.e-14,
        )
        if baseline is None:
            baseline = actual
        for key in actual:
            np.testing.assert_array_equal(
                actual[key].view(np.uint64),
                baseline[key].view(np.uint64),
            )


def test_length_units_cancel():
    """The projected count-spectrum covariance is independent of length units.

    Every length is multiplied by 3000 (close to c/H0 in Mpc/h, the length
    unit of cosmolike): distances and weights by the factor, W_A W_B (units
    L^-2) by its inverse square, P_lin and J02 (units L^3) by its cube; J11
    is dimensionless. The result, a covariance of a count with a
    dimensionless spectrum, must not change.

    Arguments:
      none.

    Returns:
      nothing; a failed assertion fails the test.
    """
    values = inputs()
    baseline = count_matter_cross(**values)
    factor = 3000.0
    converted = dict(values)
    converted['distance'] = values['distance']*factor
    converted['dchi'] = values['dchi']*factor
    converted['pair_window'] = values['pair_window']/factor**2
    converted['linear_power'] = values['linear_power']*factor**3
    converted['moments'] = {
        'J11': values['moments']['J11'],
        'J02': values['moments']['J02']*factor**3,
    }
    changed = count_matter_cross(**converted)
    for key in changed:
        np.testing.assert_allclose(
            changed[key],
            baseline[key],
            rtol=2.e-14,
        )

def test_exact_poisson_counts_and_different_halo_pairs():
    """Enumerate a toy halo population, without assuming the analytic kernel.

    Two halo mass bins with number densities 1.3 and 2.1 (per unit
    volume), detection probabilities 0.3 and 0, profiles 1.4 and 0.4 and
    biases 2.1 and 1.2, in one radial shell with unit window. The count is
    the number of detected halos; the one-halo "spectrum" estimator sums
    profile^2 over halos, the two-halo one sums biased profile products
    over pairs of distinct halos. Their exact covariance follows from
    Poisson statistics, summed over every count from 0 to 44 (the
    probabilities must sum to 1 to rtol 2e-14, so the truncation is
    negligible). Two volumes, 0.7 and 2.3, must give the same answer: the
    area cancels. rtol = 3e-13 is looser than elsewhere because the
    covariance is a difference of two sums of 45^3 terms.

    Arguments:
      none.

    Returns:
      nothing; a failed assertion fails the test.
    """
    density = np.array([1.3, 2.1])
    selection = np.array([0.3, 0.0])
    profile = np.array([1.4, 0.4])
    bias = np.array([2.1, 1.2])
    biased_profile = bias*profile
    power = 0.02
    moments = ci.covariance_cluster_moments(
        weight=np.ascontiguousarray((density*selection)[None, None, :]),
        bias=np.ascontiguousarray(bias[None, :]),
        profile=np.ascontiguousarray(profile[None, None, :]),
    )
    actual = count_matter_cross(
        interface=ci,
        distance=np.ones(shape=1),
        dchi=np.ones(shape=1),
        pair_window=np.ones(shape=(1, 1)),
        transfer=np.ones(shape=(1, 1)),
        linear_power=np.array([[power]]),
        i11=np.array([[np.dot(density, biased_profile)]]),
        moments=moments,
    )

    # Poisson thinning makes three independent counts: detected halos in
    # mass bin 1, missed halos in that bin, and all halos in mass bin 2.
    # Enumerate their probabilities, rather than drawing a noisy simulation.
    count = np.arange(45)
    # the three None-padded views broadcast into a [45, 45, 45] grid of
    # (detected, missed, other) counts
    detected = count[:, None, None]
    missed = count[None, :, None]
    other = count[None, None, :]
    first = detected+missed
    for volume in (0.7, 2.3):
        probabilities = (
            poisson.pmf(k=detected, mu=volume*density[0]*selection[0])
            *poisson.pmf(k=missed, mu=volume*density[0]*(1-selection[0]))
            *poisson.pmf(k=other, mu=volume*density[1])
        )
        np.testing.assert_allclose(
            probabilities.sum(),
            1.0,
            rtol=2.e-14,
        )
        mean_count = np.sum(probabilities*detected)
        one = (first*profile[0]**2+other*profile[1]**2)/volume

        # Distinct-halo pairs use N(N-1) for identical mass bins, and N1*N2
        # for different bins. This excludes pairing an object with itself.
        pairs = (first*(first-1)*biased_profile[0]**2
                 +2*first*other*biased_profile[0]*biased_profile[1]
                 +other*(other-1)*biased_profile[1]**2)
        two = power*pairs/volume**2
        for name, estimator in (('one_halo', one), ('two_halo', two)):
            mean_power = np.sum(probabilities*estimator)
            cross = np.sum(probabilities*detected*estimator)-mean_count*mean_power
            np.testing.assert_allclose(
                actual[name][0, 0, 0],
                cross,
                rtol=3.e-13,
            )


def test_bad_projection_inputs():
    """Reject malformed shell grids and moment axes before integration.

    Each case replaces one input of a copy of the valid inputs: a zero
    distance, a quadrature weight array one node short, I11 with 2 instead
    of 3 wavenumbers, a negative linear power, a transfer with 2 instead of
    3 wavenumbers, a NaN window, and moments whose J02 triangle holds 5
    instead of 6 entries. Each must be refused: assert_aborts runs the call in a
    forked child and requires a nonzero exit status
    (abort_check.py explains both refusal paths).

    Arguments:
      none.

    Returns:
      nothing; a failed assertion fails the test.
    """
    values = inputs()
    for key, bad in (
        ('distance', np.zeros(shape=8)),
        ('dchi', np.ones(shape=7)),
        ('i11', np.ones(shape=(8, 2))),
        ('linear_power', -np.ones(shape=(8, 3))),
        ('transfer', np.ones(shape=(2, 2))),
        ('pair_window', np.full(shape=(2, 8), fill_value=np.nan)),
        ('moments', {'J11': np.ones(shape=(
            8,
            2,
            3,
        )),
                     'J02': np.ones(shape=(
                         8,
                         2,
                         5,
                     ))}),
    ):
        malformed = dict(values)
        malformed[key] = bad
        def attempt():
            count_matter_cross(**malformed)
        assert_aborts(attempt)
