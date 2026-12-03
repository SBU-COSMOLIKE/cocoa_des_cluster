"""Check cluster spectra and the halo moments integrated over the sample.

The compiled function covariance_cluster_spectra returns the Limber angular
spectra the Gaussian covariance needs for every pair of fields, from
tables supplied on radial nodes chi (transverse distance f_K):

  cluster x galaxy or source X:
    C_cX(l) = integral dchi/f_K^2 q_c W_X [b_c P(k) + P_1h,c(k)]
  cluster x cluster:
    C_cc'(l) = integral dchi/f_K^2 q_c b_c q_c' b_c' P(k)

with k = (l + 1/2)/f_K, q_c the normalized radial window of cluster
category c, b_c its selected bias, W_X a galaxy or lensing window, P the
nonlinear matter power and P_1h,c the one-halo cluster-matter power of the
selected halos. The one-halo term enters only for the lensing (source)
fields, and source spectra carry the spin factor of spin_factor below.

The supplied-table boundary projects cc/cg from biased matter power and
adds the selected halo profile only to cluster lensing. Polynomial examples
check those distinct terms with closed integrals; general supplied tables
check radial contraction, thread repeatability, units and output ownership.
These tests do not calibrate the survey's physical cluster model.

Run from the cocoa/Cocoa folder: python -m pytest
projects/des_cluster/tests/covariance/test_spectra_cluster.py
"""

from pathlib import Path
import sys
import numpy as np
from abort_check import assert_aborts
import pytest
from scipy.special import roots_legendre

project = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project/'interface'))

import cosmolike_des_cluster_interface as ci


def inputs(nnode=9):
    """Supply two cluster populations, two galaxies and one source field.

    Gauss-Legendre nodes on chi in [0.2, 0.8]; multipoles 2, 31.5 and 500;
    constant base windows 0.2 and 0.5 (the two galaxy fields, nlens = 2)
    and 0.8 (the source field); cluster windows q = 1/0.6, normalized over
    the interval width 0.6; biases 1.3 and 2.1; zero power and profile,
    which the tests fill. richness = [1, 0]: cluster 0 uses profile 1 and
    cluster 1 uses profile 0, so a swapped index would show.

    Arguments:
      nnode = number of radial nodes, a positive integer.

    Returns:
      a dict of the keyword arguments of covariance_cluster_spectra.
    """
    nodes, weights = roots_legendre(n=nnode)
    distance = 0.5+0.3*nodes
    ell = np.array([
        2.0,
        31.5,
        500.0,
    ])
    ncluster = 2
    return {
        'ell': ell,
        'distance': distance,
        'dchi': 0.3*weights,
        'base': np.repeat(
            np.array([
                [0.2],
                [0.5],
                [0.8],
            ]),
            nnode,
            axis=1,
        ),
        'window': np.full((ncluster, nnode), 1.0/0.6),
        'bias': np.repeat(
            np.array([[1.3], [2.1]]),
            nnode,
            axis=1,
        ),
        'power': np.zeros((len(ell), nnode)),
        'profile': np.zeros((
            2,
            len(ell),
            nnode,
        )),
        'richness': np.array([1, 0], dtype=np.int32),
        'nlens': 2,
    }


def spin_factor(ell):
    """Return the core harmonic source convention, separate from noise.

    sqrt((l - 1) l (l + 1) (l + 2))/(l + 1/2)^2 converts the Limber
    spectrum of a lensing convergence into that of the shear (spin-2)
    field, as the core's source spectra do; it tends to 1 at large l.

    Arguments:
      ell = multipoles, float array.

    Returns:
      the factor at each multipole, same shape as ell.
    """
    return np.sqrt((ell-1)*ell*(ell+1)*(ell+2))/(ell+0.5)**2


def test_one_halo_only_affects_cluster_lensing():
    """With P=0, a profile proportional to chi^2 integrates in closed form.

    P_1h = A chi^2 cancels 1/f_K^2, and q integrates to 1, so the cluster x
    source spectrum is 0.8 A times the spin factor; galaxy and
    cluster-cluster spectra stay zero. Multiplying the biases by 7 must
    change nothing: the bias multiplies the matter field around a halo, not
    the halo's own mass profile.

    Arguments:
      none.

    Returns:
      nothing; a failed assertion fails the test.
    """
    values = inputs()
    amplitude = np.array([[
        0.03,
        0.06,
        0.02,
    ], [
        0.08,
        0.09,
        0.07,
    ]])
    values['profile'] = amplitude[:, :, None]*values['distance']**2
    actual = ci.covariance_cluster_spectra(**values)

    # q integrates to one and P1h/chi^2 is constant. Only the source
    # window survives; bias must not multiply the halo's own mass profile.
    expected = np.zeros((
        3,
        2,
        3,
    ))
    for cluster, richness in enumerate(values['richness']):
        expected[:, cluster, 2] = (
            0.8*amplitude[richness]*spin_factor(ell=values['ell'])
        )
    np.testing.assert_allclose(
        actual['cluster_base'],
        expected,
        rtol=2.e-14,
    )
    np.testing.assert_array_equal(actual['cluster_cluster'], np.zeros((
        3,
        2,
        2,
    )))
    values['bias'] *= 7.0
    changed = ci.covariance_cluster_spectra(**values)
    np.testing.assert_array_equal(changed['cluster_base'], actual['cluster_base'])


def test_biased_power_closed_integral():
    """Without a profile, all cross pairs share the same biased matter field.

    P = A chi^2 cancels 1/f_K^2; the cross spectra become A b_c W_X (times
    the spin factor for the source field) and the cluster auto spectra
    A b_c b_c' / 0.6. rtol = 2e-14 allows rounding only (the quadrature is
    exact for these polynomials).

    Arguments:
      none.

    Returns:
      nothing; a failed assertion fails the test.
    """
    values = inputs()
    amplitude = np.array([
        0.03,
        0.06,
        0.02,
    ])
    values['power'] = amplitude[:, None]*values['distance']**2
    actual = ci.covariance_cluster_spectra(**values)
    bias = np.array([1.3, 2.1])
    base = np.array([
        0.2,
        0.5,
        0.8,
    ])
    expected_cross = amplitude[:, None, None]*bias[None, :, None]*base
    expected_cross[:, :, 2] *= spin_factor(ell=values['ell'])[:, None]

    # Both q factors are 1/0.6 and the interval width is 0.6. This
    # leaves 1/0.6 in cc; cg has only one normalized cluster window.
    expected_auto = amplitude[:, None, None]*np.outer(bias, bias)/0.6
    np.testing.assert_allclose(
        actual['cluster_base'],
        expected_cross,
        rtol=2.e-14,
    )
    np.testing.assert_allclose(
        actual['cluster_cluster'],
        expected_auto,
        rtol=2.e-14,
    )


@pytest.mark.parametrize('nnode', [
    1,
    6,
    9,
])
def test_units_threads_and_ownership(nnode):
    """General tables agree with NumPy, including odd pair and node tails.

    Random positive tables and signed profiles (fixed seed) are compared
    with matrix products written in NumPy (@ is the matrix product), and
    every output must repeat bit for bit at 1, 2, 4 and 8 OpenMP threads
    (.view(np.uint64) compares raw 64-bit patterns). A length rescaling by
    3000 (close to c/H0 in Mpc/h) must leave the dimensionless spectra
    unchanged, and a later call must not change an earlier result.

    Arguments:
      nnode = number of radial nodes, set by @pytest.mark.parametrize,
              which runs the test once per listed value.

    Returns:
      nothing; a failed assertion fails the test.

    Side effects:
      sets the OpenMP thread count of the compiled library.
    """
    values = inputs(nnode=nnode)
    rng = np.random.default_rng(seed=710)
    values['power'] = rng.uniform(
        0.01,
        0.03,
        size=(3, nnode),
    )
    values['profile'] = rng.uniform(
        -0.001,
        0.004,
        size=(
            2,
            3,
            nnode,
        ),
    )
    values['base'] *= rng.uniform(
        0.5,
        1.5,
        size=(3, nnode),
    )
    values['bias'] *= rng.uniform(
        0.5,
        1.5,
        size=(2, nnode),
    )
    measure = values['dchi']/values['distance']**2
    qb = values['window']*values['bias']
    expected_cross = np.empty((
        3,
        2,
        3,
    ))
    expected_auto = np.empty((
        3,
        2,
        2,
    ))
    for index in range(3):
        expected_auto[index] = (qb*measure*values['power'][index]) @ qb.T
        expected_cross[index] = (qb*measure*values['power'][index]) @ values['base'].T
        for cluster, richness in enumerate(values['richness']):
            own = values['window'][cluster]*values['profile'][richness, index]
            expected_cross[index, cluster, 2] += np.sum(
                own*values['base'][2]*measure
            )
        expected_cross[index, :, 2] *= spin_factor(ell=values['ell'][index])

    baseline = None
    for threads in (
        1,
        2,
        4,
        8,
    ):
        ci.set_omp_threads(n=threads)
        actual = ci.covariance_cluster_spectra(**values)
        np.testing.assert_allclose(
            actual['cluster_base'],
            expected_cross,
            rtol=2.e-14,
        )
        np.testing.assert_allclose(
            actual['cluster_cluster'],
            expected_auto,
            rtol=2.e-14,
        )
        if baseline is None:
            baseline = actual
        for key in actual:
            np.testing.assert_array_equal(
                actual[key].view(np.uint64),
                baseline[key].view(np.uint64),
            )

    # Changing the numerical length unit must cancel between dchi/f_K^2,
    # two windows and the volume dimension of each power spectrum.
    converted = dict(values)
    factor = 3000.0
    for key in ('distance', 'dchi'):
        converted[key] = values[key]*factor
    for key in ('base', 'window'):
        converted[key] = values[key]/factor
    for key in ('power', 'profile'):
        converted[key] = values[key]*factor**3
    actual = ci.covariance_cluster_spectra(**converted)
    for key in actual:
        np.testing.assert_allclose(
            actual[key],
            baseline[key],
            rtol=2.e-14,
        )
    saved = baseline['cluster_base'].copy()
    values['profile'] *= 2.0
    ci.covariance_cluster_spectra(**values)
    np.testing.assert_array_equal(baseline['cluster_base'], saved)


def test_invalid_inputs_raise_before_c():
    """Malformed array shapes, domains and profile indices raise Python errors.

    Each case replaces one input of a copy of the valid inputs: a multipole
    below 2, a zero distance, negative radial weights, a power table with 2
    instead of 3 multipoles, a profile with 8 instead of 9 nodes, a NaN
    bias, a richness index past the two profiles, and nlens = 4 for 3 base
    fields. Each must be refused: assert_aborts runs the call in a
    forked child and requires a nonzero exit status
    (abort_check.py explains both refusal paths).

    Arguments:
      none.

    Returns:
      nothing; a failed assertion fails the test.
    """
    values = inputs()
    for key, bad in (
        ('ell', np.array([
            1.0,
            2.0,
            3.0,
        ])),
        ('distance', np.zeros(9)),
        ('dchi', -values['dchi']),
        ('power', np.zeros((2, 9))),
        ('profile', np.zeros((
            2,
            3,
            8,
        ))),
        ('bias', np.full((2, 9), np.nan)),
        ('richness', np.array([0, 2], dtype=np.int32)),
        ('nlens', 4),
    ):
        malformed = dict(values)
        malformed[key] = bad
        def attempt():
            ci.covariance_cluster_spectra(**malformed)
        assert_aborts(attempt)


# Selected halo integrals, independent of a chosen mass-function fit.
#
# The compiled function covariance_cluster_moments sums, over halo mass
# samples m, the quantities the cluster covariance needs for each state a
# (a redshift node) and observed category s (a richness bin):
#
#   density        = sum_m w            biased_density = sum_m w b
#   J01            = sum_m w p_K        J11            = sum_m w b p_K
#   J02            = sum_m w p_K p_Q    (pairs K <= Q of the wavenumbers)
#   J03_KKQ, J03_KQQ = sum_m w p_K p_Q p_K, sum_m w p_K p_Q p_Q
#
# with w[a, s, m] the mass function times the probability that a halo of
# mass m is observed in category s times the quadrature weight (a number
# density), b[a, m] the halo bias and p[a, k, m] the halo profile in
# Fourier space times M/rho (a volume). A halo is observed in at most one
# category, so its selection probability enters each moment once, however
# many profile factors (legs) of the same halo the moment holds.
#
# Closed polynomial integrals check profile powers, bias and selection
# normalization. Independent NumPy contractions exercise general signed
# profiles. These are algebra and units tests, not survey calibration.
#
# Run from the cocoa/Cocoa folder: python -m pytest
# projects/des_cluster/tests/covariance/test_spectra_cluster.py

def reference(
    weight,  # float [state, selection, mass], selected number weights
    bias,  # float [state, mass], halo bias
    profile,  # float [state, k, mass], profile times M/rho
):
    """Evaluate each mass integral by independent NumPy tensor sums.

    np.einsum writes a sum over array indices as a string: each letter
    names an axis, and a letter absent after "->" is summed, so
    'asm,am->as' is sum_m weight[a,s,m] bias[a,m].

    Arguments:
      weight  = float [state, selection, mass], selected number weights.
      bias    = float [state, mass], halo bias.
      profile = float [state, k, mass], profile times M/rho.

    Returns:
      a dict with the keys of covariance_cluster_moments: density and
      biased_density [state, selection]; J01 and J11 [state, selection,
      k]; J02, J03_KKQ and J03_KQQ [state, selection, k(k+1)/2].
    """
    (
        na,
        nselection,
        nmass,
    ) = weight.shape
    nk = profile.shape[1]
    first, second = np.triu_indices(n=nk)
    # a=state, s=selection, m=mass, k=profile and p=triangular pair.
    density = np.stack((weight.sum(axis=2),
                        np.einsum(
                            'asm,am->as',
                            weight,
                            bias,
                        )))
    single = np.stack(
        (
            np.einsum(
                'asm,akm->ask',
                weight,
                profile,
            ),
            np.einsum(
                'asm,am,akm->ask',
                weight,
                bias,
                profile,
            ),
        ),
    )
    product = profile[:, first]*profile[:, second]
    pair = np.stack(
        (
            np.einsum(
                'asm,apm->asp',
                weight,
                product,
            ),
            np.einsum(
                'asm,apm,apm->asp',
                weight,
                product,
                profile[:, first],
            ),
            np.einsum(
                'asm,apm,apm->asp',
                weight,
                product,
                profile[:, second],
            ),
        ),
    )
    return {
        'density': density[0],
        'biased_density': density[1],
        'J01': single[0],
        'J11': single[1],
        'J02': pair[0],
        'J03_KKQ': pair[1],
        'J03_KQQ': pair[2],
    }


def test_closed_polynomial_integrals_and_selection_partition():
    """A probabilistic bin enters once, not once per same-halo leg.

    Mass samples x in [1, 2] (8 Gauss-Legendre nodes, exact for these
    polynomials), bias b = x and profiles p_k = a_k x with amplitudes
    1, 2 and -0.5. Two observed categories select every mass with
    probabilities 0.25 and 0.75: their true-mass ranges overlap entirely,
    yet each moment carries its probability once (not squared in J02 or
    cubed in J03), and the two categories summed recover the unselected
    integral. rtol = 2e-14 allows rounding only.

    Arguments:
      none.

    Returns:
      nothing; a failed assertion fails the test.
    """
    nodes, measure = roots_legendre(n=8)
    mass = 1.5+0.5*nodes
    measure = 0.5*measure
    fraction = np.array([0.25, 0.75])
    amplitude = np.array([
        1.0,
        2.0,
        -0.5,
    ])
    values = {
        'weight': np.ascontiguousarray(fraction[None, :, None]*measure),
        'bias': np.ascontiguousarray(mass[None, :]),
        'profile': np.ascontiguousarray(amplitude[None, :, None]*mass),
    }
    actual = ci.covariance_cluster_moments(**values)
    # Integrals over x in [1,2]: int 1=1, int x=3/2, int x^2=7/3,
    # int x^3=15/4. Here b=x and p_k=amplitude_k*x.
    expected_density = np.stack((fraction, 1.5*fraction))[:, None, :]
    expected_single = np.stack(
        (
            1.5*fraction[:, None]*amplitude,
            (7.0/3.0)*fraction[:, None]*amplitude,
        ),
    )[:, None, :, :]
    first, second = np.triu_indices(n=3)
    product = amplitude[first]*amplitude[second]
    expected_pair = np.stack(
        (
            (7.0/3.0)*fraction[:, None]*product,
            (15.0/4.0)*fraction[:, None]*product*amplitude[first],
            (15.0/4.0)*fraction[:, None]*product*amplitude[second],
        ),
    )[:, None, :, :]
    for key, expected in (
        ('density', expected_density[0]),
        ('biased_density', expected_density[1]),
        ('J01', expected_single[0]),
        ('J11', expected_single[1]),
        ('J02', expected_pair[0]),
        ('J03_KKQ', expected_pair[1]),
        ('J03_KQQ', expected_pair[2]),
    ):
        np.testing.assert_allclose(
            actual[key],
            expected,
            rtol=2.e-14,
        )

    # A partition of observed categories recovers the unselected integral.
    # The true-mass ranges overlap entirely; that does not square S_i.
    united = dict(values)
    united['weight'] = np.ascontiguousarray(measure[None, None, :])
    union_result = ci.covariance_cluster_moments(**united)
    for key in actual:
        np.testing.assert_allclose(
            actual[key].sum(axis=1, keepdims=True),
            union_result[key],
            rtol=2.e-14,
        )


@pytest.mark.parametrize('nk,nmass', [
    (1, 1),
    (2, 6),
    (3, 9),
    (5, 257),
])
def test_signed_profiles_threads_units_and_ownership(
    nk,  # number of wavenumbers, set by @pytest.mark.parametrize
    nmass,  # number of mass samples, set by @pytest.mark.parametrize
):
    """Odd/even tails preserve each ordered integral at 1/2/4/8 workers.

    Random positive weights and biases and signed profiles (fixed seed)
    are compared with the NumPy reference, and every output must repeat
    bit for bit at 1, 2, 4 and 8 OpenMP threads (.view(np.uint64) compares
    raw 64-bit patterns). The (nk, nmass) sizes mix single, even and odd
    lengths, so the paired and the leftover samples of the C loops are
    both exercised. A length rescaling by 3000 (close to c/H0 in Mpc/h)
    must scale each output by its dimension, and a later call with other
    inputs must not change an earlier result (each call owns its arrays).

    Arguments:
      nk    = number of wavenumbers, set by @pytest.mark.parametrize.
      nmass = number of mass samples, set by @pytest.mark.parametrize.

    Returns:
      nothing; a failed assertion fails the test.

    Side effects:
      sets the OpenMP thread count of the compiled library.
    """
    rng = np.random.default_rng(seed=1017)
    values = {
        'weight': rng.uniform(
            0.01,
            0.1,
            size=(
                2,
                3,
                nmass,
            ),
        ),
        'bias': rng.uniform(
            0.3,
            2.5,
            size=(2, nmass),
        ),
        'profile': rng.uniform(
            -0.5,
            2.0,
            size=(
                2,
                nk,
                nmass,
            ),
        ),
    }
    expected = reference(**values)
    baseline = None
    for threads in (
        1,
        2,
        4,
        8,
    ):
        ci.set_omp_threads(n=threads)
        actual = ci.covariance_cluster_moments(**values)
        for key in actual:
            np.testing.assert_allclose(
                actual[key],
                expected[key],
                rtol=2.e-14,
                atol=1.e-14,
            )
        if baseline is None:
            baseline = actual
        for key in actual:
            np.testing.assert_array_equal(
                actual[key].view(np.uint64),
                baseline[key].view(np.uint64),
            )

    # A length conversion sends dn -> dn/f^3 and M/rho -> f^3 M/rho.
    # Abundances, one-, two- and three-profile moments scale differently:
    # as f^-3, f^0, f^3 and f^6.
    factor = 3000.0
    converted = dict(values)
    converted['weight'] = values['weight']/factor**3
    converted['profile'] = values['profile']*factor**3
    changed = ci.covariance_cluster_moments(**converted)
    for key in ('density', 'biased_density'):
        np.testing.assert_allclose(
            changed[key]*factor**3,
            baseline[key],
            rtol=2.e-14,
        )
    for key in ('J01', 'J11'):
        np.testing.assert_allclose(
            changed[key],
            baseline[key],
            rtol=2.e-14,
            atol=1.e-14,
        )
    for key, power in (
        ('J02', 3),
        ('J03_KKQ', 6),
        ('J03_KQQ', 6),
    ):
        np.testing.assert_allclose(
            changed[key]/factor**power,
            baseline[key],
            rtol=2.e-14,
            atol=1.e-14,
        )
    saved = baseline['J02'].copy()
    values['profile'] *= 2.0
    ci.covariance_cluster_moments(**values)
    np.testing.assert_array_equal(baseline['J02'], saved)



def test_empty_selection_and_input_guards():
    """An empty population is zero; malformed inputs fail before C starts.

    Each malformed case replaces one input of a copy of the valid inputs:
    a negative weight, no selection category, a weight without the state
    axis, a bias with the wrong number of masses, a NaN bias, a profile
    with the wrong number of states or masses, an infinite profile. Each must be refused: assert_aborts runs the call in a
    forked child and requires a nonzero exit status
    (abort_check.py explains both refusal paths).

    Arguments:
      none.

    Returns:
      nothing; a failed assertion fails the test.
    """
    values = {
        'weight': np.zeros(shape=(
            1,
            2,
            3,
        )),
        'bias': np.ones(shape=(1, 3)),
        'profile': np.ones(shape=(
            1,
            2,
            3,
        )),
    }
    for value in ci.covariance_cluster_moments(**values).values():
        np.testing.assert_array_equal(value, np.zeros_like(value))
    for key, bad in (
        ('weight', -np.ones(shape=(
            1,
            2,
            3,
        ))),
        ('weight', np.zeros(shape=(
            1,
            0,
            3,
        ))),
        ('weight', np.zeros(shape=(2, 3))),
        ('bias', np.ones(shape=(1, 2))),
        ('bias', np.full(shape=(1, 3), fill_value=np.nan)),
        ('profile', np.ones(shape=(
            2,
            2,
            3,
        ))),
        ('profile', np.ones(shape=(
            1,
            2,
            4,
        ))),
        ('profile', np.full(shape=(
            1,
            2,
            3,
        ), fill_value=np.inf)),
    ):
        malformed = dict(values)
        malformed[key] = bad
        def attempt():
            ci.covariance_cluster_moments(**malformed)
        assert_aborts(attempt)


@pytest.mark.parametrize('layout', [
    'fortran',
    'sliced',
    'readonly',
])
def test_named_armadillo_moments_preserve_notebook_inputs(layout):
    """Named matrices/cubes retain physical axes under notebook conversions.

    The binding converts numpy arrays into Armadillo matrices (2D) and
    cubes (3D). Notebook arrays arrive in three awkward forms, one per
    parametrized run: column-major copies (order='F'), strided views that
    take every second element of a larger array, and read-only arrays.
    Each must give the NumPy reference result with the axes in their
    physical order, and none may be modified.

    Arguments:
      layout = "fortran", "sliced" or "readonly", set by
               @pytest.mark.parametrize.

    Returns:
      nothing; a failed assertion fails the test.
    """
    rng = np.random.default_rng(seed=762)
    values = {
        'weight': rng.uniform(
            0.1,
            0.4,
            size=(
                2,
                3,
                5,
            ),
        ),
        'bias': rng.uniform(
            0.5,
            2.0,
            size=(2, 5),
        ),
        'profile': rng.normal(size=(
            2,
            4,
            5,
        )),
    }
    expected = reference(**values)
    for key, array in values.items():
        if 'fortran' == layout:
            values[key] = np.array(
                array,
                order='F',
                copy=True,
            )
        elif 'sliced' == layout:
            # a parent array twice as long on every axis; the slice ::2 on
            # each axis picks every second element, and view[...] = array
            # writes the values through the view into the parent
            shape = tuple(2*size for size in array.shape)
            parent = np.zeros(shape=shape)
            selection = tuple(slice(
                None,
                None,
                2,
            ) for size in array.shape)
            view = parent[selection]
            view[...] = array
            values[key] = view
        else:
            array.setflags(write=False)
    saved = {}
    for key, array in values.items():
        saved[key] = array.copy()
    actual = ci.covariance_cluster_moments(**values)
    for key, result in actual.items():
        np.testing.assert_allclose(
            result,
            expected[key],
            rtol=2.e-14,
        )
        assert 3 >= result.ndim
    for key, array in values.items():
        np.testing.assert_array_equal(array, saved[key])
