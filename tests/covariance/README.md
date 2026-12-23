# Covariance tests

## Table of contents

1. [Overview of the tests](#the_tests)
2. [Running the tests](#running)
3. [How much does the covariance change the forecast?](#convergence)
4. [Which errors can the component tests catch?](#checks)
5. [Cluster-specific checks](#covariance_checks)
6. [What each test file checks](#test_files)
7. [Reading a run and resuming it](#records)

## Overview of the tests <a name="the_tests"></a>

These tests measure how numerical errors in the 6×2pt+N
covariance change the cosmological constraints, with one set of
derivatives and the same simulated noise; the
[data-vector tests](../data_vector/README.md) measure errors in the
mean prediction. The shared test units README of Cosmolike Core,
section "Covariance tests" (in this guide, the shared section),
explains the method; the results are advisory, and no threshold
selects a setting.

## Running the tests <a name="running"></a>

First compile the project with covariance support
([build instructions](../../covariance/README.md#command_line)). Run the
commands of the shared test units README of Cosmolike Core, section
"Running the covariance tests", with `COCOA_PROJECT=des_cluster`.

The runs write into the project's `projects/des_cluster/chains/` folder;
the paths below start at `chains/`. On a cluster, follow the
shared test units README of Cosmolike Core, FAQ "How do I run the
covariance tests on a cluster?", with the same key. This project's [UofA example](run_uofa.sbatch) asks for one
node of the `high_priority` partition for five hours: ten MPI ranks with
nine threads each, five per socket, compute the derivatives, and two
ranks with 45 threads each build the matrices.

## How much does the covariance change the forecast? <a name="convergence"></a>

### Hold the data-vector derivatives fixed

The [accuracy driver](check_accuracy.py) computes the full 6×2pt+N
derivative matrix once, in 42 columns, at the **Highest** setting of the
[data-vector Fisher ladder](../check_fom_convergence.py), with both
non-Limber early exits off (Table 1).

**Table 1.** The settings of the fixed data-vector derivatives.

| Setting | Value |
| --- | ---: |
| CosmoLike `accuracyboost` | 3 |
| CosmoLike `integration_accuracy` | 2 |
| CosmoLike `nonlimber_accuracyboost` | 32 |
| CAMB `AccuracyBoost` | 3 |
| CAMB `k_per_logint` | 75 |

The [6×2pt+N benchmark](../fisher_reference/w0wa/benchmark.yaml) has a
neutrino mass of 0.06 eV and varies both dark-energy coordinates around
ΛCDM. The [production covariance](../../covariance/README.md) uses its
own fiducial, with massless neutrinos and zero intrinsic alignment. The
shared section, "Holding the data-vector derivatives fixed", explains why
only the relative FoM changes measure numerical accuracy.

### Which numerical settings change?

The [profile reader](accuracy_profiles.py) starts with the
[6×2pt+N MCMC configuration](../baseline_yamls/mcmc/EXAMPLE_MCMC5.yaml)
and reconstructs the combined raised-control case in the
[measured diagnostic](../data_vector/figures/accuracy_diagnostic/diagnostic.json).
It checks the diagnostic's named case and its actual controls against the
MCMC configuration and case overrides. Midpoint has no data-vector
accuracy measurement of its own.

**Table 2.** The three inputs share the production joint survey, noise and
[base integration settings](../../covariance/default.yaml). Only the
Gaussian radial rule changes among the quadrature rules. The two boosts
in the first and last parts of the table act on different codes.

| Setting | MCMC | Midpoint | Postprocessing |
| --- | ---: | ---: | ---: |
| Shared core table factor `core_accuracyboost` | 1 | 2 | 3 |
| Gaussian radial level `integration_accuracy_limber` | 1 | 2 | 3 |
| Gaussian nodes per radial panel | 128 | 256 | 512 |
| Halo level `integration_accuracy_halo`, inherited | 0 | 0 | 0 |
| Signal cutoff `ell_max` | 75,000 | 137,500 | 200,000 |
| Data-vector exclusive non-Limber cap | 150 | 150 | 150 |
| Covariance last corrected multipole `nonlimber_lmax` | 149 | 149 | 149 |
| FFTLog distance factor `nonlimber_accuracyboost` | 1 | 2 | 4 |
| FFTLog distance samples | 4,097 | 8,193 | 16,385 |
| CAMB `AccuracyBoost` | 1.05 | 1.525 | 2 |
| CAMB `k_per_logint` | 10 | 30 | 50 |
| CAMB input `kmax` in inverse Mpc | 10 | 30 | 50 |
| Likelihood `kmax_boltzmann` in inverse Mpc | 10 | 25 | 40 |
| Effective CAMB range in inverse Mpc | 10 | 50 | 120 |

**How to read Table 2.** Accuracy increases from left to right. The last
five rows set the CAMB calculation and the rows above them the CosmoLike
one; the shared section, "The three profiles and the halo refinements",
says what each control does.

One Gaussian radial rule serves every galaxy, cluster and shear pair; the covariance has no separate shear,
galaxy–shear, clustering or cluster-pair multiplier. The non-Limber
correction runs to multipole 149 in all three profiles. At Midpoint,
CAMB computes the power spectrum to `max(30, 25 × 2) = 50` inverse Mpc:
the larger of the input `kmax` and `kmax_boltzmann` times the table
boost.

The joint cluster survey is a real-space calculation. The cluster
interface does not expose covariance SVD bindings; the Fourier profile
scan requires those bindings and stops before matrix construction. The
optical component tests still exercise Fourier projection through the
galaxy–shear adapter.

### How much does the halo quadrature matter?

Two more covariances repeat Postprocessing with only
`integration_accuracy_halo` raised; the shared section, "The three
profiles and the halo refinements", says what this control refines.

**Table 3.** The halo check reuses the Postprocessing matrix from Table 2
and adds two finer integration rules.

| Matrix | Halo level | Nodes per radial, mass and tree panel | Tree panels |
| --- | ---: | ---: | ---: |
| `postprocessing` | 0 | 96 | 20 |
| `halo_128` | 1 | 128 | 21 |
| `halo_256` | 2 | 256 | 22 |

### Check the covariance before solving

The real-space matrix has 2,812 entries in the native `ss`, `gs`, `gg`,
`cg`, `N`, `cc`, `cs` order. Twelve of them are counts, inserted after
`cg`; the other 2,800 are two-point entries in 20 angular bins. The
[6×2pt+N mask](../../data/des_cluster_y6_6x2ptN.mask) retains 1,429
entries, including all 12 counts. The last angular bin of each of the
48 localized cluster-lensing profiles vanishes by construction. The
test checks that the mask excludes these structural null rows, verifies
the native row and bin identities, and maps the retained indices into
the 2,764 defined rows before solving.

The matrix checks of the shared section, "Checking the covariance before
solving", apply to the total on the 2,764 defined rows and to the
retained submatrix. A nonpositive mode in the total stops the test.

### Read the FoM comparison

The run reports the signed changes of the three FoMs that the shared
section, "Reading the FoM comparison", defines: $`(w_0,w_a)`$, and
$`(10^9A_s,\Omega_m)`$ with dark energy free and in ΛCDM. A run writes
them for the six pairs of covariances, with the largest change of a
marginalized error, to `convergence.md` and `convergence.json` in its
folder.

### Would the same data pass a goodness-of-fit check?

Every covariance scores the same Gaussian mocks, drawn from
Postprocessing. The reference $`\chi^2`$ distribution has 1,429 degrees
of freedom, one per retained entry. The shared section, "The
goodness-of-fit comparison", defines the statistic, the probability to
exceed (PTE) and the component replacements, which look for changes of
G, SSC and cNG that cancel in the total.

## Which errors can the component tests catch? <a name="checks"></a>

The optical component tests check single covariance terms on small test
surveys. The shared section, "Which errors can the component tests
catch?", pairs each of those test files with the error it catches. They
use the DES compiled interface and a two-bin test survey, and do not
replace the joint tests of Table 4. Tables 2 and 3 use the full joint
survey and its likelihood mask.

## Cluster-specific checks <a name="covariance_checks"></a>

**Table 4.** The cluster components and joint assembly have separate checks.

| Check | Purpose |
| --- | --- |
| Joint native layout | Match the likelihood's seven block starts and sizes, retain all 12 counts, exclude 48 Y null rows and map 1,429 selected entries into the defined covariance. |
| Joint Gaussian and halo rules | Refine the Gaussian radial rule independently of the halo rule and check unchanged cluster counts and field geometry on a small joint forecast. |
| Count shell volumes | Compare mean counts and count SSC with closed polynomial integrals. |
| Counts–two-point SSC | Check the cancellation of radial distance factors and shared-mode positivity. |
| Units and transforms | Change the length unit and transform the two-point observable while preserving the covariance. |
| Count component boundaries | Check odd array lengths, bitwise 1/2/4/8-thread repeatability, owned outputs and rejected invalid inputs. |
| Cluster one-halo projection | Verify that the own-halo profile contributes only to cluster lensing, without an extra halo bias. |
| Cluster biased-power projection | Compare all cluster–galaxy and cluster–cluster pairs with closed radial integrals. |
| Cluster spectrum contraction | Compare supplied tables with independent NumPy sums, including odd node and pair counts. |
| Cluster spectrum units | Change length units while preserving all angular spectra. |
| Cluster spectrum threading | Check bitwise repeatability at one, two, four and eight threads. |
| Cluster spectrum boundaries | Check owned outputs and rejection of malformed shapes, domains and richness indices. |
| Selected mass moments | Compare one-, two- and three-profile integrals with closed polynomials and independent NumPy sums. |
| Selection probabilities | Check that membership occurs once per shared halo and that a partition of categories recovers the unselected integral. |
| Mass-moment units and threading | Check distinct length dimensions, signed profiles, odd/even grids, bitwise 1/2/4/8-thread results, ownership and input guards, and Fortran-ordered, sliced and read-only notebook inputs. |
| Non-SSC count–matter terms | Compare closed radial integrals and exact Poisson-count expectations, including the two-halo factor of two and cancellation of survey volume. |
| Cluster-lensing localization | Check exact angular polynomials, every joint cross block, known last-bin null modes and bitwise 1/2/4/8-thread propagation. |
| Physical halo samples | Compare the covariance mass samples with scalar halo readers and the fixed-amplitude Tinker formula, including both HMF modes and the redshift-fit boundary; check the selected-profile response by perturbing one shell's halo abundance. |
| Joint survey preparation | Check the DES count insertion, richness ordering, absolute versus normalized windows and every field spectrum across memory-block boundaries. |
| Joint forecast | Check all six two-point families and counts, identical notebook and CLI results, one/eight-thread repeatability, Y propagation, defined null modes, positivity, saved model limits (non-Limber with RSD by default), and the rejection of intrinsic-alignment Gaussian requests and of RSD without non-Limber spectra. |
| Non-Limber cluster spectra | Compare the FFTLog correction of a cluster auto spectrum, with and without RSD, with direct spherical-Bessel sums; require the galaxy and source rows to equal the galaxy forecast's correction; check that the Gaussian model changes G only (SSC, cNG and the counts unchanged) and that the total stays positive definite. |

The joint grid and mask checks are in
[test_joint_profiles.py](test_joint_profiles.py) and
[test_fom_mask.py](test_fom_mask.py).

[test_fom_mask.py](test_fom_mask.py) also holds three amplitude checks.
Each compares the assembled covariance with an independent assembly of
the same terms: the Gaussian term (G), the super-sample covariance (SSC)
and the connected non-Gaussian term (cNG).

- `test_assembled_survey_amplitudes`: a synthetic two-bin survey through
  the compiled interface, in Fourier and real space. G, SSC, cNG, the
  total, the signal and, in real space, the pair area of each angular
  bin, which normalizes the noise term, must agree.
- `test_project_fourier_forecast_area_and_signal`: the galaxy adapter
  ([des_cluster_covariance.py](../../covariance/des_cluster_covariance.py)).
  Its forecast area must equal 4143 deg² to a relative $`10^{-12}`$, and
  the band-averaged signal and the Gaussian term of a cosmic-shear, a
  galaxy–shear and a galaxy-clustering row must match the closed
  formulas.
- `test_assembled_cluster_amplitudes`: the joint adapter
  ([des_cluster_joint_covariance.py](../../covariance/des_cluster_joint_covariance.py)).
  One cluster–galaxy, one cluster–cluster and one cluster–shear row and
  one count are rebuilt from shell quantities: G, SSC, cNG, the total
  and the signals.

The cluster check is a controlled test: the counts and the two-point
statistics share one spherical cap of 4143 deg², with no mask spectrum,
pair correlation or cluster area table. With one footprint, the
count–two-point SSC is consistent by construction. The check does not
cover counts whose footprint differs from the two-point footprint, the
pending two-footprint case; for that case
[test_footprint_inputs.py](test_footprint_inputs.py) still requires the
SSC approximation to fail when the Cauchy–Schwarz bound is violated.

Use the [covariance notebook](../../EXAMPLE_EVALUATE_COVARIANCE.ipynb)
for full matrices and numerical refinement. Subset positivity alone does
not establish full-matrix positivity or parameter-error convergence.

## What each test file checks <a name="test_files"></a>

- `test_counts.py` checks the supplied-abundance component and the
  non-SSC count–matter cross block. It does not validate a cluster
  mass–richness relation, cover discrete cluster partners or generate
  the complete cluster $`6\times2\mathrm{pt}+N`$ covariance.
- `test_spectra_cluster.py` checks the all-pairs Limber projection and
  selected mass integrals with explicit profiles and weights. Its finite
  input tables do not certify a full cluster covariance or its survey
  accuracy.
- `test_transform_cluster.py` checks the propagation of the mean model's
  angular localization through a supplied covariance. It retains the
  known zero final angular bin and does not replace the physical scale
  selection.
- `test_halo_samples_cluster.py` checks covariance-owned sampling of the
  initialized halo and richness model. It shares the physical halo
  readers with production and therefore tests sampling and
  normalization, rather than independently calibrating those fits.
- `test_survey_cluster.py` checks the shared cluster preparation helpers
  with analytic catalog inputs and independent NumPy projection. The
  smaller layout check verifies that excluding a measured galaxy–shear
  row does not change the internal field identities.
- `test_joint_forecast.py` assembles all joint blocks with five angular
  bins and small integration grids. It checks the stated
  biased-tracer/SSC-count approximation, not the omitted discrete-halo
  terms or DES accuracy.

The [data-vector tests](../data_vector/README.md) check likelihood signals
and stored reference values separately. No stored covariance or reference
value is replaced by this test.

`test_footprint_inputs.py` checks three optional footprint inputs: the
angular power spectrum of the survey mask (`mask_cl`), the measured
fraction of galaxy pairs the footprint keeps in each angular bin
(`mask_pair_correlation`), and the survey area of the cluster counts as a
function of redshift (`cluster_area_table`). The full sky gives an
analytic check of the pair-area normalization, and two antipodal caps
give a footprint in two pieces with the same area as one cap.

Small physical forecasts then compare count means, Poisson noise, SSC
(super-sample covariance) blocks, the notebook and production bindings,
and the saved input settings. The count-two-point SSC assumes that the
counts and the two-point statistics share the long-mode variance of the
two-point footprint. That is a valid covariance only when the counts'
own variance is at least as large (the Cauchy-Schwarz bound), so a case
that violates it must fail. These tests check the implementation, not
survey convergence or the accuracy of the assumed cross-window model.

## Reading a run and resuming it <a name="records"></a>

Each run keeps its records in `chains/covariance_tests/<run>`; the FoM
and goodness-of-fit results are in `convergence.md` and
`convergence.json` there. Run the commands of the shared test units
README of Cosmolike Core, section "Reading a run and resuming it", with
`COCOA_PROJECT=des_cluster`.
