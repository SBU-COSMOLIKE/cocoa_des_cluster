# Covariance tests

These tests require the optional covariance build. Follow the
[project build instructions](../../README.md#computing_covariances): unset
`IGNORE_COSMOLIKE_DES_CLUSTER_COVARIANCE` after activating Cocoa and rebuild.
With the default data-vector-only build this sector reports skips; the
separate `tests/data_vector` sector remains available.

These checks exercise this project's galaxy/shear forecast adapter and
compiled covariance bindings. They use the project's redshift files and
catalog inputs, with small numerical grids and three measured rows.
Separate count-response tests use analytic shell integrals and do not
require a selected halo-population model. Cluster spectrum tests project
supplied windows and profiles, independently of the survey model tables.

# Table of contents

1. [Running the covariance tests](#running_tests)
2. [What the checks cover](#covariance_checks)
3. [What each test file checks](#test_files)

## Running the covariance tests <a name="running_tests"></a>

These steps assume Cocoa is installed, `conda activate cocoa` has been run,
the shell is Bash and the current folder is `cocoa/Cocoa`.

**Step :one:**: activate Cocoa's private Python environment.

    source start_cocoa.sh

**Step :two:**: enable the installed project.

    unset IGNORE_COSMOLIKE_DES_CLUSTER_CODE
    unset IGNORE_COSMOLIKE_DES_CLUSTER_COVARIANCE
    source projects/des_cluster/scripts/compile_des_cluster.sh

**Step :three:**: run the covariance checks.

    python -m pytest projects/des_cluster/tests/covariance

## What the checks cover <a name="covariance_checks"></a>

| Check | Purpose |
| --- | --- |
| Project layout | Verify the full angular and Fourier vector lengths from the measured row map. |
| Accuracy refinement | At accuracy boost 2, keep the measurement bins, mass panels and 96-node quadrature fixed while the power refinement goes from 8 to 16 and the non-Gaussian multipole grid grows; integration level 1 alone selects 128 nodes. |
| Real-space components | Check finite, symmetric G, SSC, cNG and total matrices, with total = G + SSC + cNG, for a measured subset. |
| Fourier components | Check the same properties for bandpowers. |
| Notebook and CLI bindings | Require identical G, SSC, cNG, total and signal from the notebook bindings and the production bindings. |
| Thread repeatability | Compare every component bitwise with one and eight OpenMP threads. |
| Positive total | Check variance positivity for every direction of the tested subset. |
| Output archive | Read arrays and resolved survey metadata without pickle. |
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

The [shared component tests](https://github.com/CosmoLike/cocoa_lsst_y1/blob/main/tests/covariance/README.md)
contain independent algebra and projection references. This project check
covers its binding and inputs; it does not duplicate those references.
Use the [covariance notebook](../../EXAMPLE_EVALUATE_COVARIANCE.ipynb)
for full matrices and numerical refinement. Subset positivity alone does
not establish full-matrix positivity or parameter-error convergence.

## What each test file checks <a name="test_files"></a>

`test_counts.py` checks the supplied-abundance component. It does not
validate a cluster mass–richness relation or generate the complete
cluster $`6\times2\mathrm{pt}+N`$ covariance.
`test_spectra_cluster.py` checks the all-pairs Limber projection. Its
mean-spectrum model and finite input tables do not certify a full
cluster covariance or its survey accuracy.
`test_moments_cluster.py` checks selected mass integrals with explicit
input profiles and weights. It does not choose the mass function,
selection response or angular normalization of a full cluster forecast.
`test_counts_matter_cross.py` checks the non-SSC count–matter cross block;
it does not cover discrete cluster partners or a full joint generator.
`test_transform_cluster.py` checks the propagation of the mean model's
angular localization through a supplied covariance. It retains the known
zero final angular bin and does not replace the physical scale selection.
`test_halo_samples_cluster.py` checks covariance-owned sampling of the
initialized halo and richness model. It shares the physical halo readers
with production and therefore tests sampling and normalization, rather
than independently calibrating those fits.
`test_survey_cluster.py` checks the shared cluster preparation helpers with
analytic catalog inputs and independent NumPy projection. The smaller
layout check verifies that excluding a measured galaxy–shear row does not
change the internal field identities.
`test_joint_forecast.py` assembles all joint blocks with five angular bins
and small integration grids. It checks the stated biased-tracer/SSC-count
approximation, not the omitted discrete-halo terms or DES accuracy.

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
