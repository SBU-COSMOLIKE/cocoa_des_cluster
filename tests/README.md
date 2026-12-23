# Tests

The DES cluster tests and optional studies are organized as follows.

- [Data-vector and likelihood checks](data_vector/README.md) cover the project
  predictions, frozen inputs and numerical diagnostics.
- [Covariance checks](covariance/README.md) cover forecast assembly and its
  documented component checks. Covariance generation must be compiled.
- <a name="optional_studies"></a>[Optional studies](studies/README.md#optional_studies)
  compare n(z) reconstructions and numerical accuracy, with plots and
  $\Delta\chi^2$ results. Run them separately from the routine tests.

```mermaid
flowchart TD
  A["tests/README.md: run the two sectors"] --> B["data_vector/README.md"]
  A --> C["covariance/README.md"]
  B --> D["data_vector/test_*.py"]
  C --> E["covariance/test_*.py"]
  B --> G["frozen/ snapshot + manifest_sha256.json"]
  G --> D
  H["cocoa_test_utils.py: binds shared_test_units/"] --> D
  I["Covariance build + live survey adapters"] --> E
  J["reference/: independent Python model"] --> K["validation/: compare_reference.py and sweeps"]
  L["lighthouse_reference/: original-code outputs"] --> K
  K --> M["data_vector/test_neutrino_cb.py"]
```

**Figure 1.** The two test sectors and what each reads: the data-vector
tests read the stored snapshot in `frozen/` and the validation tools,
and the covariance tests need the covariance build.

Read this page first, then the guide of the sector to run. The frozen
regression checks read the stored snapshot in `frozen/`, protected by
`manifest_sha256.json`. The native integration, projection, Fisher and
emulator checks use live Evaluate configurations; the pointwise studies
also use saved point banks. `cocoa_test_utils.py` binds the shared
machinery for both paths.

`test_neutrino_cb.py` builds its state from the live likelihood and dataset
through `validation/compare_reference.py` and the `reference/` modules. The
covariance tests need the covariance build and read the live survey
adapters in `covariance/`. pytest does not collect `reference/`,
`validation/` and `lighthouse_reference/` by default; the
[validation tools section](#des_cluster_validation) describes these
validation tools.

The data-vector sector includes the setting-sequence tests
(`data_vector/test_setting_sequences.py`): they change cosmolike
settings in one process, as a notebook does between evaluations, and
compare every result bit for bit with a separate process that saw only
the final settings.

A change the loaded data layout cannot follow must
stop with a clear message instead of returning numbers computed from
the earlier settings. The cluster sequences assert those refusals: a
cluster probe selection or the Y transform changed after the cluster
data files are loaded stops with a message naming `init_data_cluster`,
and so does a cluster evaluation after `initial_setup` alone.

# Table of contents

1. [Running the tests](#running_tests)
2. [Checking the hybrid examples](#hybrid_example_checks)
3. [Slower numerical checks](#slower_checks)
4. [Validation tools](#des_cluster_validation)
5. [Timing](#des_cluster_timing)
6. [Matter-emulator support](#matter_emulator_support)
7. [Cold-matter substitution error](#cold_matter_substitution_error)

## Running the tests <a name="running_tests"></a>

These steps assume Cocoa and this project are installed, the Cocoa Conda environment
is active, the shell is Bash, and the current folder is `cocoa/Cocoa/`.

Run the sectors in separate Python invocations: they initialize different
compiled-library state. Running one project at a time also avoids importing
another project's same-named test helpers.

**Step 1:** Activate Cocoa.

```bash
source start_cocoa.sh
```

**Step 2:** Run the data-vector sector.

```bash
python -m pytest ./projects/des_cluster/tests/data_vector
```

**Step 3:** Enable covariance generation.

```bash
unset IGNORE_COSMOLIKE_DES_CLUSTER_COVARIANCE
```

**Step 4:** Compile the project.

```bash
source ./projects/des_cluster/scripts/compile_des_cluster.sh
```

**Step 5:** Run the covariance sector.

```bash
python -m pytest ./projects/des_cluster/tests/covariance
```

The project must be enabled in `set_installation_options.sh` before
activation. A covariance skip in a deliberately disabled build is expected;
it is not a successful covariance check. Read the sector guide to distinguish
asserted regressions from advisory accuracy reports.

Frozen configurations and inputs are protected by `manifest_sha256.json`.
Do not regenerate references to silence an unexplained failure. The
`frozen/` snapshot holds the configurations, data and reference values
of the data-vector tests; the data-vector guide's
[FAQ: What does this project's snapshot hold?](data_vector/README.md#frozen_copy)
lists its files. The covariance tests store no reference values.
A deliberate refreeze follows the maintainer guide of the shared test
units of Cosmolike Core (`MAINTAINERS.md`), section "The frozen snapshot".

## Checking the hybrid examples <a name="hybrid_example_checks"></a>

Use the activated `Cocoa/` directory, as in [Running the tests](#running_tests).

Hybrid examples can be checked without sampling:

**Step 1:** Check configuration 1.

```bash
python ./projects/des_cluster/min/EXAMPLE_EMUL2_MINIMIZE1.py --check
```

**Step 2:** Check configuration 2.

```bash
python ./projects/des_cluster/min/EXAMPLE_EMUL2_MINIMIZE2.py --check
```

## Slower numerical checks <a name="slower_checks"></a>

The data-vector guide gives the measured results and commands for the
slower numerical checks:

- [Native integration accuracy](data_vector/README.md#native_integration_accuracy)
  scores 25 complete focused points for both cluster combinations. A
  separate broad-prior scan compares settings on 25 eligible points for
  postprocessing and retains one reference-unstable point in its raw record.
- [Complete-model cost diagnostic](data_vector/README.md#accuracy_cost)
  compares accuracy and wall time for numerical settings at one saved
  broad-prior cluster point.
- [Hybrid-emulator accuracy](data_vector/README.md#hybrid-emulator-accuracy-test)
  compares EMUL2 and CAMB at 50 broad and 25 focused points.
- [FoM convergence](data_vector/README.md#fom-convergence)
  measures the stability of three Fisher targets with the non-Limber
  early exit disabled for every derivative.

## Validation tools <a name="des_cluster_validation"></a>

An unqualified pytest run collects only `tests/data_vector`, and pytest never descends into the three validation folders below; each is run on its own.

- `tests/reference/` holds an independent Python reference model of the cluster observables and of the joint Gaussian covariance, with its own tests:

      python -m pytest ./projects/des_cluster/tests/reference

- `tests/validation/compare_reference.py` compares the compiled code with the Python reference, quantity by quantity (selection kernels, number density and bias per richness bin, one-halo power spectrum, counts, Limber spectra, real-space statistics, and the cluster blocks of the data vector), and checks that the data vector is bitwise identical at 1 and 8 OpenMP threads:

      python ./projects/des_cluster/tests/validation/compare_reference.py --threads 4

  [PORT_PLAN.md](../PORT_PLAN.md) records the result: every cluster quantity matches the reference to $2\times10^{-5}$ or better, except cluster lensing, which differs by $10^{-3}$ in the tail of the lowest source bins behind the highest cluster bin; on the cluster-lensing block this amounts to $\Delta\chi^2 = 3.4\times10^{-5}$ with the scale cuts and $2.0\times10^{-4}$ without them.

The reference comparison returns a failure when a matched-input,
matched-nuisance or production row misses its stated target, or when a
thread/return-to-point check fails. Its JSON record is written first so the
failure can be diagnosed. Comparisons deliberately using different physical
assumptions remain advisory. The inexpensive
`data_vector/test_validation_acceptance.py` checks this acceptance decision
with mocked numerical tables; it does not replace the actual reference run.

- `tests/validation/knob_sweep.py` measures the accuracy settings one at a time with the small scales visible. It reuses the cache of `compare_reference.py`:

      OMP_NUM_THREADS=4 python ./projects/des_cluster/tests/validation/knob_sweep.py \
        --cache-dir <compare_reference cache> --cov ./projects/des_cluster/data/des_cluster_y6_cov.npy

- `tests/lighthouse_reference/` holds data vectors and intermediate quantities computed with the original CosmoLike cluster code (the `lighthouse` repository), kept for comparison. Its [README](lighthouse_reference/README.md) documents the configuration and lists where that code deviates from the model of the paper.

  The port follows the paper, apart from the choices documented in the [project README](../README.md) (the volume-only cluster kernel by default and the cluster-lensing pairs kept and masked). The current cluster likelihood computes non-Limber $w_{cc}$ and $w_{cg}$ up to its cap.

  The lighthouse comparison is a sanity check at the percent level: `compare_reference.py` measures counts that agree to 2.4% and a cluster bias that agrees to 0.8% ([PORT_PLAN.md](../PORT_PLAN.md), section 7; the original code integrates with a relative tolerance of $`10^{-2}`$).

## Timing <a name="des_cluster_timing"></a>

`tests/validation/time_cosmolike.py` times the data vector per probe set: after one warm-up, every timed evaluation moves every sampled parameter, so no table is served from a cache, and the timer of the likelihood is read apart from the timer of CAMB.

    OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
      python ./projects/des_cluster/tests/validation/time_cosmolike.py

`tests/validation/time_lighthouse.py` times the original CosmoLike cluster code in the same way; it needs the prebuilt library of that code, which is not part of Cocoa.

[PORT_PLAN.md](../PORT_PLAN.md) retains the historical port measurements.

## Matter-emulator support <a name="matter_emulator_support"></a>

[check_matter_emulator_support.py](check_matter_emulator_support.py) asks the
candidate Cobaya provider for the two matter fields required by this
project: total matter (`delta_tot`) and cold matter (`delta_nonu`, baryons
plus cold dark matter). It uses fixed neutrino mass 0.06 eV. This small
check precedes any random-cosmology accuracy comparison, because replacing
cold matter by total matter would change the physical model.

The active cluster mass function reads the cold-matter variance. On the EMUL2 route
the likelihood reads the cold spectrum from the emulator, whose option
`cold_power: eisenstein_hu` supplies
$`P_{cb}=P_{mm}\,(T_{cb}/T_{cb\nu})^2`$: total-matter power times the
squared ratio of the cold and total transfer functions of the
Eisenstein–Hu fit. A field the provider cannot supply is reported as
unsupported.

**Step 1:** Select the candidate code checkout.

```bash
export EMULATOR_CODE_DIR=/path/to/emulators_code
```

**Step 2:** Select its model-data checkout.

```bash
export EMULATOR_DATA_DIR=/path/to/emulators_data_lcdm
```

**Step 3:** Run from activated Cocoa. This small support check
uses one thread for each numerical library.

```bash
python projects/des_cluster/tests/check_matter_emulator_support.py
```

The result is written to `chains/matter_emulator_prior/support.txt`.
The check explicitly enables `cold_power: eisenstein_hu`, using the project's
number of massive species. It verifies the linear-field interface at fixed
mass in flat LCDM. It does not establish the approximation's accuracy or
supply nonlinear cold power. Exit status 1 reports a missing required field.

## Cold-matter substitution error <a name="cold_matter_substitution_error"></a>

`compare_cold_total_power.py` isolates the error of using total power where
the likelihood requests linear cold power. It uses CAMB in both runs,
retains the actual neutrino density and all other model choices, and keeps
the measurement covariance fixed. Each command starts a fresh process, so a
cached native table cannot conceal a changed spectrum. The three points are
the current first example's fiducial and two changes of Omega_m to 0.25 and
0.40, all at mnu=0.06 eV. Other fiducial parameters stay fixed.

Run from activated Cocoa, first with the true cold spectrum:

```bash
python projects/des_cluster/tests/compare_cold_total_power.py --mode exact --output projects/des_cluster/chains/cold_total_mnu006
```

Then replace only cold power with total power:

```bash
python projects/des_cluster/tests/compare_cold_total_power.py --mode total --output projects/des_cluster/chains/cold_total_mnu006
```

The saved vectors, spectrum ratios, configuration and native/source revisions
remain under `chains/`. The reported distance is the prediction difference
contracted with the covariance inverse, not the difference between two fits
to the observed data. For a finite-simulation likelihood it remains a
Gaussian covariance-distance diagnostic, not a change in that log-likelihood.

The same script isolates the constant small-scale correction
$`P_{mm}/(1-f_\nu)^2`$, where $`f_\nu=\Omega_\nu/\Omega_m`$ is the
neutrino fraction:

```bash
python projects/des_cluster/tests/compare_cold_total_power.py --mode rescaled --output projects/des_cluster/chains/cold_total_mnu006
```

Compare the scale-dependent Eisenstein-Hu ratio, the conversion of the
EMUL2 route, at the same neutrino mass:

```bash
python projects/des_cluster/tests/compare_cold_total_power.py --mode eh --output projects/des_cluster/chains/cold_total_mnu006
```

Table 1 gives the measured 4x2pt+counts covariance distances.

**Table 1.** The covariance distance of each substitution from the
exact cold spectrum, at three values of Omega_m.

| Omega_m | Total substituted | Constant correction | Eisenstein-Hu ratio |
|---|---:|---:|---:|
| 0.30 (fiducial) | 3.16992 | 0.007701 | 0.00002159 |
| 0.25 | 1.72934 | 0.004175 | 0.00000497 |
| 0.40 | 8.36589 | 0.027625 | 0.00015613 |

The uncorrected fiducial counts decrease by 1.32--3.75% across retained bins
(median 2.25%). The Eisenstein-Hu power residual is below 0.034% on the
sampled grid, k=0.0001--10 1/Mpc and z=0--2. The corrected field approximation
is therefore small in these tests; the neural-network error is additional.
The tests do not bound errors across the whole prior or validate dynamical
dark energy. The actual provider option and its field/state tests are
explained in the emulator-code README.
