# Table of contents <a name="table_of_contents"></a>

1. [The des_cluster project](#des_cluster_overview)
2. [Running Cosmolike projects (Basic instructions)](#des_cluster_running_cosmolike_projects)
    1. [Jupyter notebooks](#running_notebooks)
    2. [Running the examples](#running_examples)
3. [Running Hybrid Cosmolike-ML emulators](#des_cluster_examples_emul2)
    1. [Hybrid example files](#emul2_example_files)
    2. [Cobaya MCMC](#emul2_mcmc)
    3. [Repeated evaluations](#emul2_benchmark)
    4. [PolyChord](#emul2_polychord)
    5. [Minimization and profiles](#emul2_min_profiles)
    6. [Nautilus](#emul2_nautilus)
    7. [Emulator design and optional approximations](#emul2_design)
    8. [MPI across nodes](#mpi_across_nodes)
4. [Exploring notebooks](#notebooks)
5. [What the evaluate notebooks compute](#des_cluster_notebook)
6. [The plotting functions](#des_cluster_plots)
7. [The notebook wrappers](#des_cluster_wrappers)
8. [Likelihood options and nuisance parameters](#des_cluster_likelihood)
9. [Cluster options](#des_cluster_options)
10. [Nuisance parameters](#des_cluster_params)
11. [Synthetic data](#des_cluster_data)
12. [Files](#des_cluster_data_files)
13. [Regenerating the data](#des_cluster_data_scripts)
14. [Unit tests and validation tools](#des_cluster_unit_tests)
15. [Status and known limitations](#des_cluster_status)
16. [Computing covariances](#computing_covariances)
17. [Appendices about accuracy settings and priors](#appendix_accuracy)
    1. [FAQ: Which accuracy settings are available?](#accuracy)
    2. [FAQ: Which accuracy settings should I choose?](#accuracy_choice)
    3. [FAQ: Which prior cuts do the examples apply?](#accuracy_prior_cuts)
    4. [FAQ: Which priors does EuclidEmulator2 need?](#ee2_priors)


# The des_cluster project <a name="des_cluster_overview"></a>

This project runs the DES Y6-style joint analysis of galaxy clusters, galaxy clustering, and weak lensing of [arXiv:2503.13631](https://arxiv.org/abs/2503.13631) in Cocoa. The cluster code is a port of the original CosmoLike cluster code ([arXiv:2008.10757](https://arxiv.org/abs/2008.10757)) into Cocoa's `cosmolike_core`, where it lives in the files ending in `_cluster`. The file [PORT_PLAN.md](PORT_PLAN.md) records the model, the design decisions, the validation, and the status of the port.

The project provides two likelihoods (Table 1).

**Table 1.** The two likelihoods, their names in the paper and the blocks of their data vectors.

| likelihood | name in the paper | blocks |
|---|---|---|
| `des_cluster.combo_4x2pt_N` | CL+GC = 4x2pt + N | cluster counts, cluster lensing, cluster clustering, cluster x galaxy clustering, galaxy clustering (MagLim lens bins 1-3) |
| `des_cluster.combo_6x2pt_N` | CL+3x2pt = 6x2pt + N | the blocks above plus cosmic shear, galaxy-galaxy lensing, and galaxy clustering of all six MagLim lens bins |

Both likelihoods read one joint data vector of 2812 entries and one covariance; they differ only in the scale-cut mask. The blocks are stored in the order `ss`, `gs`, `gg`, `cg`, `N`, `cc`, `cs` (Table 2).

**Table 2.** The blocks of the joint data vector: content, array layout, entries, and the entries each mask keeps.

| block | content | layout | entries | kept by the 4x2pt + N mask | kept by the 6x2pt + N mask |
|---|---|---|---|---|---|
| `ss` | cosmic shear, $\xi_+$ then $\xi_-$ | [source pair][$\theta$] | 400 | 0 | 190 |
| `gs` | galaxy-galaxy lensing $\gamma_t$ | [(lens, source) pair][$\theta$] | 480 | 0 | 312 |
| `gg` | galaxy clustering $w_{gg}$ | [lens bin][$\theta$] | 120 | 31 | 69 |
| `cg` | cluster x galaxy clustering $w_{cg}$ | [(cluster z bin, lens bin) pair][richness bin][$\theta$] | 240 | 128 | 128 |
| `N` | cluster counts | [cluster z bin][richness bin] | 12 | 12 | 12 |
| `cc` | cluster clustering $w_{cc}$ | [cluster z bin][richness pair][$\theta$] | 600 | 230 | 230 |
| `cs` | cluster lensing, $\Sigma = Y \gamma_t$ | [(cluster z bin, source bin) pair][richness bin][$\theta$] | 960 | 488 | 488 |
| total | | | 2812 | 889 | 1429 |

The examples use three cluster redshift bins with $z_\lambda$ edges [0.2, 0.4, 0.55, 0.65], four richness bins with $\lambda$ edges [20, 30, 45, 60, 500], six MagLim lens bins, four source bins, and 20 logarithmic angular bins between 2.5 and 250 arcmin. The paper's second richness edge is 40 rather than 45; these synthetic files use 45.

> [!Warning]
> **All data in this project are synthetic.** No public DES cluster data vectors or covariances exist (neither for Y1 nor for Y3), so the project ships a DES Y6-like stand-in: the data vector is the model itself, computed at the fiducial point of Table I of arXiv:2503.13631, and the covariance is an analytic Gaussian covariance. Nothing here is a DES measurement, and no chain run on these files is a DES result. The section [Synthetic data](#des_cluster_data) describes the files and how to regenerate them.

> [!Warning]
> The code and examples of this project are in alpha stage. Read [Status and known limitations](#des_cluster_status) before using the results.

## Running Cosmolike projects (Basic instructions) <a name="des_cluster_running_cosmolike_projects"></a>

From `Cocoa/Readme` instructions:

> [!Note]
> Cocoa provides several cosmolike projects that can be loaded and compiled using `setup_cocoa.sh` and `compile_cocoa.sh` scripts. Cocoa enables des_cluster by default. To skip it, uncomment `export IGNORE_COSMOLIKE_DES_CLUSTER_CODE=1` in `set_installation_options.sh`.
>
>     [Adapted from Cocoa/set_installation_options.sh shell script]
>     #export IGNORE_COSMOLIKE_LSST_Y1_CODE=1
>     #export IGNORE_COSMOLIKE_DES_3PCF_CODE=1
>     #export IGNORE_COSMOLIKE_DES_Y3_CODE=1
>     #export IGNORE_COSMOLIKE_DESXPLANCK_CODE=1
>     #export IGNORE_COSMOLIKE_ROMAN_FOURIER_CODE=1
>     #export IGNORE_COSMOLIKE_ROMAN_REAL_CODE=1
>     # WARNING: des_y6 is not production ready.
>     #export IGNORE_COSMOLIKE_DES_Y6_CODE=1
>     (...)
>     # Private CosmoLike projects
>     #export IGNORE_COSMOLIKE_LSSTY1XDESI_CODE=1
>     #export IGNORE_COSMOLIKE_ROMAN_KL_CODE=1
>     # Generic project for testing CosmoLike cluster code.
>     # DES cluster data are maintained in the DES Y6 project.
>     #export IGNORE_COSMOLIKE_DES_CLUSTER_CODE=1
>     (...)
>     # WARNING: des_cluster is not production ready.
>     export DES_CLUSTER_URL="https://github.com/SBU-COSMOLIKE/cocoa_des_cluster.git"
>     export DES_CLUSTER_NAME="des_cluster"
>     export DES_CLUSTER_GIT_BRANCH="lowrank_fftlog"

> [!NOTE]
> The covariance `data/des_cluster_y6_cov.npy` (32 MB) is stored with Git LFS. A clone without `git lfs pull` holds a small pointer file in its place, and the likelihoods cannot load it.

> [!NOTE]
> If users want to recompile cosmolike, there is no need to rerun the Cocoa general scripts. Instead, run the following three commands:
>
>      source start_cocoa.sh
>
> and
>
>      source ./installation_scripts/setup_cosmolike_projects.sh
>
> and
>
>       source ./installation_scripts/compile_all_projects.sh
>
> or (in case users just want to compile des_cluster project)
>
>       source ./projects/des_cluster/scripts/compile_des_cluster.sh

### Jupyter notebooks <a name="running_notebooks"></a>

> [!TIP]
> Assuming Cocoa is installed on a local (not remote!) machine, type the command below after Step :two: of [Running the examples](#running_examples) to run Jupyter Notebooks.
>
>     jupyter notebook --no-browser --port=8888
>
> The terminal will then show a message similar to the following template:
>
>     (...)
>     [... NotebookApp] Jupyter Notebook 6.1.1 is running at:
>     [... NotebookApp] http://f0a13949f6b5:8888/?token=XXX
>     [... NotebookApp] or http://127.0.0.1:8888/?token=XXX
>     [... NotebookApp] Use Control-C to stop this server and shut down all kernels (twice to skip confirmation).
>
> Now go to the local internet browser and type `http://127.0.0.1:8888/?token=XXX`, where XXX is the previously saved token displayed on the line
>
>     [... NotebookApp] or http://127.0.0.1:8888/?token=XXX
>
> The project des_cluster contains three jupyter notebook examples located at `projects/des_cluster` (see [Exploring notebooks](#notebooks)).

### Running the examples <a name="running_examples"></a>

To run the example

 **Step :one:**: activate the cocoa Conda environment,  and the private Python environment

      conda activate cocoa

and

      source start_cocoa.sh

 **Step :two:**: Select the number of OpenMP cores (the commands below set it to 8).

  - Linux

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=close; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

  - macOS (arm)

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=disabled; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

 **Step :three:**: The folder `projects/des_cluster` contains examples. So, run the `cobaya-run` on the first example following the commands below.

The examples numbered `1` run 4x2pt + N, and the examples numbered `2` run 6x2pt + N. The examples of this section compute the Boltzmann inputs with CAMB and its HMCode2020 nonlinear matter power (`halofit_version: mead2020`).

> [!Warning]
> (Linux only) In some HPC nodes, `numa` can cause you problems. If that is the case,
> replace `numa` with `slot`

- **One model evaluation**:

  - Linux

        "${CONDA_PREFIX}"/bin/mpirun -n 1 --oversubscribe \
          --mca pml ob1 --mca btl vader,tcp,self \
          --bind-to core:overload-allowed --report-bindings \
          --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
          cobaya-run ./projects/des_cluster/EXAMPLE_EVALUATE1.yaml -f

  - macOS (arm)

         mpirun -n 1 --oversubscribe \
          cobaya-run ./projects/des_cluster/EXAMPLE_EVALUATE1.yaml -f

  `EXAMPLE_EVALUATE1.yaml` and `EXAMPLE_EVALUATE2.yaml` evaluate the likelihood at the point of the synthetic data vector (Table I of arXiv:2503.13631), so they return $\chi^2 = 0$: the data vector is the model at that point, and the frozen copies of these examples in the unit tests record exactly 0.

- **MCMC (Metropolis-Hastings Algorithm)**:

  - Linux

        "${CONDA_PREFIX}"/bin/mpirun -n 4 --oversubscribe \
          --mca pml ob1 --mca btl vader,tcp,self \
          --bind-to core:overload-allowed --report-bindings \
          --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
          cobaya-run ./projects/des_cluster/mcmc/EXAMPLE_MCMC1.yaml -f

  - macOS (arm)

          mpirun -n 4 --oversubscribe \
            cobaya-run ./projects/des_cluster/mcmc/EXAMPLE_MCMC1.yaml -f

  `EXAMPLE_MCMC1.yaml` and `EXAMPLE_MCMC2.yaml` sample $\Lambda$CDM with `mnu: 0.06` eV fixed. Their `w` and `w0pwa` are fixed at -1; to sample $w_0$-$w_a$, give them priors as in `EXAMPLE_EVALUATE5.yaml`. The synthetic cluster data were generated at `mnu: 0.077` eV, so these chains do not have a zero-residual input point. No proposal covariance is shipped for the cluster combinations, so the first run learns it.

The outputs are written to `projects/des_cluster/chains/`.

# Running Hybrid Cosmolike-ML emulators <a name="des_cluster_examples_emul2"></a>

The examples that vary dark energy enforce $w_0+w_a < -0.4$, the upper
edge of the training range of the linear matter-power emulator. The
hybrid examples fix $\Lambda$CDM, $w_0 = w_0+w_a = -1$, because their
cold-power conversion was tested in flat $\Lambda$CDM only.

> [!NOTE]
> These hybrid examples remain experimental. The checks below verify the
> workflow; assess emulator accuracy and posterior convergence for your analysis.

The `EXAMPLE_EMUL2` examples emulate the background expansion and matter
power spectra. CosmoLike still computes the survey projections, bias and
intrinsic-alignment contributions. Changing n(z) or nuisance parameters does
not require retraining a survey data-vector network.

The shared theory networks live in `external_modules/data/emultrf`. Install
them through the main Cocoa emulator recipe (Cocoa's main README, section "Running Hybrid Cosmolike-ML emulators").
These networks assume **mnu = 0.06 eV**; do not sample neutrino mass. Their
cold-matter power approximation is not a calibrated massive-neutrino halo
model. Check their training range before widening cosmological priors.

> [!IMPORTANT]
> The supplied likelihood data are synthetic.
> Sampling examples demonstrate the workflow; they do not yield DES measurements.

> [!NOTE]
> **The emulators are fixed at a neutrino mass of 0.06 eV.** The EMUL2 examples set `mnu` to 0.06 eV and do not sample it, while the synthetic data vector was generated with CAMB at $\Omega_\nu h^2 = 0.00083$ (`mnu` = 0.077 eV). The $\chi^2$ of `EXAMPLE_EMUL2_EVALUATE1.yaml` and `EXAMPLE_EMUL2_EVALUATE2.yaml` at the fiducial point is therefore not zero. The numerical emulator-versus-CAMB comparison is recorded in the [hybrid-emulator accuracy test](tests/data_vector/README.md#hybrid-emulator-accuracy-test).

This project does not distribute a full data-vector emulator: cluster
likelihoods reject `use_emulator: 1`. These examples use `use_emulator: 2`.

These steps assume Cocoa and this project are installed, the Cocoa Conda environment
is active, the shell is Bash, and the current folder is `cocoa/Cocoa/`.

**Step :one:**: activate Cocoa.

```bash
source start_cocoa.sh
```

**Step :two:**: Select the number of OpenMP cores (below, we set it to 4).

  - Linux

        export OMP_NUM_THREADS=4; export OMP_PROC_BIND=close; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

  - macOS (arm)

        export OMP_NUM_THREADS=4; export OMP_PROC_BIND=disabled; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

**Step :three:**: remove GPU access on Linux; these examples use the CPU.

```bash
export CUDA_VISIBLE_DEVICES=""
```

**Step :four:**: evaluate the first hybrid example.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 1 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --report-bindings \
        --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
        cobaya-run ./projects/des_cluster/EXAMPLE_EMUL2_EVALUATE1.yaml --force

- macOS (arm)

      mpirun -n 1 --oversubscribe \
        cobaya-run ./projects/des_cluster/EXAMPLE_EMUL2_EVALUATE1.yaml --force


The YAML selects the CPU for the distance emulator. Keep BLAS at one thread
per MPI rank (`OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`); on macOS also
use `VECLIB_MAXIMUM_THREADS=1`. The Python sampler entry points set these
BLAS limits before importing numerical libraries.

### Hybrid example files <a name="emul2_example_files"></a>

**Table 3.** The hybrid example files of configurations 1, 2 and 5.

| Example | Configuration 1 | Configuration 2 | Configuration 5 |
|---|---|---|---|
| Fixed evaluation | [EXAMPLE_EMUL2_EVALUATE1.yaml](EXAMPLE_EMUL2_EVALUATE1.yaml) | [EXAMPLE_EMUL2_EVALUATE2.yaml](EXAMPLE_EMUL2_EVALUATE2.yaml) | [EXAMPLE_EMUL2_EVALUATE5.yaml](EXAMPLE_EMUL2_EVALUATE5.yaml) |
| Cobaya MCMC | [EXAMPLE_EMUL2_MCMC1.yaml](mcmc/EXAMPLE_EMUL2_MCMC1.yaml) | [EXAMPLE_EMUL2_MCMC2.yaml](mcmc/EXAMPLE_EMUL2_MCMC2.yaml) | [EXAMPLE_EMUL2_MCMC5.yaml](mcmc/EXAMPLE_EMUL2_MCMC5.yaml) |
| Annealed minimization | [EXAMPLE_EMUL2_MINIMIZE1.py](min/EXAMPLE_EMUL2_MINIMIZE1.py) | [EXAMPLE_EMUL2_MINIMIZE2.py](min/EXAMPLE_EMUL2_MINIMIZE2.py) | [EXAMPLE_EMUL2_MINIMIZE5.py](min/EXAMPLE_EMUL2_MINIMIZE5.py) |
| Parameter profile | [EXAMPLE_EMUL2_PROFILE1.py](prof/EXAMPLE_EMUL2_PROFILE1.py) | [EXAMPLE_EMUL2_PROFILE2.py](prof/EXAMPLE_EMUL2_PROFILE2.py) | [EXAMPLE_EMUL2_PROFILE5.py](prof/EXAMPLE_EMUL2_PROFILE5.py) |
| Nautilus sampling | [EXAMPLE_EMUL2_NAUTILUS1.py](mcmc/EXAMPLE_EMUL2_NAUTILUS1.py) | [EXAMPLE_EMUL2_NAUTILUS2.py](mcmc/EXAMPLE_EMUL2_NAUTILUS2.py) | [EXAMPLE_EMUL2_NAUTILUS5.py](mcmc/EXAMPLE_EMUL2_NAUTILUS5.py) |
| Repeated evaluations | [EXAMPLE_EMUL2_BENCHMARK1.yaml](EXAMPLE_EMUL2_BENCHMARK1.yaml) | [EXAMPLE_EMUL2_BENCHMARK2.yaml](EXAMPLE_EMUL2_BENCHMARK2.yaml) | - |
| PolyChord | [EXAMPLE_EMUL2_POLY1.yaml](poly/EXAMPLE_EMUL2_POLY1.yaml) | [EXAMPLE_EMUL2_POLY2.yaml](poly/EXAMPLE_EMUL2_POLY2.yaml) | - |

Configuration **1** uses `des_cluster.combo_4x2pt_N`, NLA, and `des_cluster_y6_4x2ptN.dataset`.
Configuration **2** uses `des_cluster.combo_6x2pt_N`, NLA, and `des_cluster_y6_6x2ptN.dataset`.
Configuration **5** is configuration 2 with `w` and `w0pwa` sampled (w0wa dark energy).

The minimization, profile and Nautilus scripts read the corresponding
`EXAMPLE_EMUL2_EVALUATE1.yaml`, `2.yaml` or `5.yaml`; `--input` selects another evaluate
YAML. They require `cocoa_hybrid_sampling.py` from the matching shared core
revision. They do not maintain separate embedded cosmologies. `--check` evaluates
the specified fiducial and prints the sampled parameter order without sampling.
Use an unused `--outroot` for a new run. Nautilus can continue a matching
unfinished checkpoint at the same prefix with `--resume`.

### Cobaya MCMC <a name="emul2_mcmc"></a>

With Cocoa activated in Bash from `cocoa/Cocoa/`, run the first MCMC
example. Use configuration
2 for the second likelihood listed above. Check chain convergence before
interpreting posterior constraints.

**Step :one:**: Select the number of OpenMP cores (below, we set it to 8).

  - Linux

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=close; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

  - macOS (arm)

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=disabled; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

**Step :two:**: remove GPU access on Linux; these examples use the CPU.

```bash
export CUDA_VISIBLE_DEVICES=""
```

**Step :three:**: start Cobaya's hybrid MCMC.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 4 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --report-bindings \
        --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
        cobaya-run ./projects/des_cluster/mcmc/EXAMPLE_EMUL2_MCMC1.yaml

- macOS (arm)

      mpirun -n 4 --oversubscribe \
        cobaya-run ./projects/des_cluster/mcmc/EXAMPLE_EMUL2_MCMC1.yaml


Additional YAML workflows above retain their own parameter choices; inspect
which parameters are fixed or sampled rather than assuming the evaluate
and MCMC configurations have identical priors.

### Repeated evaluations <a name="emul2_benchmark"></a>

With Cocoa activated in Bash from `cocoa/Cocoa/`, run the steps below.
The benchmark YAML repeats model evaluations for profiling.

**Step :one:**: Select the number of OpenMP cores (below, we set it to 8).

  - Linux

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=close; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

  - macOS (arm)

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=disabled; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

**Step :two:**: remove GPU access on Linux; these examples use the CPU.

```bash
export CUDA_VISIBLE_DEVICES=""
```

**Step :three:**: run the first benchmark configuration.

```bash
cobaya-run ./projects/des_cluster/EXAMPLE_EMUL2_BENCHMARK1.yaml --force
```

### PolyChord <a name="emul2_polychord"></a>

PolyChord requires its optional Cocoa installation component. With Cocoa
activated in Bash from `cocoa/Cocoa/`, run the steps below.

For the separate PolyChord example:

**Step :one:**: Select the number of OpenMP cores (below, we set it to 8).

  - Linux

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=close; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

  - macOS (arm)

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=disabled; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

**Step :two:**: remove GPU access on Linux; these examples use the CPU.

```bash
export CUDA_VISIBLE_DEVICES=""
```

**Step :three:**: start the first PolyChord configuration.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 90 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        -x PATH -x LD_LIBRARY_PATH -x PYTHONPATH -x CONDA_PREFIX -x ROOTDIR \
        -x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES -x OMP_DYNAMIC \
        -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS -x CLIK_PATH -x CLIK_DATA \
        -x CLIK_PLUGIN -x CUDA_VISIBLE_DEVICES --mca mpi_yield_when_idle 1 \
        --mca btl_tcp_if_exclude lo,docker0,virbr0,ib0,eno1,enp1s0f0np0 \
        --bind-to core:overload-allowed --report-bindings \
        --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
        cobaya-run ./projects/des_cluster/poly/EXAMPLE_EMUL2_POLY1.yaml

- macOS (arm)

      mpirun -n 12 --oversubscribe \
        cobaya-run ./projects/des_cluster/poly/EXAMPLE_EMUL2_POLY1.yaml


### Minimization and profiles <a name="emul2_min_profiles"></a>

These steps assume Cocoa and this project are installed, the Cocoa Conda environment
is active, the shell is Bash, and the current folder is `cocoa/Cocoa/`.

**Step :one:**: Select the number of OpenMP cores (below, we set it to 8).

  - Linux

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=close; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

  - macOS (arm)

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=disabled; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

**Step :two:**: remove GPU access on Linux; these examples use the CPU.

```bash
export CUDA_VISIBLE_DEVICES=""
```

**Step :three:**: check the hybrid setup before a long run.

```bash
python ./projects/des_cluster/min/EXAMPLE_EMUL2_MINIMIZE1.py --check
```

**Step :four:**: search for a minimum.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 21 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        -x PATH -x LD_LIBRARY_PATH -x PYTHONPATH -x CONDA_PREFIX -x ROOTDIR \
        -x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES -x OMP_DYNAMIC \
        -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS -x CLIK_PATH -x CLIK_DATA \
        -x CLIK_PLUGIN -x CUDA_VISIBLE_DEVICES --mca mpi_yield_when_idle 1 \
        --mca btl_tcp_if_exclude lo,docker0,virbr0,ib0,eno1,enp1s0f0np0 \
        --bind-to core:overload-allowed --report-bindings \
        --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
        python ./projects/des_cluster/min/EXAMPLE_EMUL2_MINIMIZE1.py --nstw 200 --outroot hybrid_min1

- macOS (arm)

      mpirun -n 12 --oversubscribe \
        python ./projects/des_cluster/min/EXAMPLE_EMUL2_MINIMIZE1.py --nstw 200 --outroot hybrid_min1


**Step :five:**: profile `ns` using that saved minimum.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 21 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        -x PATH -x LD_LIBRARY_PATH -x PYTHONPATH -x CONDA_PREFIX -x ROOTDIR \
        -x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES -x OMP_DYNAMIC \
        -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS -x CLIK_PATH -x CLIK_DATA \
        -x CLIK_PLUGIN -x CUDA_VISIBLE_DEVICES --mca mpi_yield_when_idle 1 \
        --mca btl_tcp_if_exclude lo,docker0,virbr0,ib0,eno1,enp1s0f0np0 \
        --bind-to core:overload-allowed --report-bindings \
        --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
        python ./projects/des_cluster/prof/EXAMPLE_EMUL2_PROFILE1.py --profile ns --nstw 200 --numpts 11 --factor 1 --minfile ./projects/des_cluster/chains/hybrid_min1.json --outroot hybrid_profile1

- macOS (arm)

      mpirun -n 12 --oversubscribe \
        python ./projects/des_cluster/prof/EXAMPLE_EMUL2_PROFILE1.py --profile ns --nstw 200 --numpts 11 --factor 1 --minfile ./projects/des_cluster/chains/hybrid_min1.json --outroot hybrid_profile1


The annealed Emcee search follows the DES × Planck template. Its objective
is **−2 log posterior**, including nuisance and cosmological priors; the
profile is therefore a penalized profile, not a pure likelihood profile.
`--nstw` sets steps per walker per temperature. More steps and independent
starts are needed to assess whether a minimum is reliable.

Pass a sampled parameter name with `--profile`, such as `--profile ns`.
`--factor` gives the half-width in proposal standard deviations, clipped to
the prior bounds. `--cov` accepts a covariance whose header lists the sampled
parameters in order; without it, the prior covariance sets the proposal.
The minimum JSON must come from the same evaluate YAML and parameter order.
Older plain-text minimum files are not accepted. Set any additional priors
in the input YAML; these scripts do not insert hidden cosmological priors.

### Nautilus <a name="emul2_nautilus"></a>

These steps assume Cocoa and this project are installed, the Cocoa Conda environment
is active, the shell is Bash, and the current folder is `cocoa/Cocoa/`.

**Step :one:**: Select the number of OpenMP cores (below, we set it to 8).

  - Linux

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=close; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

  - macOS (arm)

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=disabled; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

**Step :two:**: remove GPU access on Linux; these examples use the CPU.

```bash
export CUDA_VISIBLE_DEVICES=""
```

**Step :three:**: run Nautilus as an independent sampling example.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 90 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        -x PATH -x LD_LIBRARY_PATH -x PYTHONPATH -x CONDA_PREFIX -x ROOTDIR \
        -x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES -x OMP_DYNAMIC \
        -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS -x CLIK_PATH -x CLIK_DATA \
        -x CLIK_PLUGIN -x CUDA_VISIBLE_DEVICES --mca mpi_yield_when_idle 1 \
        --mca btl_tcp_if_exclude lo,docker0,virbr0,ib0,eno1,enp1s0f0np0 \
        --bind-to core:overload-allowed --report-bindings \
        --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
        python ./projects/des_cluster/mcmc/EXAMPLE_EMUL2_NAUTILUS1.py --nlive 1000 --neff 15000 --outroot hybrid_nautilus1

- macOS (arm)

      mpirun -n 12 --oversubscribe \
        python ./projects/des_cluster/mcmc/EXAMPLE_EMUL2_NAUTILUS1.py --nlive 1000 --neff 15000 --outroot hybrid_nautilus1

> [!Warning]
> A Nautilus proposal is a candidate parameter point. Nautilus can reject
> proposals before evaluating the likelihood. These rejections can dominate
> runtime when sampling many parameters and leave the evaluation count flat.
>
> For roughly 50 or more sampled parameters (`N_dim`), the original paper
> cautions that “we do not expect the current version of nautilus to work well”.
> The paper tested version 0.7 and describes a practical limit that depends
> on the likelihood. [Original Nautilus paper, §5.3](https://arxiv.org/html/2306.16923v1#S5.SS3)
>
> - `--split-threshold 20` is an example below the default of `100`.
>   Nautilus tries more subdivisions of its proposal region, which can reduce
>   wasted draws. Tighter regions can miss parts of the posterior. Check
>   convergence and compare posterior estimates across independent runs.
> - `--parallel-sampler` lets MPI workers train proposal networks and draw
>   proposals between batches of likelihood evaluations.
>
> `--resume` inherits these options unless explicitly overridden, and
> restores saved bounds. The split threshold applies to newly built bounds.
> Both options control proposal generation. Nautilus checks that the
> likelihood and priors match the saved input on resume.


Nautilus writes weighted GetDist-compatible rows and a YAML convergence
record. Reaching `--maxfeval` is not convergence. If the budget ends before
any posterior samples are retained, only the checkpoint and a YAML record
with `converged: false` are saved. Its prior transform uses
Cobaya's one-dimensional prior distributions; external prior factors enter
once as additional log weight. Evidence with unnormalized external priors
has that normalization limitation. These examples do not certify emulator
accuracy or posterior convergence.

### Emulator design and optional approximations <a name="emul2_design"></a>

Details on the matter power spectrum emulator designs will be presented in the
emulators_code repository.

The emulators apply standard neural network techniques to generalize
the *syren-new* Eq. 6 of [arXiv:2410.14623](https://arxiv.org/abs/2410.14623)
formula for the linear power spectrum (w0waCDM with a fixed neutrino mass of $0.06$ eV)
to new models, extended ranges, or higher precision.
Similarly, networks generalize the *syren-Halofit* LCDM nonlinear
boost fit (Eq. 11 of [arXiv:2402.17492](https://arxiv.org/abs/2402.17492)).


### MPI across nodes <a name="mpi_across_nodes"></a>

> [!NOTE]
> **Running on more than one node.**
>
> 1. **Network interface.** TCP must use an interface routable between compute
>    nodes. The tested UofA exclusion list is
>    `--mca btl_tcp_if_exclude lo,docker0,virbr0,ib0,eno1,enp1s0f0np0`; adapt it to the cluster.
>    On the tested UofA nodes this leaves `enp1s0f1np1` available.
>
>    Before launching, run `unset OMPI_MCA_btl_tcp_if_include` so an
>    inherited inclusion list cannot conflict with the explicit exclusion.
>    Keep `ib0` if routable IP-over-InfiniBand is the intended network. These
>    examples exchange parameter vectors and scalar scores, so communication
>    volume is small; actual scaling still depends on the machine.
> 2. **Environment.** Remote ranks need the same Cocoa paths and libraries:
>    `ROOTDIR`, `PATH`, `LD_LIBRARY_PATH`, `PYTHONPATH`, `CONDA_PREFIX`, OpenMP
>    and BLAS settings, and `CLIK_PATH`/`CLIK_DATA`/`CLIK_PLUGIN` when used.
>    Slurm normally exports the submitting environment (`--export=ALL`).
>    Explicit `-x` options also forward these variables with SSH launchers.
>    Activate Cocoa before launching; build/download flags do not replace
>    runtime paths. All nodes must see the same files at the same paths.
> 3. **Slurm geometry.** Keep `ntasks-per-node × cpus-per-task` within the
>    allocated physical cores per node. Set `OMP_NUM_THREADS` to
>    `SLURM_CPUS_PER_TASK` and use `--map-by numa:pe=${OMP_NUM_THREADS}`.
>    The minimization, profile and Nautilus pool reserves one MPI rank as
>    coordinator; the remaining ranks evaluate the model.

Within a Slurm allocation, first activate Cocoa in Bash on the launch node.
The following steps assume Open MPI 4 and shared installation/data paths.
Omit optional CLIK exports if those variables are not set.

**Step :one:**: match OpenMP threads to the scheduler allocation.

    export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"; export OMP_PROC_BIND=close; \
    export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
    export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

**Step :two:**: launch the hybrid minimizer across the allocated ranks.

```bash
"${CONDA_PREFIX}"/bin/mpirun -n "${SLURM_NTASKS}" \
  --mca pml ob1 --mca btl vader,tcp,self \
  --mca btl_tcp_if_exclude lo,docker0,virbr0 \
  --map-by numa:pe=${OMP_NUM_THREADS} --bind-to core --report-bindings \
  -x ROOTDIR -x PATH -x LD_LIBRARY_PATH -x PYTHONPATH -x CONDA_PREFIX \
  -x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES -x OMP_DYNAMIC \
  -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS -x CUDA_VISIBLE_DEVICES \
  python ./projects/des_cluster/min/EXAMPLE_EMUL2_MINIMIZE1.py --nstw 200 --outroot hybrid_multinode
```

For a Planck likelihood add `-x CLIK_PATH -x CLIK_DATA -x CLIK_PLUGIN` when
those variables are defined. Follow the cluster's MPI module and Slurm
launch policy; do not oversubscribe a production allocation. Outside Slurm,
supply the hosts and slots with the cluster's `--hostfile` or `--host` recipe.

# Exploring notebooks <a name="notebooks"></a>

**Armadillo** was chosen to make a convenient Python API for notebook
exploration. This C++ library provides vectors, matrices and three-dimensional
arrays called cubes. A small interface layer connects them to NumPy through
**pybind11**, with **CARMA** handling array conversion. The notebooks expose
intermediate quantities; production calculations use the CLI interfaces.

These steps assume Cocoa and this project are installed, the Cocoa Conda environment
is active, the shell is Bash, and the current folder is `cocoa/Cocoa/`.

Compile the project first; the covariance notebook also needs the
covariance build, included by default and described [below](#computing_covariances).

**Step :one:**: activate Cocoa.

```bash
source start_cocoa.sh
```

**Step :two:**: Select the number of OpenMP cores (below, we set it to 8).

  - Linux

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=close; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

  - macOS (arm)

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=disabled; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

**Step :three:**: start Jupyter.

```bash
jupyter notebook --no-browser --port=8888
```

**Step :four:**: open the printed URL and choose a notebook below.

**Step :five:**: select **Kernel → Restart Kernel and Run All Cells**.

**Table 4.** The example notebooks and what each computes.

| Notebook | Contents |
|---|---|
| [EXAMPLE_EVALUATE1.ipynb](EXAMPLE_EVALUATE1.ipynb) | The 4x2pt + N cluster observables at the fiducial point, their halo-model ingredients, and their response to the mass-observable relation, through the project wrappers; inspect the setup cells before running. |
| [EXAMPLE_EVALUATE2.ipynb](EXAMPLE_EVALUATE2.ipynb) | 6x2pt + N parameter sweeps, the baryonic-feedback study with the `bfmt` theory block (six methods, a $\chi^2$ table and a per-block shift table), the angular binning and the accuracy setting, through the project wrappers; inspect the setup cells before running. |
| [EXAMPLE_EVALUATE_COVARIANCE.ipynb](EXAMPLE_EVALUATE_COVARIANCE.ipynb) | G, SSC, cNG, total, separate 1h–4h matter trispectra and matrix diagnostics. |

```mermaid
flowchart TD
  A["Compile the project, start Jupyter"] --> B["EXAMPLE_EVALUATE1.ipynb: 4x2pt + N observables"]
  B --> C["EXAMPLE_EVALUATE2.ipynb: 6x2pt + N sweeps and bfmt feedback"]
  A --> D["Covariance build"]
  D --> E["EXAMPLE_EVALUATE_COVARIANCE.ipynb: joint forecast"]
  W["Notebook wrappers: interface/"] --> B
  W --> C
  P["Plotting functions: plot_datavectors_cluster and cnu"] --> B
  P --> C
  F["bfmt block and its emulators"] --> C
  E --> G["Covariance guide: covariance/README.md"]
```

Read `EXAMPLE_EVALUATE1.ipynb` first: it introduces each cluster observable
that `EXAMPLE_EVALUATE2.ipynb` then varies. The covariance notebook needs
the covariance build (included by default) and continues in the covariance guide.

Choose the Python kernel from the activated Cocoa environment and restart it
after recompiling. The [covariance guide](covariance/README.md) explains the
forecast files, figures and refinement workflow.

## What the evaluate notebooks compute <a name="des_cluster_notebook"></a>

The notebook `EXAMPLE_EVALUATE1.ipynb` computes the cluster observables at the fiducial point with the options of `EXAMPLE_EVALUATE1.yaml` (4x2pt + N) and compares them with the synthetic data where the scale cuts keep them. It covers, in this order:

- the cluster counts per richness and redshift bin;
- the halo-model ingredients: the probability of a richness bin given the halo mass, the number density and the bias of each richness bin, the redshift selection kernels, the one-halo cluster-matter power spectrum;
- cluster lensing, both as $\gamma_t$ and as the $\Sigma = Y\gamma_t$ statistic of the data vector;
- $w_{cc}$ and $w_{cg}$, and their non-Limber versions against their Limber versions;
- the Limber spectra $C_\ell^{cs}$, $C_\ell^{cc}$, and $C_\ell^{cg}$;
- the response of the counts and of $\gamma_t$ to the mass-observable relation;
- the $\chi^2$ against the synthetic data vector.

The notebook `EXAMPLE_EVALUATE2.ipynb` runs 6x2pt + N with the options of `EXAMPLE_EVALUATE2.yaml`, in the form of parameter sweeps. It computes a reference model at the fiducial point, then varies one parameter at a time (five values each) and shows every block as a ratio to the reference, with the curves colored by the parameter value.

The sweeps cover $\Omega_m$ and $A_s$; two parameters of the mass-observable relation ($\ln\lambda_0$ and $`\sigma_{\rm int}`$); and two parameters of the selection bias ($b_{s2}$ and $`r_0`$). The $\Omega_m$ sweep also shows the 3x2pt blocks ($\xi_\pm$, galaxy-galaxy lensing, and $`w(\theta)`$).

The section *Baryonic feedback from the `bfmt` theory block* follows. For six methods (the three SP(k) relations, BCEmu, Flamingo and BCemu2025) it computes the suppression $S(k,z)$ with `get_baryon_suppression` and the joint data vector with `compute_probes`, and prints two tables over the 1,429 entries the 6x2pt + N mask keeps.

The first gives each method's $\chi^2$ against the synthetic data vector; the $\chi^2$ of the shift between the predictions with and without feedback runs from 4.11 (SP(k) power law) down to 0.04 (BCemu2025). The second gives, per block, the largest shift of a kept entry in units of its error, $\max_i\lvert m_i-m_i^{\rm none}\rvert/\sqrt{C_{ii}}$: it is 0 for the counts with every method, because the mass function reads the linear cold dark matter + baryon power that feedback leaves unchanged, and it reaches 0.72 in galaxy-galaxy lensing (SP(k) power law).

Two figures show the cluster tangential shear and $\xi_+$ as ratios to the prediction without feedback. The section needs the `bfmt` block and the SP(k), BCEmu and FLAMINGO emulators, which Cocoa's setup installs unless `IGNORE_BFMT_CODE`, `IGNORE_PYSPK_CODE`, `IGNORE_BCEMU_CODE` or `IGNORE_FBRE_CODE` is set in `set_installation_options.sh`.

The notebook then changes the number of angular bins and the accuracy setting of cosmolike, and ends with the $\chi^2$ against the synthetic data vector.

> [!NOTE]
> The notebooks load their support functions from two places. The functions shared by
> all projects (the CAMB run packaged for cosmolike, the plotting functions) come from
> `Cocoa/external_modules/code/cosmolike_core/cosmolike_notebook_utils/`. The
> functions specific to this project (fiducial values, the compiled-interface calls,
> the cluster observables) come from
> `interface/cosmolike_des_cluster_notebook_wrappers.py`.

## The plotting functions <a name="des_cluster_plots"></a>

Every data-vector figure of the two notebooks comes from a plotting function. The cluster blocks use `plot_datavectors_cluster.py` of `cosmolike_notebook_utils`, the cluster version of the functions the other projects use for the galaxy blocks. The module is imported on its own:

    from cosmolike_notebook_utils import plot_datavectors_cluster as pdc

**Table 5.** The cluster plotting functions, their panels and the curves inside a panel.

| function | panels | curves inside a panel |
|---|---|---|
| `plot_N_cluster` | one per cluster z bin; the x axis is the richness | one staircase per model |
| `plot_gammat_cluster_tomo`, `plot_sigma_cluster_tomo`, `plot_C_cs_tomo_limber` | one per (cluster z bin, source bin) pair: columns are cluster z bins, rows are source bins | the richness bins |
| `plot_wcc_tomo`, `plot_C_cc_tomo_limber` | one per cluster z bin | the richness pairs (by default the auto pairs) |
| `plot_wcg_tomo`, `plot_C_cg_tomo_limber` | one per (cluster z bin, lens bin) pair of the dataset | the richness bins |

The functions follow the conventions of the galaxy functions:

- they take a list of models; `param` and `colorbarlabel` color the list by a parameter value;
- a reference (the `*_ref` argument) turns every panel into the fractional difference to it;
- `rescale = 1` joins the panels on one y axis, with one power of ten per panel;
- `show = None` returns the figure.

The cluster blocks have one more index than the galaxy blocks, the richness bin. The richness bins are curves inside each panel: the color follows the model and the line style follows the richness bin. The argument `richness` (`pairs` for $`w_{cc}`$) selects the bins to draw, counted from 0. The argument `data` overlays the data vector with its errors and leaves out the points the scale cuts remove.

The 3x2pt blocks use the galaxy functions `cnu.plot_xi`, `cnu.plot_gammat_tomo_limber`, and `cnu.plot_wtheta_tomo`. The docstrings of the module document every argument.

## The notebook wrappers <a name="des_cluster_wrappers"></a>

The wrappers module drives the compiled interface through the same steps as the likelihoods: it runs CAMB once, pushes the power spectra, growth, and distances into the interface, sets the nuisance parameters, and reads off an observable. Its usage is

    import cosmolike_des_cluster_notebook_wrappers as nw
    nw.configure(cluster_ytransform=1)       # optional: the yaml options, before init_cosmolike
    nw.init_cosmolike(CLprobe="6x2pt_N", with_data=True)
    N = nw.N_cluster()                       # (richness bin, z bin)
    theta, gammat = nw.gamma_t_cluster()     # (theta, richness, z, source)
    nw.get_chi2(omegam=0.31)

**Table 6.** The functions of the notebook wrappers and what each returns.

| function | returns |
|---|---|
| `configure(**overrides)` | nothing; sets the values that mirror the likelihood yaml (`lmax`, `integration_accuracy`, the `cluster_*` switches, the data path). Call it before `init_cosmolike` |
| `init_cosmolike(CLprobe, with_data, lmax)` | the parsed dataset file; runs the init sequence of the likelihood. `with_data=True` also loads the mask, the data vector, and the covariance, which `get_datavector` and `get_chi2` need |
| `dataset_info()` | the binning and the bin edges of the loaded dataset |
| `N_cluster()` | cluster counts, array (richness bin, cluster z bin) |
| `gamma_t_cluster()` | `(theta, gammat)`: cluster tangential shear before the Y transform, the selection bias, and the shear calibration; array ($\theta$, richness bin, cluster z bin, source bin) |
| `sigma_cluster()` | `(theta, sigma)`: cluster lensing as the data vector holds it, without the mask; same array layout |
| `w_cc(selection_bias)` | `(theta, wcc)`: array ($\theta$, richness bin 1, richness bin 2, cluster z bin) |
| `w_cg(selection_bias)` | `(theta, wcg)`: array ($\theta$, richness bin, cluster z bin, lens bin) |
| `C_cs_tomo_limber(ell)`, `C_cc_tomo_limber(ell)`, `C_cg_tomo_limber(ell)` | the Limber spectra at the multipoles `ell`, with the layouts above and $\ell$ on the first axis |
| `xi()`, `gamma_t()`, `w_theta()` | the 3x2pt blocks in real space: `(theta, xi_plus, xi_minus)`, `(theta, gammat)`, and `(theta, wtheta)`, in the array layouts of the galaxy plotting functions |
| `prob_richness_bin_given_m(M, z)` | probability of each richness bin given the halo mass (M200m, in $`M_\odot/h`$) and the redshift |
| `ncl_richness(z)`, `bcl_richness(z)` | comoving number density, in $(h/{\rm Mpc})^3$, and richness-weighted linear bias of each richness bin |
| `pcm_1h_richness(k, z)` | one-halo cluster-matter power spectrum of each richness bin, in $({\rm Mpc}/h)^3$, with `k` in $h/{\rm Mpc}$ |
| `phi_cluster(z)` | the selection kernels $\langle\phi_i\vert z\rangle$ of the cluster redshift bins |
| `nz_cluster(z)`, `W_cluster(z)` | the normalized true-redshift distribution and the radial kernels of the cluster bins |
| `get_datavector()`, `get_chi2()` | the masked joint theory vector and its $\chi^2$ against the loaded data |
| `cluster_blocks(vector)`, `data_cluster_blocks()` | the cluster blocks (counts, cluster lensing, $w_{cc}$, $`w_{cg}`$) of a joint vector, or of the data and their errors, as arrays in the layouts above. Entries that the mask removes or that the data vector does not hold are NaN |
| `get_baryon_suppression(theory_options, point, z_grid, log10k_grid)` | the suppression $S(k,z)$ of the `bfmt` theory block as `{z: S}`, one array over $k$ per redshift, with $k$ in 1/Mpc; it builds a minimal Cobaya model (CAMB, `bfmt`, and the `one` likelihood) at the fiducial cosmology |
| `compute_probes(sup=None)` | every block at the fiducial point in the layouts above (`N`, `sigma`, `gammat_cluster`, `wcc` and `wcg` with the selection bias, `xi`, `gammat`, `wtheta`), the masked joint vector `dv`, its `chi2`, and the grids `z_grid` and `log10k_grid` ($k$ in 1/Mpc) of the CAMB tables; with `sup`, $\ln S$ is added to a copy of the nonlinear $\ln P$ table, as the likelihood does. Requires `init_cosmolike(with_data=True)` |

`get_baryon_suppression` and `compute_probes` run at the fiducial point only. Every other wrapper that computes a model takes the cosmology (`omegam`, `omegab`, `H0`, `ns`, `As_1e9`, `w`, `w0pwa`, `mnu`), the accuracy settings, and the nuisance vectors (`M`, `A1`, `B1`, `MOR`, `SEL`, ...) as keyword arguments, and falls back to the project fiducial point, which the module holds as plain constants. For example, `nw.N_cluster(MOR=[4.3, 0.943, 0.15, 0.207])` changes the mass-observable relation for one call.

Each wrapper sets the complete state of the interface on every call, so no call depends on which wrapper ran before it; the module keeps the last CAMB run, so repeated calls at one cosmology cost one CAMB run. The docstrings of the module document every argument and array layout.

# Likelihood options and nuisance parameters <a name="des_cluster_likelihood"></a>

The defaults of the two likelihoods are in `likelihood/combo_4x2pt_N.yaml` and `likelihood/combo_6x2pt_N.yaml`, which list every option with a comment; the examples list only the options whose value differs from them. The model follows arXiv:2503.13631 (the equation numbers below are those of that paper):

- The counts (eq. 16) use the Tinker mass function and halo bias (M200m) and a lognormal mass-observable relation (eqs. 18-19, pivot mass $`5\times10^{14}\,M_\odot/h`$).
- The cluster-lensing spectrum is the sum of a two-halo term (richness-weighted cluster bias times the nonlinear matter power spectrum) and a one-halo NFW term (eq. 22). The data vector holds $\Sigma = Y\gamma_t$, the Y transform of eq. 15, which involves no critical surface density. The last angular bin of every cluster-lensing row vanishes by construction and is always masked.
- $w_{cc}$ and $w_{cg}$ use a linear cluster bias times the nonlinear matter power spectrum. Below $\ell = 150$ they are computed without the Limber approximation and with redshift-space distortions, as the original CosmoLike code (`lighthouse`) and the DES analyses compute them (`cluster_adopt_limber_cc: 0`, `cluster_adopt_limber_cg: 0`).
- The selection bias (eq. 23) multiplies the data vector: $\Sigma$ and $w_{cg}$ by $b_{s1} + b_{s2}\exp(-\theta\chi(\bar z)/r_0)$, and $w_{cc}$ by its square.
- The real-space statistics are full-sky, bin-averaged Legendre projections.

## Cluster options <a name="des_cluster_options"></a>

**Table 7.** The cluster options of the likelihood yamls, their defaults and their meanings.

| key | default | meaning |
|---|---|---|
| `cluster_kernel_mode` | 0 | radial kernel of the clusters in the two-point functions: 0 = volume only, $dV/dz\,\langle\phi_i\vert z\rangle$ (what DES ran); 1 = abundance weighted |
| `cluster_selection_model` | 2 | selection bias: 0 = none; 1 = Y1, mass dependent, inside the bias mass integral; 2 = Y6, scale dependent, on the data vector (eq. 23) |
| `cluster_ytransform` | 1 | cluster lensing: 1 = $\Sigma = Y\gamma_t$ (eq. 15); 0 = $\gamma_t$. The data and covariance files must be in the same space |
| `cluster_include_ia` | 1 | 1 = intrinsic alignment of the sources in the two-halo cluster-lensing term |
| `cluster_magnification` | -2.0 | cluster magnification coefficient $C_c$ (eq. 28); 0 switches it off |
| `cluster_hmf_alpha_mode` | 0 | amplitude of the Tinker 2010 mass function: 0 = 0.368 at every redshift (what DES ran); 1 = the redshift-dependent amplitude of `halo.c` (3-9% fewer clusters at z = 0.2-0.6) |
| `cluster_adopt_limber_cc`, `cluster_adopt_limber_cg` | 0 | $w_{cc}$ and $w_{cg}$: 0 = below $\ell = 150$, the exact projection of each cluster and lens field (spherical Bessel functions, by FFTLog) with its redshift-space distortion and magnification terms, joined to the Limber spectra through the method of Fang et al. (arXiv:1911.11947); 1 = Limber at every multipole. At the largest angles the two differ by up to 67% in the highest cluster redshift bin, where the bins are thinnest |

All halo statistics use cold dark matter plus baryons (cb). Massive neutrinos free-stream out of halos, so the variance integrates CAMB's `delta_nonu` spectrum at the requested redshift, and the Lagrangian smoothing radius and mass-function density use $\rho_{cb}=\rho_{crit}(\Omega_m-\Omega_\nu)$.

FFTLog tabulates $\sigma^2_{cb}(M,a)$ and its mass slope; no scale-independent growth factor is applied to a present-day variance. The Bhattacharya concentration uses $D_{cb}(M,a)=\sigma_{cb}(M,a)/\sigma_{cb}(M,1)$ in its $D^{1.15}$ factor. This is the adopted neutrino extension of that fit, which was not calibrated with massive neutrinos.

The NFW truncation radius still defines an M200m halo relative to the total mean density. The lensing mass weight $M/\rho_m$, lensing kernels, and nonlinear matter spectra also retain total matter. The likelihood always supplies $\Omega_\nu h^2$ and the cb spectrum.

The shipped synthetic data and covariance were computed with this cb-variance calculation, so the model reproduces the data vector at the fiducial point.

The EMUL2 path requests linear `delta_nonu` power from the theory block,
with `cold_power: eisenstein_hu` and `cold_neutrino_species: 1`. The theory
rescales total power by the squared ratio of the cold and total transfer
functions of the Eisenstein–Hu fit at the same neutrino mass. All examples
fix `mnu=0.06` eV; examples 1–2 fix ΛCDM, while examples 3–5 sample CPL
dark energy. The likelihood applies no rescaling of its
own.

The [emulator accuracy test](tests/data_vector/README.md#hybrid-emulator-accuracy-test)
measures the resulting total prediction error against CAMB across the
sampled CPL points; it includes the neural-network error as well as the
cold-field approximation.

Three more keys matter for the cluster combinations:

- `integration_accuracy`: 1 for 4×2pt+N and 2 for 6×2pt+N. An earlier 4×2pt+N fiducial sweep in `tests/validation/knob_sweep.py` found that level 0 was too coarse for the Y6-like inputs: the MagLim lens redshift tails reach $z=2.99$. It measured $\Delta\chi^2=1.65$ against its high-accuracy setting at level 0 (galaxy–shear 0.92, galaxy clustering 0.47), and $\Delta\chi^2=0.048$ at level 1, for about 30% more CosmoLike time. The cluster blocks contributed $\Delta\chi^2=6\times10^{-3}$ either way.

  For 6×2pt+N, global level 2 is tested at the 25 focused points: all 25 pass against both refined calculations, with maximum $\Delta\chi^2=0.139$, below 0.2. [Native integration results](tests/data_vector/README.md#native_integration_accuracy) give the pointwise check and postprocessing study.
- `accuracyboost`. The MCMC examples use 1. The earlier fiducial sweep reached 2; the data-vector accuracy check raises it to 3, and the FoM convergence ladder tests 4 as a numerical reference. These higher settings do not change the MCMC examples.
- `IA_model: 0`. The intrinsic-alignment model is NLA: the cluster lensing code has no TATT.

Galaxy clustering is non-Limber below $\ell = 150$ (`adopt_limber_gg: 0`). Galaxy-galaxy lensing and cosmic shear are Limber at every multipole (`adopt_limber_gs: 1`, `adopt_limber_ss: 1`) in every likelihood and example; the [cosmic-shear projection check](tests/data_vector/README.md#nonlimber_ss) gives the measurements behind the shear choice. The likelihoods refuse baryon PCAs with clusters.

## Nuisance parameters <a name="des_cluster_params"></a>

The nuisance parameters and their priors come from the likelihood defaults `likelihood/params_cluster.yaml`, `likelihood/params_lens_maglim.yaml`, and `likelihood/params_source_y6.yaml`, so the examples do not list them in their `params` block. The fiducial values are those of Table I of arXiv:2503.13631, the point of the synthetic data vector.

**Table 8.** The cluster nuisance parameters (`params_cluster.yaml`).

| name | meaning | fiducial | prior |
|---|---|---|---|
| `DES_CL_LNLAMBDA0` | $\ln\lambda_0$, amplitude of the mass-observable relation (eq. 19) | 4.26 | flat [2, 5] |
| `DES_CL_A_LAMBDA` | $A_{\ln\lambda}$, slope of the relation in $\ln M$ | 0.943 | flat [0.1, 1.5] |
| `DES_CL_B_LAMBDA` | $B_{\ln\lambda}$, slope of the relation in $\ln(1+z)$ | 0.207 | flat [-5, 5] |
| `DES_CL_SIGMA_INT` | $\sigma_{\rm int}$, intrinsic scatter of the relation (eq. 18) | 0.15 | flat [0.1, 1] |
| `DES_CL_BS1` | $b_{s1}$, selection bias (eq. 23) | 1.1 | flat [1, 2] |
| `DES_CL_BS2` | $b_{s2}$, selection bias (eq. 23) | 0.2 | flat [-1, 1] |
| `DES_CL_R0` | $r_0$, scale of the selection bias, in comoving ${\rm Mpc}/h$ | 30 | flat [10, 60] |
| `DES_CL_BSZ` | power of $(1+\bar z)/1.45$ multiplying the selection factor; 0 is the paper's model | 0 | fixed |

The four selection names serve both selection models. The Y6 model
(`cluster_selection_model: 2`, the default) reads them as the table says.
The Y1 model (`cluster_selection_model: 1`) multiplies the halo bias
inside its mass integral by
$b_{s0}\,(M/M_{\rm piv})^{b_{s1}}\,((1+z)/1.45)^{b_{s2}}$, with the
mass-observable pivot $M_{\rm piv} = 5\times10^{14}\,M_\odot/h$,
the amplitude $b_{s0}$ from `DES_CL_BS1`, the mass slope $b_{s1}$ from
`DES_CL_BS2` and the redshift power $b_{s2}$ from `DES_CL_BSZ`; it does
not read
`DES_CL_R0`.

**Table 9.** The source nuisance parameters (`params_source_y6.yaml`).

| name | meaning | fiducial | prior |
|---|---|---|---|
| `DES_DZ_S1` ... `DES_DZ_S4` | photo-z shift of each source bin | 0.034, 0.028, 0.011, -0.010 | Gaussian, width 0.018, 0.013, 0.006, 0.013 |
| `DES_M1` ... `DES_M4` | shear calibration of each source bin | 0 | Gaussian, width 0.008, 0.013, 0.009, 0.012 |
| `DES_A1_1` | NLA amplitude $a_1$ | 0 | flat [-5, 5] |
| `DES_A1_2` | NLA redshift power $\eta_1$ | 0 | Gaussian, width 3 |
| `DES_A2_1`, `DES_A2_2`, `DES_BTA_1` | TATT terms, unused under NLA | 0, 0, 1 | fixed |

**Table 10.** The MagLim lens nuisance parameters (`params_lens_maglim.yaml`).

| name | meaning | fiducial | prior |
|---|---|---|---|
| `DES_DZ_L1` ... `DES_DZ_L6` | photo-z shift of each lens bin | 0.005, 0.003, 0.001, -0.002, 0.001, 0.008 | Gaussian, width 0.007, 0.011, 0.006, 0.006, 0.01, 0.01 |
| `DES_B1_1` ... `DES_B1_6` | linear galaxy bias of each lens bin | 1.42, 1.66, 1.70, 1.62, 1.78, 1.75 | flat [0.8, 3] |
| `DES_PM1` ... `DES_PM6` | point mass of galaxy-galaxy lensing, in units of $10^{13}\,M_\odot/h$ | 0 | flat [-100, 100] |
| `DES_BMAG_1` ... `DES_BMAG_6` | magnification coefficient of each lens bin | -1.57, -1.70, -0.25, 1.50, 2.22, 2.80 | fixed |
| `DES_DZ2_L1` ... `DES_DZ2_L6` | photo-z stretch of each lens bin | 1 | fixed |
| `DES_B2_1` ... `DES_B2_6` | nonlinear galaxy bias (the model is linear bias) | 0 | fixed |

4x2pt + N uses lens bins 1-3 only and has no galaxy-galaxy lensing block, so `combo_4x2pt_N.yaml` fixes the bias and the photo-z shift of lens bins 4-6 at their fiducial values and the six point masses at zero (its `fixed_params` block): these parameters enter only blocks that the 4x2pt + N mask removes. 6x2pt + N samples the bias and the photo-z shift of all six bins and the six point masses. The clusters have no photo-z nuisance parameter: their redshift selection enters through the fixed kernels $\langle\phi_i|z\rangle$ of `data/des_y6_cluster.nz`.

[likelihood/README.md](likelihood/README.md) lists, for every likelihood of this project, what its `fixed_params` block fixes and which parameters it must not vary, with the reason for each.

The fiducial cosmology of the synthetic data is `As_1e9` = 2.19, `ns` = 0.96859, `H0` = 69, `omegab` = 0.048, `omegam` = 0.3, $\Omega_\nu h^2 = 0.00083$ (`mnu` = 0.077 eV), and $w = -1$.

# Synthetic data <a name="des_cluster_data"></a>

The synthetic data set is Y6-like in the following sense: the lens and source redshift distributions are the n(z) files of the DES Y6 code comparison kept in the repository of the original CosmoLike cluster code (`lighthouse`), the scale cuts follow arXiv:2503.13631, and the survey area is 4143 deg$^2$ (the DES Y3 cluster footprint of arXiv:2503.13632). The richness edge, fixed neutrino mass, NLA-only cluster lensing, and some cosmological priors differ from the paper's Table I, as specified in the examples. The data vector is the model of this code at that point, without noise.

The covariance is Gaussian: for the two-point blocks, the full-sky, bin-averaged Gaussian term with shape and shot noise (with the Y transform applied to the cluster-lensing rows); for the counts, Poisson plus sample variance within each cluster redshift bin. Its spectra are those of the likelihood: below $\ell = 150$ the clustering spectra of $w_{gg}$, $w_{cc}$ and $w_{cg}$ are non-Limber with redshift-space distortions (computed by the Python reference with spherical Bessel functions, not by FFTLog), and every other spectrum is Limber.

The cross-covariance between the counts and the two-point blocks is zero, and the covariance has no super-sample and no trispectrum term. The signal-to-noise of the data vector is 110 for 4x2pt + N and 157 for 6x2pt + N. The files use the cb variance of the halo model and the non-Limber $w_{cc}$ and $w_{cg}$.

## Files <a name="des_cluster_data_files"></a>

**Table 11.** The files of `data/` that the cluster likelihoods read.

| file | content |
|---|---|
| `des_cluster_y6.dataset` | the base dataset descriptor: file names, binning, cluster redshift and richness edges, survey area, and the lens bin paired with each cluster redshift bin in $w_{cg}$ |
| `des_cluster_y6_4x2ptN.dataset` | the descriptor `combo_4x2pt_N` loads: the base descriptor with the 4x2pt + N mask |
| `des_cluster_y6_6x2ptN.dataset` | the descriptor `combo_6x2pt_N` loads: the base descriptor with the 6x2pt + N mask |
| `des_cluster_y6.datavector` | the joint synthetic data vector (2812 entries; columns: index, value) |
| `des_cluster_y6_cov.npy` | the joint covariance: the upper triangle with the diagonal, row by row, as a binary float64 NumPy array (32 MB; cosmolike reads it directly, and `numpy.load` returns the packed triangle). Stored with Git LFS |
| `des_cluster_y6_4x2ptN.mask` | the scale-cut mask of 4x2pt + N |
| `des_cluster_y6_6x2ptN.mask` | the scale-cut mask of 6x2pt + N |
| `des_y6_maglim.nz` | redshift distributions of the six MagLim lens bins. The z column holds left bin edges (`photoz_zmid_convention: 0`) |
| `des_y6_source.nz` | redshift distributions of the four source bins. The z column holds left bin edges (`photoz_zmid_convention: 0`) |
| `des_y6_cluster.nz` | the selection kernels $\langle\phi_i\vert z\rangle$ of the three cluster redshift bins: the probability that a cluster at true redshift z lands in each $z_\lambda$ bin. It is a probability, not a normalized distribution, and it is sampled at z (no half-cell offset): the dataset key `cluster_zmid_convention = 1`. A table that lists left cell edges instead, as the DES and `lighthouse` tables do, needs `cluster_zmid_convention = 0`, and each value then belongs half a cell higher |
| `y3_redmapper_counts.txt` | the DES Y3 redMaPPer counts per redshift and richness bin, from the public Y3 catalog. The model does not read it: `make_synthetic_data.py` compares the model counts with it, and `make_cluster_mask.py` reads it for an optional cut on $w_{cc}$ that is off by default |

Two dataset keys are optional:

- `cluster_area_file`: a table of the survey area of the cluster sample (columns z and deg$`^2`$). A volume-limited cluster sample loses the parts of the footprint that are too shallow to detect clusters at redshift z, so its area falls at high z; with the key, the counts integrate that area. Without it, the counts use `survey_area_deg2` at every redshift, the setting of the synthetic data and of forecasts. The DES Y6 project's saved redMaPPer area table falls to about 69% of its low-redshift value at z = 0.65 and 8% at z = 0.75. This project does not apply that table to its synthetic data.
- `cluster_zmid_convention`: what the z column of `nz_cluster_file` means (default 1, sample points; 0, left cell edges), with the encoding of the galaxy `photoz_zmid_convention`.

The remaining files (`des_y3_real.dataset`, `des_y3_unblinded_final.txt`, `des_y3_cov_unblinded_final.txt`, `des_y3_lens.nz`, `des_y3_source.nz`, `3x2pt_baseline.mask`, `ones.mask`, `pca.txt`, `baryons_logPkR.h5`) are a copy of the DES Y3 3x2pt data set of the project des_y3. The galaxy-only likelihoods of this project (`cosmic_shear`, `combo_3x2pt`, `combo_2x2pt`) point at it, as do their examples `EXAMPLE_EVALUATE3.yaml` (cosmic shear) and `EXAMPLE_EVALUATE4.yaml` (3x2pt) and their unit tests; the cluster likelihoods do not use it.

The scale cuts are defined at the mean redshift of each bin, at the fiducial cosmology: a point survives when its angle exceeds $R/\chi(\bar z)$, with $R = 2\,{\rm Mpc}/h$ for cluster lensing, $8\,{\rm Mpc}/h$ for $w_{cg}$ and $w_{gg}$, $16\,{\rm Mpc}/h$ for $w_{cc}$, and $6\,{\rm Mpc}/h$ for galaxy-galaxy lensing; cosmic shear uses a table of minimum angles per source pair. In cluster lensing, a (cluster bin, source bin) pair is masked entirely when the cluster bin's upper edge lies above the mean redshift of the source bin.

## Regenerating the data <a name="des_cluster_data_scripts"></a>

The scripts are in `scripts/`. The commands below assume the Conda cocoa environment is active, `start_cocoa.sh` was sourced, and the current folder is the cocoa main folder `cocoa/Cocoa`. Each script documents its options in its header. Table 12 lists the scripts in their order.

**Table 12.** The scripts that regenerate the data, in order.

| step | script | writes | notes |
|---|---|---|---|
| 1 | `make_des_y6_nz.py` | `des_y6_maglim.nz`, `des_y6_source.nz` | converts the lens and source n(z) of the DES Y6 code comparison of the `lighthouse` repository to the cosmolike n(z) format. The default input path is a local checkout of that repository: pass `--lens-in` and `--source-in` |
| 2 | `make_cluster_zdist.py` | `des_y6_cluster.nz` | tabulates the selection kernels for a Gaussian cluster photo-z of width $0.006\,(1+z)$ on a uniform grid (`--edges`, `--sigma0`, `--sigma-per-bin`, `--tophat`) |
| 3 | `make_y3_redmapper_counts.py` | `y3_redmapper_counts.txt` | tabulates the counts of the public DES Y3 redMaPPer catalog (`--h5` or `--npz`) |
| 4 | `make_cluster_mask.py` | the two masks | applies the scale cuts above; the radii, the rule for the bin angle, and the choice of $\bar z$ are options |
| 5 | `make_synthetic_data.py` | `des_cluster_y6.datavector`, `des_cluster_y6_cov.npy` | computes the data vector with the compiled code and the covariance with the Python reference (`tests/reference/ref_covariance_full.py`), checks the layout, the positive definiteness of the covariance under each mask, and the signal-to-noise per block, and asserts $\chi^2 < 10^{-6}$ at the fiducial for both combinations |

For example, steps 4 and 5 are

    python ./projects/des_cluster/scripts/make_cluster_mask.py

and

    python ./projects/des_cluster/scripts/make_synthetic_data.py --threads 3

> [!NOTE]
> The frozen regression checks of the unit tests read their own copy of the data vector, the n(z), the covariance, the examples and the likelihood defaults, the snapshot in `tests/frozen/`, so a change to these files does not reach them. The data-vector guide's [FAQ: What does this project's snapshot hold?](tests/data_vector/README.md#frozen_copy) lists what the snapshot holds. To carry a deliberate change into the snapshot, follow the maintainer guide of the shared test units of Cosmolike Core (`MAINTAINERS.md`), section "The frozen snapshot".

# Unit tests and validation tools <a name="des_cluster_unit_tests"></a>

The `tests/` folder compares likelihood predictions against stored reference
values, checks for race conditions from OpenMP threading, and measures the
numerical error of the default accuracy settings.
[tests/README.md](tests/README.md) describes the checks, how to run them,
and the stored input snapshots.

# Status and known limitations <a name="des_cluster_status"></a>

The port is complete for the model described above: the two likelihoods run, the compiled code is validated against an independent Python reference, and the unit tests cover both combinations. [PORT_PLAN.md](PORT_PLAN.md) (section 7) holds the detailed status. The items below are open.

- **The data are synthetic.** The supplied data vector is a noiseless
  fiducial model, and its covariance is analytic Gaussian: it has no
  count–two-point cross block, SSC or trispectrum term. The separate
  [covariance notebook](#computing_covariances) computes a joint forecast
  with SSC and a biased-tracer cNG approximation. It does not replace the
  supplied likelihood covariance or include every discrete-halo term.
- **Non-Limber $w_{cc}$ and $w_{cg}$ differ from the original CosmoLike code in one approximation.** That code computes the non-Limber spectrum of the first richness pair of each cluster redshift bin and rescales it by a ratio of cluster biases at the bin midpoint for the other pairs; this code computes every pair from its own radial kernels. Against it, in the Cardinal setup of arXiv:2503.13631, the pair both codes compute exactly agrees to 0.2-1.0%, and the rescaled pairs differ by up to 7% for the richest pair of the highest redshift bin.
- **Cluster lensing has NLA intrinsic alignment only.** There is no TATT in the cluster lensing code, and the examples run NLA in every block.
- **Neutrinos in the halo mass function.** The cluster combinations use the cold dark matter + baryon prescription described in [Cluster options](#des_cluster_options) with one massive neutrino state in CAMB, while DES ran three degenerate ones; the two differ by up to 2.6% in the counts at the same $\Omega_\nu h^2$. One state is the convention of the CosmoLike projects. The emulator route obtains cold-matter power through the provider's Eisenstein–Hu cold/total conversion.
- **Emulated Boltzmann inputs.** The EMUL2 examples fix the neutrino mass at 0.06 eV. Their cluster accuracy against CAMB is measured by the [saved broad and focused comparison](tests/data_vector/README.md#hybrid-emulator-accuracy-test); the comparison is advisory until the cluster counts meet the stated prediction-distance target.
- **The Y1 switches are not validated end to end.** The options that reproduce the DES Y1 choices (`cluster_selection_model: 1`, `cluster_ytransform: 0`, and the magnification and intrinsic-alignment switches) exist, but only the defaults have been validated.
- **No parameter-recovery chain.** No MCMC recovers the input parameters from the synthetic data, and no independent review checks the model against the paper.
- **Thread scaling.** Going from 4 to 8 threads gains only a factor of 1.4 on 6x2pt + N; the cause has not been measured. Two optimizations of the cluster tables are left (the one-halo table, and the $w_{cc}$ and $w_{cg}$ spectra tables).
- **No response functions for the cluster blocks.** The data-vector plotting functions of `cosmolike_notebook_utils` have a cluster version (`plot_datavectors_cluster.py`); the response helper (`plot_response_function` in `plot_diagnostics.py`) does not.

# Computing covariances <a name="computing_covariances"></a>

The covariance tools compute Gaussian (G), super-sample (SSC), connected
non-Gaussian (cNG) and total matrices before scale cuts. The example is a
joint 6×2pt + counts forecast whose Gaussian spectra are non-Limber with
redshift-space distortions at low multipoles for every pair with a galaxy
or cluster leg, as the likelihood's clustering spectra are; SSC and cNG
are Limber.
[covariance/README.md](covariance/README.md) explains compilation, the production
CLI, exploratory notebooks, accuracy settings and output files.

# Appendices about accuracy settings and priors <a name="appendix_accuracy"></a><a name="appendix"></a>

## FAQ: Which accuracy settings are available? <a name="accuracy"></a>

The Cosmolike Core README explains every data-vector accuracy setting,
in its FAQ "Which accuracy settings are available?". In this project they are in
the likelihood YAMLs ([`likelihood/combo_3x2pt.yaml`](likelihood/combo_3x2pt.yaml)
and the others), each with a comment. The `likelihood` block of an
example YAML overrides them.

- **Covariance.** The `covariance` block of the evaluate YAML holds
  separate settings, listed in the [covariance accuracy table](covariance/README.md#accuracy-settings).
  A data-vector setting does not refine the covariance.
- **CAMB.** `AccuracyBoost`, `k_per_logint` and `kmax` in the theory
  block refine CAMB, not CosmoLike.
- **n(z) reconstruction.** `photoz_histogram_akima` and
  `photoz_histogram_akima_factor` choose the reconstruction; they are not
  accuracy settings. The [reconstruction comparisons](tests/README.md#optional_studies)
  show their effect.

## FAQ: Which accuracy settings should I choose? <a name="accuracy_choice"></a>

The examples already use the recommended settings. The tests select
them, and each use takes its values from one place:

- **Sampling** (MCMC, Nautilus, minimization, profiles and evaluate):
  the likelihood YAMLs and the examples' `likelihood`-block overrides,
  which the
  [native integration check](tests/data_vector/README.md#native_integration_accuracy) and the
  [N-random-models check](tests/data_vector/README.md#nmodels_check) test.
- **Importance sampling of a finished chain:** the postprocessing refinement of the
  [native integration check](tests/data_vector/README.md#native_integration_results).
- **Fisher derivatives:** the Fisher setting of the
  [FoM convergence check](tests/data_vector/README.md#fom-convergence),
  with both non-Limber early exits off.
- **Covariance:** the [covariance test guide](tests/covariance/README.md#convergence)
  compares the forecast for covariances computed at more accurate
  settings.

The [data-vector test guide](tests/data_vector/README.md) defines the $`\Delta\chi^2`$ criterion behind these
choices. A larger setting is not a general claim of convergence:
the test guides state what each check verifies.

## FAQ: Which prior cuts do the examples apply? <a name="accuracy_prior_cuts"></a>

Every example keeps its priors inside the box of Table 13, which the unit
tests also use for their parameter points. The EMUL2 examples (the hybrid
emulator) add tighter limits on $`w_0`$ and $`w_0+w_a`$. The neutrino mass
is fixed at $`\Sigma m_\nu = 0.06`$ eV.

**Table 13.** The prior box of the CAMB and the EMUL2 examples.

| Parameter | CAMB examples | EMUL2 examples |
| --- | --- | --- |
| $`\Omega_m`$ | $`0.2 < \Omega_m < 0.475`$ | same |
| $`A_s`$ | $`1 < 10^9 A_s \le 3.5`$ | same |
| $`H_0`$ | $`H_0 < 85`$ km/s/Mpc | same |
| $`n_s`$ | $`0.89 \le n_s \le 1.04`$ | same |
| $`\Omega_b h^2`$ | $`\Omega_b h^2 < 0.035`$ | same |
| $`w_0`$ | $`-2 < w_0 \le -0.01`$ | $`-1.35 \le w_0 \le -0.01`$ |
| $`w_0+w_a`$ | $`-3 \le w_0+w_a < -0.4`$ | $`-3 \le w_0+w_a \le -0.7`$ |

The YAML `prior` block holds the cuts that a single parameter range cannot
express:

- `emulator_omegabh2_cap`: $`\Omega_b h^2 < 0.035`$;
- `emulator_w_cap` and `emulator_w0pwa_cap`, in the EMUL2 examples: the
  $`w_0`$ and $`w_0+w_a`$ limits;
- `amplitude_cut`: $`(A_s/A_s^{\rm fid})(b_i/b_i^{\rm fid})^2 \le 8`$ in
  every sampled lens bin, where $`A_s^{\rm fid}`$ and $`b_i^{\rm fid}`$ are
  the fiducial values written in the cut.

A case with a narrower prior keeps that restriction. The analysis cuts and
the trained emulator's support are listed separately in the
[emulator comparison guide](tests/data_vector/README.md#emulator_training_range).

## FAQ: Which priors does EuclidEmulator2 need? <a name="ee2_priors"></a>

The likelihood option `non_linear_emul` selects the nonlinear matter power
spectrum. The examples use `non_linear_emul: 2`, CAMB's HMCode2020. Option 1
multiplies the linear spectrum by the EuclidEmulator2 boost
([Euclid Collaboration: Knabenhans et al. 2021](https://arxiv.org/abs/2010.11288)).

EuclidEmulator2 accepts only the parameter box of its training simulations,
which is much narrower than the
[example priors](#accuracy_prior_cuts). Before you set
`non_linear_emul: 1`, put every sampled prior inside the box of Table 14.

**Table 14.** The parameter box of the EuclidEmulator2 training simulations.

| Parameter | EuclidEmulator2 range |
| --- | --- |
| $`\Omega_m`$ | $`0.24 \le \Omega_m \le 0.40`$ |
| $`\Omega_b`$ | $`0.04 \le \Omega_b \le 0.06`$ |
| $`A_s`$ | $`1.7 \le 10^9 A_s \le 2.5`$ |
| $`n_s`$ | $`0.92 \le n_s \le 1.00`$ |
| $`h = H_0/100`$ | $`0.61 \le h \le 0.73`$ |
| $`w_0`$ | $`-1.3 \le w_0 \le -0.7`$ |
| $`w_a`$ | $`-0.7 \le w_a \le 0.5`$ |
| $`\Sigma m_\nu`$ | $`0 \le \Sigma m_\nu \le 0.15`$ eV |

> [!Warning]
> Outside this box, EuclidEmulator2 raises an error. With Cobaya's default
> `stop_at_error: False`, the point gets zero likelihood and no message
> appears at the default log level. The box then is a hidden prior that
> cuts the posterior at its edges. Keep the fiducial model well inside the
> box, so that Fisher derivatives and test draws around it stay inside too.

The paper validates percent-level accuracy for $`z \le 3`$ and
$`0.01 \le k \le 10\,h/{\rm Mpc}`$. The likelihood asks EuclidEmulator2 only
for $`z < 10`$ and $`8.73\times10^{-3} \le k \le 9.41\,h/{\rm Mpc}`$.
