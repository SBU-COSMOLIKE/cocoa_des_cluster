---
name: des-cluster-dev
description: >-
  Use for any work in Cocoa/projects/des_cluster: likelihoods, yamls,
  notebooks, tests, scripts, READMEs, emulators and FoM checks. DES Y6-style
  clusters + 3x2pt joint analysis on synthetic data.
---

# DES clusters (des_cluster)

DES Y6-style joint analysis of galaxy clusters, galaxy clustering and weak
lensing ([arXiv:2503.13631](https://arxiv.org/abs/2503.13631)); the cluster
code is a port of the original CosmoLike cluster code into `cosmolike_core`
(files ending in `_cluster`). [PORT_PLAN.md](../../../PORT_PLAN.md) records
the model, the design decisions, the validation and the status of the port.
The code and examples are in alpha stage: read the README's
"Status and known limitations" before using results.

All data are synthetic: no public DES cluster data vectors or covariances
exist, so the data vector is the model at the fiducial point of the paper and
the covariance is analytic Gaussian. Nothing here is a DES measurement.

## Files an agent needs

- likelihood/: `_cosmolike_prototype_base.py`; the headline combos
  `combo_4x2pt_N` (CL+GC) and `combo_6x2pt_N` (CL+3x2pt), which share one
  2812-entry joint data vector and covariance and differ only in the
  scale-cut mask (the README tabulates the seven blocks `ss`, `gs`, `gg`,
  `cg`, `N`, `cc`, `cs`); plus `cosmic_shear`, `combo_2x2pt`, `combo_3x2pt`.
  Parameter files per sample: `params_cluster.yaml`,
  `params_lens_maglim.yaml`, `params_lens_redmagic.yaml`,
  `params_source.yaml`, `params_source_y6.yaml`.
- EXAMPLE families at the project root: `EXAMPLE_EVALUATE1-4` (1-2 with
  notebooks), `EXAMPLE_EVALUATE_COVARIANCE.*`, `EXAMPLE_MCMC1-2` and
  `EXAMPLE_EMUL2_*` (hybrid), including `EXAMPLE_EMUL2_BENCHMARK1-2`.
- interface/: `interface.cpp`, the compiled stub
  `cosmolike_des_cluster_interface.py` and one wrappers module
  `cosmolike_des_cluster_notebook_wrappers.py` — never a third wrapper file.
- [tests/README.md](../../../tests/README.md) routes the sectors
  (data_vector/ on the `frozen/` snapshot, covariance/, studies/) plus this
  project's validation tools: `reference/` (independent Python model),
  `validation/compare_reference.py`, `lighthouse_reference/` (original-code
  outputs), `check_matter_emulator_support.py` and
  `compare_cold_total_power.py`.
- [covariance/README.md](../../../covariance/README.md) and the README's
  "Synthetic data" and "Regenerating the data" sections describe the data
  files and how to rebuild them.

## Differences from lsst_y1, with their reasons

- Cluster probes: cluster counts, cluster lensing, cluster clustering and
  cluster x galaxy clustering blocks, with mass-observable-relation and
  selection nuisances (`params_cluster.yaml`) — required by the cluster
  likelihood of the paper.
- Synthetic data vector and analytic covariance — no public DES cluster data
  exist (README warning).

## Shared guidance

- Emulator accuracy and cheap FoM tests follow Cocoa's
  [emulator accuracy and cheap FoM guidance](../../../../../../.claude/skills/cocoa-maintenance/SKILL.md#emulator-accuracy-and-cheap-fom-tests-keep-their-purposes-separate);
  the benchmark and FoM recipes live only there.
- For ordinary MCMC, evaluate, Nautilus, minimization and profiles, save
  25 focused and 25 broad draws per configuration. Vary cosmology and nuisance
  parameters together, reuse fixed-seed points and keep known failures as
  separate checks. Prefer these samples to a sample of a check's own:
  points far from the fiducial usually belong to the N-models check.
  Use posterior or Fisher draws for the focus. Keep every
  point, focused or broad, inside the emulator-friendly region (Cocoa
  maintenance skill, section "The emulator-friendly region for tests").
  Require $\Delta\chi^2<0.2$ there with the full retained covariance. Broad
  misses guide postprocessing. Broad-prior failures, however many, do not by
  themselves justify higher ordinary defaults. Select by golden rule 1 of the
  Cocoa maintenance skill (fixed scripted order, local controls first, 10%
  rule on committed times); timings taken during a run never select.
  Timings are descriptive across machines; apply YAML changes explicitly.
  Start the Fisher screen at those ordinary controls with the same cap and
  both early exits disabled. Use a short global High/Higher/Highest ladder
  and the approximate FoM from selected refined derivatives only.
- Check every change against the
  [golden rules](../../../../../../.claude/skills/cocoa-maintenance/SKILL.md#golden-rules-check-every-change-against-these).
- Before any expensive test run (FoM ladder, Fisher reference, E5, N-models,
  refreeze), check every configuration it reads twice against the current
  standard (golden rule 13): HMCode2020, N_eff 3.046, each example's pinned
  CAMB set,
  MCMC accuracy for route comparisons, Fisher settings only for derivatives.
- C, interface and performance work follows the core
  [cosmolike-dev skill](../../../../../external_modules/code/cosmolike_core/.claude/skills/cosmolike-dev/SKILL.md).

## LaTeX notes: check every build

Before installing a note's PDF (`notes/<note>/`), check the build:
- The log has no errors and no undefined references or citations, and
  it reports `Output written on <note>.pdf (N pages ...)`.
- The PDF text has no `??`. This command prints nothing:
  `gs -q -dNOPAUSE -dBATCH -sDEVICE=txtwrite -o - <note>.pdf | grep -n '??'`
  (`pdftotext <note>.pdf -` works too where poppler is installed).
- Render every page and look at them:
  `gs -q -dNOPAUSE -dBATCH -sDEVICE=png16m -r60 -o page-%03d.png <note>.pdf`.
  No page holds only a figure and white space, and each float sits near
  its first reference.
- The file starts with `%PDF` and ends with `%%EOF`; a build cut short
  leaves a truncated PDF.
