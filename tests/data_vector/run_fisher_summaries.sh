#!/bin/bash
# Run-local LCDM Fisher references for optical and cluster vectors.
# Sourced in stage 1 by run_numerical_accuracy.sh, with --with-fisher.
# For each probe label, fisher_prepare_<label> (survey_reporting.py fisher of
# shared_test_units/) writes the label's case of accuracy_run.py as a
# benchmark yaml, RUN/survey_fisher/<label>_benchmark.yaml; then
# fisher_summary_lcdm_<label> computes its Fisher matrix into
# RUN/survey_fisher/<label>/fom_summary/. The survey draws keep their joint
# Fisher fit and point bank beside it, in
# RUN/survey_fisher/<label>/point_reference/, which no step here moves.
#
# run_fisher_step (shared_test_units/fisher_resume.sh of cosmolike_core):
#   - complete output with a failed 1% FoM verdict: the step warns and
#     stays unfinished, so the run ends with status 1; a resume reuses
#     this output and does not compute it again;
#   - any other failure ends the run;
#   - on resume, archive_incomplete_step first moves the folder of any
#     other unfinished step to RUN/incomplete/<step>_<YYYYMMDDTHHMMSS>.

source "${CORE_DIR:?}/shared_test_units/archive_incomplete_step.sh" || return 1
source "${CORE_DIR:?}/shared_test_units/fisher_resume.sh" || return 1

if [ "${WITH_FISHER:?}" = 1 ]; then
  # the run folder as an absolute path, with symbolic links resolved
  # (pwd -P); $(...) runs the cd in a subshell, so this shell stays in
  # Cocoa/
  RUN_ABS="$(cd "${RUN_DIR:?}" && pwd -P)" || return 1
  for LABEL in shear shear_tatt 3x2pt 3x2pt_tatt 4x2pt_N 6x2pt_N; do
    CONFIG="${RUN_ABS:?}/survey_fisher/${LABEL}_benchmark.yaml"
    OUTPUT="${RUN_ABS:?}/survey_fisher/${LABEL}/fom_summary"
    run_step "fisher_prepare_${LABEL}" 1 \
      "${CORE_DIR:?}/shared_test_units/survey_reporting.py" fisher \
      --project "${PROJECT_DIR:?}" \
      --case "${LABEL}" \
      --output "${CONFIG}" \
      || { error "STEP FAILED: fisher_prepare_${LABEL}"; return 1; }
    # ${LABEL%%_*}: LABEL without its longest ending that starts with _,
    # that is, the text before the first _:
    #   shear_tatt -> shear     3x2pt -> 3x2pt     4x2pt_N -> 4x2pt
    # The optical probes use survey_fisher_optical.py; the cluster probes
    # (4x2pt_N, 6x2pt_N) use check_fom_convergence.py.
    if [ "${LABEL%%_*}" = shear ] || [ "${LABEL%%_*}" = 3x2pt ]; then
      DRIVER="${DATA_VECTOR_DIR:?}/survey_fisher_optical.py"
    else
      DRIVER="${TESTS_DIR:?}/check_fom_convergence.py"
    fi
    run_fisher_step "fisher_summary_lcdm_${LABEL}" "${OUTPUT}" contours "${RANKS:?}" \
      "${DRIVER}" --mpi --configuration "${CONFIG}" \
      --output "${OUTPUT}" \
      --save-fisher-contours \
      || return 1
  done
fi
unset -v LABEL CONFIG OUTPUT DRIVER
unset -v RUN_ABS
