#!/bin/bash
# Sourced in stage 2 after survey_draws. The free-bias study runs on the
# optical cases only: 2x2pt and 3x2pt, each with NLA and with TATT. The
# cluster cases are out: their cluster-galaxy clustering (cg) takes the
# linear bias b1 alone and stops on a nonzero quadratic bias b2, which
# this study varies.

if [ -z "${RUN_DIR:-}" ]; then
  pfail 'RUN_DIR'
  return 1
fi

for LABEL in 2x2pt 3x2pt 2x2pt_tatt 3x2pt_tatt; do
  # On resume, a finished step of this label is checked first against
  # this run's settings, in a subshell ( ) with the step settings and
  # its output saved in logs/bias_verify_<label>.log. When the check
  # fails, printf appends the three lines "bias_check_<label> 0",
  # "bias_fisher_<label> 0" and "bias_compare_<label> 0" to progress.txt
  # (each %s takes the next word), so the three steps run again:
  #   bias_compare finished -> --verify-results (the comparison too)
  #   an earlier step only  -> --verify
  #   no step finished      -> no check
  if step_done "bias_check_${LABEL}" || step_done "bias_fisher_${LABEL}" || \
      step_done "bias_compare_${LABEL}"; then
    BIAS_VERIFY_OPTION=--verify
    if step_done "bias_compare_${LABEL}"; then
      BIAS_VERIFY_OPTION=--verify-results
    fi
    if ! (
      step_environment
      "${PYTHON:?}" "${CORE_DIR:?}/shared_test_units/worker_process.py" \
        "${CORE_DIR:?}/shared_test_units/survey_reporting.py" bias \
        --project "${PROJECT_DIR:?}" --case "${LABEL}" --run "${RUN_DIR:?}" \
        "${BIAS_VERIFY_OPTION}"
    ) > "${RUN_DIR:?}/logs/bias_verify_${LABEL}.log" 2>&1; then
      printf '  Refreshing bias study for %s.\n' "${LABEL}"
      printf 'bias_check_%s 0\nbias_fisher_%s 0\nbias_compare_%s 0\n' \
        "${LABEL}" "${LABEL}" "${LABEL}" >> "${PROGRESS:?}" \
        || { error "WRITE ${PROGRESS}"; return 1; }
    fi
  fi
  run_step "bias_check_${LABEL}" 1 \
    "${CORE_DIR:?}/shared_test_units/survey_reporting.py" bias \
    --project "${PROJECT_DIR:?}" \
    --case "${LABEL}" \
    --run "${RUN_DIR:?}" \
    --check \
    || { error "STEP FAILED: bias_check_${LABEL}"; return 1; }
  run_step "bias_fisher_${LABEL}" "${RANKS:?}" \
    "${CORE_DIR:?}/shared_test_units/survey_reporting.py" bias \
    --project "${PROJECT_DIR:?}" \
    --case "${LABEL}" \
    --run "${RUN_DIR:?}" \
    --fisher --mpi \
    || { error "STEP FAILED: bias_fisher_${LABEL}"; return 1; }
  run_step "bias_compare_${LABEL}" "${RANKS:?}" \
    "${CORE_DIR:?}/shared_test_units/survey_reporting.py" bias \
    --project "${PROJECT_DIR:?}" \
    --case "${LABEL}" \
    --run "${RUN_DIR:?}" \
    --mpi \
    || warning "TEST FAILED: bias_compare_${LABEL}"
done
unset -v LABEL BIAS_VERIFY_OPTION
