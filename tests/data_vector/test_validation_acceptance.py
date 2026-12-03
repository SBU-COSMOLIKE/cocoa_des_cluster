"""Check that the independent reference command fails on failed comparisons.

validation/compare_reference.py compares the compiled cluster code with
an independent Python model (tests/reference/), table by table. Each
row of a table has the status "ok" or "MISS" (outside its target), and
run_validation turns those rows into the final verdict. Only the matched
inputs, the matched nuisance parameters, the production inputs and the
Boolean thread and return-to-point checks are required. The diagnostic
table (a reference with a truncated source kernel, different physics on
purpose) stays advisory.

The full comparison takes minutes, so this test replaces every
expensive step of the command with a stand-in that returns a short,
known table, and runs the real run_validation function. For each kind
of failure it checks that the command raises after writing its JSON
record, so a failed run can still be diagnosed. A failure here means
the acceptance rule of run_validation changed.
"""
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "validation"))
import compare_reference as validation


@pytest.mark.parametrize(
    "failure",
    [
        None,
        "matched",
        "nuisance",
        "production",
        "determinism",
        "diagnostic",
    ],
)
def test_required_failures_raise_after_recording(
    tmp_path,  # pytest's fresh temporary folder (cache and JSON file)
    monkeypatch,  # pytest helper for temporarily replacing the tested behavior
    failure,  # requested failure location or None
):
    """A bad required row or thread invariant cannot return a successful run.

    Arguments:
      tmp_path    = pytest's fresh temporary folder (cache and JSON file).
      monkeypatch = pytest's helper that replaces module attributes for
                    the duration of one test and restores them afterwards.
      failure     = which part fails: None (nothing fails), one of the
                    table labels "matched", "nuisance", "production",
                    "diagnostic", or "determinism" (the one-versus-eight
                    OpenMP thread comparison).

    None and "diagnostic" must return normally; every other case must
    raise RuntimeError("Cluster validation failed ..."). In every case the
    JSON record must exist afterwards.
    """
    # the parsed command line run_validation reads; the Lighthouse
    # comparison (the original CosmoLike cluster code) is skipped
    args = SimpleNamespace(
        cache_dir=str(tmp_path),
        threads=1,
        skip_diagnostics=False,
        skip_production=False,
        skip_determinism=False,
        skip_lighthouse=True,
        json=str(tmp_path / "result.json"),
    )
    # the few reference entries run_validation prints before comparing
    reference = dict(
        cin_mnu=0.06,
        cin_omnuh2=0.001,
        cin_omegam=0.3,
        cin_omegab=0.05,
        cin_H0=70.,
        label="matched",
    )
    # Stand-ins for the expensive steps. load_reference labels each
    # reference by the table it serves (its last argument), and
    # compare_all marks the one row of that table "MISS" exactly when
    # the label is the parametrized failure.
    monkeypatch.setattr(
        validation,
        "init_c",
        lambda *a: (None, {}),
    )
    monkeypatch.setattr(
        validation,
        "set_nuisance_c",
        lambda *a: None,
    )
    monkeypatch.setattr(
        validation,
        "c_evaluate",
        lambda *a, **k: {},
    )
    monkeypatch.setattr(
        validation,
        "load_reference",
        lambda *a: (dict(reference, label=a[-1]), "unused"),
    )
    monkeypatch.setattr(
        validation,
        "compare_all",
        lambda c, r, *a, **k: (
            [dict(name="known target", status="MISS"
            if failure == r["label"] else "ok")],
            {},
        ),
    )
    monkeypatch.setattr(
        validation,
        "print_table",
        lambda *a: None,
    )
    monkeypatch.setattr(
        validation,
        "reference_in_c_layout",
        lambda *a: (None, None),
    )
    # the five Boolean thread, detour and return-to-point checks plus
    # the largest one-versus-eight-thread difference, which is
    # information only and never a failure
    monkeypatch.setattr(
        validation,
        "run_determinism",
        lambda *a: {
            "omp1_vs_omp8": failure != "determinism",
            "omp1_back_to_point": True,
            "omp8_back_to_point": True,
            "detour_changes_dv": True,
            "omp1_vs_omp8_detour": True,
            "max_abs_diff_omp1_omp8": 0.0,
        },
    )
    config = {"likelihood": {"cluster_hmf_alpha_mode": 0}}
    if failure in (None, "diagnostic"):
        validation.run_validation(
            args,
            config,
            reference,
            "unused",
            str(tmp_path),
        )
    else:
        with pytest.raises(RuntimeError, match="Cluster validation failed"):
            validation.run_validation(
                args,
                config,
                reference,
                "unused",
                str(tmp_path),
            )
    assert Path(args.json).is_file()
