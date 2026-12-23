"""Check the project's scale-cut mask against covariance rows.

The joint 6x2pt+N mask retains measured bins but excludes Y-transform
rows whose last angular bin has no defined physical value.

Run from Cocoa/:

  python -m pytest projects/des_cluster/tests/covariance/test_fom_mask.py
"""

from pathlib import Path
import sys

from getdist import IniFile
import numpy as np

from cosmolike_notebook_utils.covariance.forecast_cluster import observable_layout

# This file is under tests/covariance: parents[2] is the project.
# PROJECT.parents[1] is Cocoa, which contains the shared core.
PROJECT = Path(__file__).resolve().parents[2]
CORE = PROJECT.parents[1] / "external_modules/code/cosmolike_core"
sys.path.insert(0, str(PROJECT / "interface"))
sys.path.insert(0, str(PROJECT / "covariance"))
sys.path.insert(0, str(PROJECT / "tests"))
sys.path.insert(0, str(CORE))

from shared_test_units.common import make_model
from shared_test_units.covariance_suites import assembled
import survey_inputs
import des_cluster_covariance as survey
import des_cluster_joint_covariance as cluster_survey
from shared_test_units.covariance_fom_and_checks import _derivative_inputs, _layout, _resolve


def test_joint_retained_mask_keeps_counts_and_defined_y_rows():
    """Keep 1,429 entries of all seven blocks and exclude the Y null rows."""
    project = Path(__file__).resolve().parents[2]
    dataset = project / "data/des_cluster_y6_6x2ptN.dataset"
    descriptor = IniFile(str(dataset))
    mask_file = Path(descriptor.relativeFileName("mask_file"))
    table = np.loadtxt(mask_file)
    np.testing.assert_array_equal(table[:, 0], np.arange(2812))
    mask = table[:, 1].astype(bool)
    assert 1429 == np.count_nonzero(mask)

    layout = observable_layout(
        nlens=6,
        nsource=4,
        ncluster_z=3,
        nrichness=4,
        cg_lens_bin=[0, 1, 2],
        nbin=20,
        excluded_gammat=[],
    )
    assert (140, 3) == layout["rows"].shape
    assert 2800 == len(layout["two_point_positions"])
    np.testing.assert_array_equal(layout["count_positions"], np.arange(1240, 1252))
    assert mask[layout["count_positions"]].all()
    nulls = layout["cluster_lensing_positions"][:, -1]
    assert 48 == len(nulls)
    assert not mask[nulls].any()
    valid = np.delete(np.arange(2812), nulls)
    selected = np.flatnonzero(mask)
    mapped = np.searchsorted(valid, selected)
    assert 2764 == len(valid)
    assert 1429 == len(mapped) == len(set(mapped))
    np.testing.assert_array_equal(valid[mapped], selected)

    # Blocks are shear, galaxy-shear, clustering, cluster-galaxy,
    # counts, cluster clustering, and cluster shear in native row order.
    sizes = (400, 480, 120, 240, 12, 600, 960)
    expected = (190, 312, 69, 128, 12, 230, 488)
    start = 0
    for size, count in zip(sizes, expected):
        assert count == np.count_nonzero(mask[start:start + size])
        start += size
    assert 2812 == start


def test_native_joint_mask_maps_to_the_covariance():
    """Compare the shipped mask with the initialized 42-parameter E5 model."""
    ci, _, settings, options = _resolve(project=PROJECT)
    inputs, center, _ = _derivative_inputs(project=PROJECT)
    names = tuple(inputs["likelihood"])
    if 1 != len(names):
        raise AssertionError(f"Expected one joint likelihood, found {len(names)}")
    name = names[0]
    assert "des_cluster.combo_6x2pt_N" == name
    assert "des_cluster_y6_6x2ptN.dataset" == inputs["likelihood"][name]["data_file"]
    assert 42 == len(center)

    with make_model(info=inputs) as model:
        layout = _layout(
            ci=ci,
            like=model.likelihood[name],
            space=options["space"],
            settings=settings,
        )

    descriptor = IniFile(str(PROJECT / "data/des_cluster_y6_6x2ptN.dataset"))
    mask = np.loadtxt(descriptor.relativeFileName("mask_file"))[:, 1].astype(bool)
    selected = np.flatnonzero(mask)
    valid = np.asarray(layout["valid_indices"])
    assert 2812 == layout["size"]
    assert 1429 == len(selected)
    np.testing.assert_array_equal(layout["native_rows"], selected)
    np.testing.assert_array_equal(layout["covariance_rows"], np.searchsorted(valid, selected))
    np.testing.assert_array_equal(layout["count_positions"], np.arange(1240, 1252))


def test_assembled_survey_amplitudes(tmp_path):
    assembled.check_assembled_survey_amplitudes(
        survey_inputs.ci, tmp_path,
        lens_stretch=survey_inputs.LENS_STRETCH,
    )


def test_project_fourier_forecast_area_and_signal():
    assembled.check_project_fourier_forecast_area_and_signal(
        survey_inputs.ci, survey,
        expected_area_sr=4143.0*(np.pi/180.0)**2,
    )


def test_assembled_cluster_amplitudes():
    assembled.check_assembled_cluster_amplitudes(
        survey_inputs.ci, cluster_survey,
        expected_area_sr=4143.0*(np.pi/180.0)**2,
    )
