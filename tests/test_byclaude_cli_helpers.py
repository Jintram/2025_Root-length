"""Tests for root_length/cli_helpers.py, written by Claude Opus 5.5 on 2026-12-11.

Covers `get_cli_params`, which turns command line settings into a dict for pipeline_go.py.
Assumed behaviour:
- test_values_are_converted: "True", "0.1", "(0, 60)" and "None" become bool, float, tuple and None.
- test_text_stays_text: values that are not Python values (paths, "cuda") stay strings.
- test_dashes_are_stripped: "--name" gives the key "name".
- test_missing_value_raises: a name without a value raises a ValueError.
- test_no_arguments_gives_empty_dict: no settings give an empty dict.
"""

import pytest

import root_length.cli_helpers as pl_cli


def test_values_are_converted():
    """Python values are converted to their type."""
    params = pl_cli.get_cli_params(["--overwrite", "True", "--margin_left", "0.1",
                                    "--hue_range", "(0, 60)", "--smoothing_diskradius", "None"])
    assert params == {"overwrite": True, "margin_left": 0.1,
                      "hue_range": (0, 60), "smoothing_diskradius": None}


def test_text_stays_text():
    """Values that are not Python values stay strings."""
    params = pl_cli.get_cli_params(["--target_device", "cuda",
                                    "--model_checkpoint_to_load", "/some dir/model.pth"])
    assert params == {"target_device": "cuda",
                      "model_checkpoint_to_load": "/some dir/model.pth"}


def test_dashes_are_stripped():
    """The leading -- is removed from the name."""
    params = pl_cli.get_cli_params(["--dpi_plots", "300"])
    assert list(params) == ["dpi_plots"]


def test_missing_value_raises():
    """An odd number of arguments (a name without value) raises."""
    with pytest.raises(ValueError):
        pl_cli.get_cli_params(["--dpi_plots", "300", "--overwrite"])


def test_no_arguments_gives_empty_dict():
    """Without settings, the dict is empty."""
    assert pl_cli.get_cli_params([]) == {}
