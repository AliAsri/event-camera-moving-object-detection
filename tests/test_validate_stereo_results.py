"""SYNTHETIC_TEST_ONLY: verify the stereo CSV against the DSEC GT clock."""

from pathlib import Path
import runpy

import pytest


_VALIDATOR = Path(__file__).resolve().parents[1] / 'scripts/validate_stereo_results.py'
frames_match_ground_truth = runpy.run_path(str(_VALIDATOR))['frames_match_ground_truth']


@pytest.mark.parametrize(('updates', 'matches'), [
    ({}, True),
    ({'start_us': '11500', 'end_us': '12000'}, False),
    ({'gt_png_id': '0'}, False),
])
def test_frame_endpoint_and_png_id_match_source(updates, matches):
    row = {'window_us': '500', 'gt_index': '1', 'gt_png_id': '2',
           'start_us': '10500', 'end_us': '11000', 'gt_time_delta_us': '0'}
    assert frames_match_ground_truth([{**row, **updates}], [500], [1], [10000, 11000], [0, 2]) is matches
