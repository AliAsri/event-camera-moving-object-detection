"""Synthetic camera-coordinate checks, without downloaded RGB data."""

import numpy as np
import pytest

from pfe_events.mod_alignment import camera_matrix, rectified_to_raw_points, rgb_to_rectified_event_homography


def calibration():
    intrinsic={'camera_matrix':[100.,100.,50.,40.], 'distortion_coeffs':[0.,0.,0.,0.]}
    return {'intrinsics':{'cam0':intrinsic,'camRect0':intrinsic,'camRect1':intrinsic},
            'extrinsics':{'R_rect0':np.eye(3).tolist(),'R_rect1':np.eye(3).tolist(),'T_10':np.eye(4).tolist()}}


def test_equal_rectified_camera_models_have_identity_homography():
    np.testing.assert_allclose(rgb_to_rectified_event_homography(calibration()),np.eye(3))


def test_intrinsic_scale_and_principal_point_are_projected_without_manual_image_scaling():
    value=calibration()
    value['intrinsics']['camRect1']={'camera_matrix':[200.,200.,100.,80.]}
    np.testing.assert_allclose(rgb_to_rectified_event_homography(value),np.diag([.5,.5,1.]))


def test_translation_is_excluded_from_the_rotation_only_rgb_warp():
    value=calibration()
    value['extrinsics']['T_10'][0][3]=.1
    np.testing.assert_allclose(rgb_to_rectified_event_homography(value),np.eye(3))


def test_zero_distortion_raw_projection_preserves_rectified_pixel_coordinates():
    points=np.array([[0.,0.],[50.,40.],[100.,80.]])
    np.testing.assert_allclose(rectified_to_raw_points(points,calibration()),points,atol=1e-12)


def test_raw_distortion_hypothesis_changes_off_axis_points():
    value=calibration()
    value['intrinsics']['cam0']['distortion_coeffs']=[.1,0.,0.,0.]
    points=np.array([[50.,40.],[100.,80.]])
    actual=rectified_to_raw_points(points,value)
    np.testing.assert_allclose(actual[0],points[0])
    assert np.linalg.norm(actual[1]-points[1])>1
