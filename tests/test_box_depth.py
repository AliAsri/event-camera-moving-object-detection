"""SYNTHETIC_TEST_ONLY: same-ROI support and pixel-center box depth semantics."""

import numpy as np
import pytest

from pfe_events.depth import box_depth_statistics


def test_errors_compare_same_roi_same_valid_pixels():
    pred=np.array([[2.,4.],[20.,40.]])
    gt=np.array([[1.,3.],[10.,30.]])
    pv=np.array([[True,True],[False,True]])
    gv=np.array([[True,False],[True,True]])
    r=box_depth_statistics([[0,0,2,2]],pred,pv,gt,gv,minimum_pixels=1)[0]
    assert r['pred_median_z_m']==4 and r['gt_median_z_m']==10
    assert r['common_pred_median_z_m']==21 and r['common_gt_median_z_m']==15.5
    assert r['common_mae_z_m']==5.5
    assert r['roi_pixel_count']==4 and r['common_valid_count']==2
    assert r['pred_valid_on_gt_pct']==pytest.approx(200/3)


def test_fractional_box_uses_half_open_pixel_centers():
    z=np.arange(1,10,dtype=float).reshape(3,3)
    mask=np.ones((3,3),dtype=bool)
    r=box_depth_statistics([[.5,.5,1.5,1.5]],z,mask,z,mask,minimum_pixels=1)[0]
    assert r['pixel_bounds_xyxy']==[0,0,1,1] and r['pred_median_z_m']==1
    empty=box_depth_statistics([[.6,.6,.9,.9]],z,mask,z,mask,minimum_pixels=1)[0]
    assert empty['support_status']=='EMPTY_ROI' and empty['pred_median_z_m'] is None


def test_invalid_depth_is_excluded_even_if_input_mask_says_valid():
    pred=np.array([[np.nan,np.inf,0,-1,5.]])
    mask=np.ones_like(pred,dtype=bool)
    r=box_depth_statistics([[0,0,5,1]],pred,mask,np.ones_like(pred),mask,minimum_pixels=2)[0]
    assert r['pred_valid_count']==1 and r['common_valid_count']==1
    assert r['support_status']=='INSUFFICIENT_PRED_SUPPORT'
    assert r['pred_median_z_m'] is None and r['common_mae_z_m'] is None


@pytest.mark.parametrize('minimum',[0,-1,True,1.5])
def test_support_rule_must_be_explicit_positive_integer(minimum):
    z=np.ones((2,2));m=np.ones((2,2),bool)
    with pytest.raises(ValueError):box_depth_statistics([],z,m,z,m,minimum_pixels=minimum)


@pytest.mark.parametrize('boxes',[[[-1,0,1,1]],[[0,0,0,1]],[[0,0,3,1]],[[0,0,np.nan,1]]])
def test_invalid_boxes_are_not_clipped_into_apparent_support(boxes):
    z=np.ones((2,2));m=np.ones((2,2),bool)
    with pytest.raises(ValueError):box_depth_statistics(boxes,z,m,z,m)


def test_empty_boxes_and_undefined_common_support():
    z=np.ones((2,2));m=np.ones((2,2),bool)
    assert box_depth_statistics([],z,m,z,m)==[]
    r=box_depth_statistics([[0,0,2,2]],z,m,z,~m,minimum_pixels=1)[0]
    assert r['gt_median_z_m'] is None and r['common_mae_z_m'] is None
    assert r['pred_valid_on_gt_pct'] is None
