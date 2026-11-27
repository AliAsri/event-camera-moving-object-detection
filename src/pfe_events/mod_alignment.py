"""RGB registration evidence for MOD image indices and event coordinate frame."""

import cv2
import numpy as np


def camera_matrix(values):
    fx, fy, cx, cy = values
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)


def rgb_to_rectified_event_homography(calibration):
    """Rotation-only camRect1 -> camRect0; used to identify MOD's image warp.

    Translation is deliberately absent. This checks the supplied RGB warp,
    not a general depth-aware registration between separate optical centres.
    """
    intrinsics, extrinsics = calibration['intrinsics'], calibration['extrinsics']
    k0 = camera_matrix(intrinsics['camRect0']['camera_matrix'])
    k1 = camera_matrix(intrinsics['camRect1']['camera_matrix'])
    rotation = (np.asarray(extrinsics['R_rect0'])
                @ np.asarray(extrinsics['T_10'])[:3, :3].T
                @ np.asarray(extrinsics['R_rect1']).T)
    result = k0 @ rotation @ np.linalg.inv(k1)
    return result / result[2, 2]


def rectified_to_raw_points(points, calibration):
    """Project rectified event rays back into the raw event camera model."""
    intrinsics = calibration['intrinsics']
    rectified_k = camera_matrix(intrinsics['camRect0']['camera_matrix'])
    raw_k = camera_matrix(intrinsics['cam0']['camera_matrix'])
    homogeneous = np.c_[np.asarray(points), np.ones(len(points))]
    rays = (np.asarray(calibration['extrinsics']['R_rect0']).T
            @ np.linalg.inv(rectified_k) @ homogeneous.T).T
    projected, _ = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), raw_k,
                                     np.asarray(intrinsics['cam0']['distortion_coeffs']))
    return projected[:, 0]


def sift_features(image, *, half_resolution=False):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if half_resolution:
        gray = cv2.resize(gray, None, fx=.5, fy=.5)
    keypoints, descriptors = cv2.SIFT_create(nfeatures=5000).detectAndCompute(gray, None)
    points = np.float32([keypoint.pt for keypoint in keypoints]).reshape(-1, 2)
    if half_resolution:
        # Inverse of OpenCV resize's pixel-centre convention, not merely *2.
        points = points * 2 + .5
    return points, descriptors


def compare_rgb_pair(original, mod_image, calibration, original_features=None, mod_features=None):
    """Compare a candidate original frame to a MOD RGB frame.

    SIFT/ratio/RANSAC determine a diagnostic homography. Photometric error
    distinguishes neighbouring frames. The supplied calibration independently
    distinguishes rectified and raw event-coordinate hypotheses.
    """
    if original.shape[:2] != (1080, 1440) or mod_image.shape[:2] != (480, 640):
        raise ValueError('Expected official RGB 1440x1080 and MOD RGB 640x480')
    src_points, src_desc = original_features if original_features is not None else sift_features(original, half_resolution=True)
    dst_points, dst_desc = mod_features if mod_features is not None else sift_features(mod_image)
    if src_desc is None or dst_desc is None or min(len(src_desc), len(dst_desc)) < 2:
        raise ValueError('Insufficient RGB descriptors for temporal registration')
    pairs = cv2.BFMatcher().knnMatch(src_desc, dst_desc, k=2)
    good = [a for a, b in pairs if a.distance < .7*b.distance]
    if len(good) < 12:
        raise ValueError('Insufficient RGB matches for temporal registration')
    src = np.float32([src_points[match.queryIdx] for match in good])
    dst = np.float32([dst_points[match.trainIdx] for match in good])
    cv2.setRNGSeed(42)
    fitted, selected = cv2.findHomography(src, dst, cv2.RANSAC, 1.5)
    if fitted is None or selected is None:
        raise ValueError('RGB homography estimation failed')
    selected = selected[:, 0].astype(bool)
    fitted_points = cv2.perspectiveTransform(src[:, None], fitted)[:, 0]
    nominal = rgb_to_rectified_event_homography(calibration)
    rectified_points = cv2.perspectiveTransform(src[:, None], nominal)[:, 0]
    raw_points = rectified_to_raw_points(rectified_points, calibration)
    warped = cv2.warpPerspective(original, fitted, (640, 480))
    nominal_warped = cv2.warpPerspective(original, nominal, (640, 480))
    valid = ((cv2.warpPerspective(np.ones(original.shape[:2], np.uint8), fitted, (640, 480)) > 0)
             & (mod_image.sum(axis=2) > 0))
    difference = (mod_image.astype(np.float32) - warped.astype(np.float32))[valid]
    nominal_difference = (mod_image.astype(np.float32) - nominal_warped.astype(np.float32))[valid]
    def median_error(predicted):
        return float(np.median(np.linalg.norm(predicted-dst, axis=1)[selected]))
    return {
        'ratio_matches': len(good), 'homography_inliers': int(selected.sum()),
        'inlier_fraction': float(selected.mean()), 'fitted_median_error_px': median_error(fitted_points),
        'calibrated_rectified_median_error_px': median_error(rectified_points),
        'calibrated_raw_median_error_px': median_error(raw_points),
        'photometric_mae_u8': float(np.abs(difference).mean()),
        'photometric_rmse_u8': float(np.sqrt(np.mean(difference**2))),
        'calibrated_photometric_rmse_u8': float(np.sqrt(np.mean(nominal_difference**2))),
        'fitted_homography': fitted.tolist(), 'calibrated_homography': nominal.tolist(),
        'matched_source_points_inlier_bounds': [src[selected].min(axis=0).tolist(), src[selected].max(axis=0).tolist()],
    }
