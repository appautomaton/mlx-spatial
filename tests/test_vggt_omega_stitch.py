"""Unit tests for VGGT-Omega sliding-window planning and robust Sim(3) stitching."""

from __future__ import annotations

import math

import numpy as np
import pytest

from mlx_spatial.vggt_omega_geometry import (
    encoding_to_camera,
    unproject_depth_to_world_points,
)
from mlx_spatial.vggt_omega_stitch import (
    VggtOmegaSim3Transform,
    align_window_to_reference,
    apply_sim3_to_window_predictions,
    estimate_camera_fallback_sim3,
    estimate_sim3_umeyama_irls,
    plan_sliding_windows,
    resolve_window_overlap,
    weighted_umeyama_sim3,
)


def _euler_rot(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    rot_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    rot_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rot_z = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rot_z @ rot_y @ rot_x


def _make_w2c(rot: np.ndarray, cam_center: np.ndarray) -> np.ndarray:
    mat = np.zeros((3, 4), dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = -(rot @ cam_center)
    return mat


@pytest.mark.parametrize(
    "num_frames,window_size,overlap",
    [
        (5, 24, 6),
        (24, 24, 6),
        (25, 24, 6),
        (43, 24, 6),
        (60, 24, 6),
        (64, 24, 6),
        (128, 24, 6),
        (256, 24, 6),
        (10, 4, 3),
        (7, 2, 1),
    ],
)
def test_plan_sliding_windows_invariants(num_frames: int, window_size: int, overlap: int) -> None:
    windows = plan_sliding_windows(num_frames, window_size, overlap)
    assert windows[0][0] == 0
    assert windows[-1][1] == num_frames

    if num_frames <= window_size:
        assert windows == ((0, num_frames),)
        return

    prev_mid = -1
    for idx, (start, end) in enumerate(windows):
        assert end - start == window_size
        if idx > 0:
            p_start, p_end = windows[idx - 1]
            assert p_start < start < p_end < end
            cur_overlap = p_end - start
            assert overlap <= cur_overlap <= window_size - 1
            if idx < len(windows) - 1:
                assert cur_overlap == overlap
            mid = (start + p_end) // 2
            assert mid > prev_mid
            assert start <= mid < p_end
            prev_mid = mid

    assert resolve_window_overlap(24) == 6
    assert resolve_window_overlap(32) == 8
    assert resolve_window_overlap(2) == 1
    with pytest.raises(ValueError, match="window_size"):
        resolve_window_overlap(1)
    with pytest.raises(ValueError, match="window_overlap"):
        resolve_window_overlap(8, 8)


def test_weighted_umeyama_exact_planar_reflection_and_irls_outliers() -> None:
    rng = np.random.default_rng(2026)
    src = rng.uniform(-3.0, 3.0, size=(500, 3))
    true_s = 1.75
    true_r = _euler_rot(0.35, -0.55, 0.25)
    true_t = np.array([1.4, -2.1, 0.85], dtype=np.float64)
    dst = true_s * (src @ true_r.T) + true_t[None, :]

    weights = rng.uniform(0.5, 5.0, size=(500,))
    tf = weighted_umeyama_sim3(src, dst, weights)
    assert tf.scale == pytest.approx(true_s, abs=1e-12)
    np.testing.assert_allclose(tf.rotation, true_r, atol=1e-12)
    np.testing.assert_allclose(tf.translation, true_t, atol=1e-12)
    assert float(np.linalg.det(tf.rotation)) == pytest.approx(1.0, abs=1e-12)

    # Planar reflection trap: src lies on z=0, dst is mirrored -> Umeyama MUST keep det(R) == +1 and s > 0
    planar_src = np.column_stack([rng.uniform(-2.0, 2.0, size=60), rng.uniform(-2.0, 2.0, size=60), np.zeros(60)])
    planar_dst = planar_src.copy()
    planar_dst[:, 0] *= -1.0  # reflection in XY plane
    tf_planar = weighted_umeyama_sim3(planar_src, planar_dst)
    assert float(np.linalg.det(tf_planar.rotation)) == pytest.approx(1.0, abs=1e-12)
    assert tf_planar.scale > 0.0

    # Collinear points must raise cleanly
    collinear = np.column_stack([np.linspace(0.0, 5.0, 10), np.zeros(10), np.zeros(10)])
    with pytest.raises(ValueError, match="collinear"):
        weighted_umeyama_sim3(collinear, collinear * 2.0)

    # IRLS robustness: 30% gross outliers + 1e4 depth spikes + conf=5000 leverage spikes
    dst_corrupt = dst.copy()
    dst_corrupt[:100] += rng.uniform(25.0, 50.0, size=(100, 3))
    dst_corrupt[100:150] = 1e4
    # Simulate log-compressed confidence weights where outliers carry huge raw confidence (conf=5000)
    raw_conf = np.full(500, 3.0, dtype=np.float64)
    raw_conf[:100] = 5000.0
    log_weights = np.log1p(raw_conf)

    tf_irls, diag = estimate_sim3_umeyama_irls(src, dst_corrupt, log_weights)
    assert tf_irls.scale == pytest.approx(true_s, abs=1e-4)
    np.testing.assert_allclose(tf_irls.rotation, true_r, atol=1e-4)
    np.testing.assert_allclose(tf_irls.translation, true_t, atol=1e-4)
    assert 0.65 <= float(diag["inlier_ratio"]) <= 0.85
    assert float(diag["rms_error"]) < 1e-4

    # Exact noiseless 3-point minimal set (`median(res) == 0`) exercises ref_scale floor & min_inliers=3
    tf_min, diag_min = estimate_sim3_umeyama_irls(src[:3], dst[:3], min_inliers=3)
    assert tf_min.scale == pytest.approx(true_s, abs=1e-9)
    assert diag_min["inlier_count"] == 3
    assert float(diag_min["median_error"]) < 1e-9

    with pytest.raises(ValueError, match="min_inliers"):
        estimate_sim3_umeyama_irls(src[:10], dst[:10], min_inliers=2)
    with pytest.raises(ValueError, match="min_scale and max_scale"):
        estimate_sim3_umeyama_irls(src[:10], dst[:10], min_inliers=3, min_scale=0.0)
    with pytest.raises(ValueError, match="min_scale and max_scale"):
        estimate_sim3_umeyama_irls(src[:10], dst[:10], min_inliers=3, min_scale=2.0, max_scale=1.0)

    # [H1 / M-NEW-1] Non-vacuous wall+foreground regression:
    # Corrupt 350/600 wall correspondences (58.3% wall outliers > 50%), leaving 250 clean wall +
    # 350 clean 3D foreground = 600/1000 (60%) valid 3D inliers. Old 1D component MAD strips all
    # 350 foreground points (leaving 58.3% outliers on the wall -> immediate failure), while
    # 3D radial MAD keeps all 600 valid inliers and recovers exact Sim(3) at both 0 deg and 30 deg.
    rng_wall = np.random.default_rng(777)
    wall = np.column_stack(
        [
            rng_wall.uniform(-2.0, 2.0, size=600),
            rng_wall.uniform(-1.5, 1.5, size=600),
            np.full(600, 3.0, dtype=np.float64),
        ]
    )
    fg = np.column_stack(
        [
            rng_wall.uniform(-1.2, 1.2, size=350),
            rng_wall.uniform(-1.0, 1.0, size=350),
            rng_wall.uniform(1.5, 2.5, size=350),
        ]
    )
    outliers_src = rng_wall.uniform(-1.0, 1.0, size=(50, 3))
    scene_src = np.concatenate([wall, fg, outliers_src], axis=0)
    scene_dst = true_s * (scene_src @ true_r.T) + true_t[None, :]
    scene_dst[:350] += rng_wall.uniform(3.0, 6.0, size=(350, 3))  # 58.3% wall corruption within dst MAD band
    scene_dst[950:] = 1e3  # gross depth spikes

    tf_wall, diag_wall = estimate_sim3_umeyama_irls(scene_src, scene_dst)
    assert diag_wall["inlier_count"] == 600  # 250 clean wall + 350 clean 3D foreground
    assert tf_wall.scale == pytest.approx(true_s, abs=1e-6)
    np.testing.assert_allclose(tf_wall.rotation, true_r, atol=1e-6)
    np.testing.assert_allclose(tf_wall.translation, true_t, atol=1e-6)

    rot30 = _euler_rot(0.2, math.radians(30.0), -0.1)
    tf_rot30, diag_rot30 = estimate_sim3_umeyama_irls(scene_src @ rot30.T, scene_dst)
    assert diag_rot30["inlier_count"] == 600
    assert tf_rot30.scale == pytest.approx(true_s, abs=1e-6)
    np.testing.assert_allclose(tf_rot30.rotation, true_r @ rot30.T, atol=1e-6)

    # [L-NEW-1] Exact SO(3) equivariance on skewed multi-cluster cloud under 45-deg rotation
    # (near the 7.1-10.0 * r_med boundary where marginal np.median(pts, axis=0) shifts & breaks equivariance)
    from mlx_spatial.vggt_omega_stitch import _spatial_median_f64

    rng_skew = np.random.default_rng(4545)
    c0 = rng_skew.normal(loc=[0.0, 0.0, 0.0], scale=0.05, size=(40, 3))
    c1 = rng_skew.normal(loc=[1.0, 0.0, 0.0], scale=0.05, size=(40, 3))
    c2 = rng_skew.normal(loc=[0.0, 1.0, 0.0], scale=0.05, size=(40, 3))
    far_inliers = np.column_stack(
        [
            rng_skew.normal(0.0, 0.05, size=8),
            np.full(8, -7.2, dtype=np.float64),
            rng_skew.uniform(-0.5, 0.5, size=8),
        ]
    )
    spikes = rng_skew.uniform(-1.0, 1.0, size=(6, 3))
    skew_src = np.concatenate([c0, c1, c2, far_inliers, spikes], axis=0)
    skew_dst = true_s * (skew_src @ true_r.T) + true_t[None, :]
    skew_dst[:-6] += rng_skew.normal(0.0, 0.01, size=(skew_src.shape[0] - 6, 3))
    skew_dst[-6:] = 1e3

    rot45 = _euler_rot(0.0, 0.0, math.radians(45.0))
    skew_src_rot = skew_src @ rot45.T
    med_0 = _spatial_median_f64(skew_src)
    med_45 = _spatial_median_f64(skew_src_rot)
    np.testing.assert_allclose(med_45, med_0 @ rot45.T, atol=1e-9)

    tf_s0, diag_s0 = estimate_sim3_umeyama_irls(skew_src, skew_dst)
    tf_s45, diag_s45 = estimate_sim3_umeyama_irls(skew_src_rot, skew_dst)
    assert diag_s45["inlier_count"] == diag_s0["inlier_count"]
    assert tf_s45.scale == pytest.approx(tf_s0.scale, abs=1e-10)
    np.testing.assert_allclose(tf_s45.rotation, tf_s0.rotation @ rot45.T, atol=1e-10)
    np.testing.assert_allclose(tf_s45.translation, tf_s0.translation, atol=1e-10)


def test_align_window_to_reference_rejects_mismatched_shapes_and_bounds() -> None:
    wp = np.ones((2, 8, 8, 3), dtype=np.float32)
    depth = np.ones((2, 8, 8, 1), dtype=np.float32)
    conf = np.ones((2, 8, 8), dtype=np.float32)
    ext = np.repeat(np.eye(3, 4, dtype=np.float32)[None], 2, axis=0)
    valid = np.ones((2, 8, 8), dtype=np.bool_)

    # Prevent silent NumPy broadcasting on (1, 8, 8) vs (2, 8, 8)
    with pytest.raises(ValueError, match="share shape"):
        align_window_to_reference(
            window_index=1,
            window_range=(1, 3),
            overlap_range=(1, 3),
            handoff_frame=2,
            ref_world_points=wp,
            ref_depth=depth,
            ref_depth_conf=conf,
            ref_extrinsics=ext,
            src_world_points=wp,
            src_depth=depth[:1],
            src_depth_conf=conf,
            src_extrinsics=ext,
            overlap_valid_masks=valid,
        )
    with pytest.raises(ValueError, match="conf_percentile"):
        align_window_to_reference(
            window_index=1,
            window_range=(1, 3),
            overlap_range=(1, 3),
            handoff_frame=2,
            ref_world_points=wp,
            ref_depth=depth,
            ref_depth_conf=conf,
            ref_extrinsics=ext,
            src_world_points=wp,
            src_depth=depth,
            src_depth_conf=conf,
            src_extrinsics=ext,
            overlap_valid_masks=valid,
            conf_percentile=100.0,
        )
    with pytest.raises(ValueError, match="max_correspondences"):
        align_window_to_reference(
            window_index=1,
            window_range=(1, 3),
            overlap_range=(1, 3),
            handoff_frame=2,
            ref_world_points=wp,
            ref_depth=depth,
            ref_depth_conf=conf,
            ref_extrinsics=ext,
            src_world_points=wp,
            src_depth=depth,
            src_depth_conf=conf,
            src_extrinsics=ext,
            overlap_valid_masks=valid,
            max_correspondences=0,
        )
    with pytest.raises(ValueError, match="min_scale and max_scale"):
        estimate_camera_fallback_sim3(ext, ext, min_scale=5.0, max_scale=1.0)


def test_apply_sim3_preserves_exact_pinhole_reprojection_and_fallbacks() -> None:
    height, width = 32, 48
    intr = np.repeat(
        np.array([[[42.0, 0.0, width / 2.0], [0.0, 40.0, height / 2.0], [0.0, 0.0, 1.0]]], dtype=np.float64),
        4,
        axis=0,
    )
    # Non-collinear 3D camera trajectory
    centers_src = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.2, 0.1],
            [1.5, 1.2, -0.3],
            [0.4, 1.5, 0.6],
        ],
        dtype=np.float64,
    )
    ext_src = np.stack(
        [
            _make_w2c(_euler_rot(0.05 * i, -0.1 * i, 0.08 * i), centers_src[i])
            for i in range(4)
        ],
        axis=0,
    )
    depth_src = np.linspace(1.5, 3.5, 4 * height * width, dtype=np.float32).reshape(4, height, width, 1)

    tf_true = VggtOmegaSim3Transform(
        scale=2.35,
        rotation=_euler_rot(0.4, -0.3, 0.2),
        translation=np.array([-1.2, 0.7, 3.1], dtype=np.float64),
    )

    pose_al, ext_al, depth_al, wp_al = apply_sim3_to_window_predictions(
        transform=tf_true,
        extrinsics=ext_src,
        intrinsics=intr,
        depth=depth_src,
        image_size_hw=(height, width),
        pixel_center_offset=0.5,
    )

    # 1. pose_enc round-trip matches aligned extrinsics & unchanged intrinsics
    ext_dec, intr_dec = encoding_to_camera(pose_al, (height, width))
    np.testing.assert_allclose(ext_dec, ext_al, atol=1e-5)
    np.testing.assert_allclose(intr_dec, intr.astype(np.float32), atol=1e-5)

    # 2. World points match s * R * wp_src + t AND project back to exact (u + 0.5, v + 0.5) (< 1e-4 px)!
    wp_src = unproject_depth_to_world_points(
        depth_src, ext_src.astype(np.float32), intr.astype(np.float32), pixel_center_offset=0.5
    )
    wp_expected = tf_true.scale * (wp_src.astype(np.float64) @ tf_true.rotation.T) + tf_true.translation[None, None, None, :]
    np.testing.assert_allclose(wp_al, wp_expected.astype(np.float32), atol=1e-4)

    max_reproj = 0.0
    for f_i in range(4):
        rot_c = ext_al[f_i, :3, :3].astype(np.float64)
        t_c = ext_al[f_i, :3, 3].astype(np.float64)
        fx, fy, cx, cy = intr[f_i, 0, 0], intr[f_i, 1, 1], intr[f_i, 0, 2], intr[f_i, 1, 2]
        for v_p in (0, 15, height - 1):
            for u_p in (0, 23, width - 1):
                pc = rot_c @ wp_al[f_i, v_p, u_p].astype(np.float64) + t_c
                u_r = fx * (pc[0] / pc[2]) + cx
                v_r = fy * (pc[1] / pc[2]) + cy
                max_reproj = max(max_reproj, math.hypot(u_r - (u_p + 0.5), v_r - (v_p + 0.5)))
    assert max_reproj < 1e-4

    # 3. Tier 1 fallback: masked-out 3D points + 4 non-collinear cameras -> fallback_used == "camera_sim3"
    empty_valid = np.zeros((4, height, width), dtype=np.bool_)
    conf = np.full((4, height, width), 5.0, dtype=np.float32)
    tf_fb1, al_fb1 = align_window_to_reference(
        window_index=1,
        window_range=(2, 6),
        overlap_range=(2, 6),
        handoff_frame=4,
        ref_world_points=wp_al,
        ref_depth=depth_al,
        ref_depth_conf=conf,
        ref_extrinsics=ext_al,
        src_world_points=wp_src,
        src_depth=depth_src,
        src_depth_conf=conf,
        src_extrinsics=ext_src.astype(np.float32),
        overlap_valid_masks=empty_valid,
    )
    assert al_fb1.fallback_used == "camera_sim3"
    assert tf_fb1.scale == pytest.approx(tf_true.scale, rel=1e-4)
    np.testing.assert_allclose(tf_fb1.rotation, tf_true.rotation, atol=1e-4)
    np.testing.assert_allclose(tf_fb1.translation, tf_true.translation, atol=1e-4)

    # 4. Tier 2 fallback: 1 overlap frame -> fallback_used == "camera_se3_scale" using median depth ratio!
    tf_fb2, fb2_name = estimate_camera_fallback_sim3(
        ext_src[:1],
        ext_al[:1],
        src_depth=depth_src[:1],
        dst_depth=depth_al[:1],
        valid_masks=np.ones((1, height, width), dtype=np.bool_),
    )
    assert fb2_name == "camera_se3_scale"
    assert tf_fb2.scale == pytest.approx(tf_true.scale, rel=1e-4)
    np.testing.assert_allclose(tf_fb2.rotation, tf_true.rotation, atol=1e-4)
    np.testing.assert_allclose(tf_fb2.translation, tf_true.translation, atol=1e-4)

    # Tier 2 fallback with collinear cameras and no depth recovers scale from camera baseline
    col_centers = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float64)
    col_src = np.stack([_make_w2c(np.eye(3), c) for c in col_centers], axis=0)
    _, col_dst, _, _ = apply_sim3_to_window_predictions(
        transform=tf_true,
        extrinsics=col_src,
        intrinsics=intr[:3],
        depth=depth_src[:3],
        image_size_hw=(height, width),
    )
    tf_fb3, fb3_name = estimate_camera_fallback_sim3(col_src, col_dst)
    assert fb3_name == "camera_se3_scale"
    assert tf_fb3.scale == pytest.approx(tf_true.scale, rel=1e-4)
    np.testing.assert_allclose(tf_fb3.rotation, tf_true.rotation, atol=1e-4)
    np.testing.assert_allclose(tf_fb3.translation, tf_true.translation, atol=1e-4)
