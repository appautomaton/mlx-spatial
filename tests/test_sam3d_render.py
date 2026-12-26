import numpy as np
import pytest

from mlx_spatial.gs_rasterize import GaussianSplatRenderer
import mlx_spatial.sam3d_render as sam3d_render
from mlx_spatial.sam3d_export import SAM3D_SH_C0, postprocess_sam3d_mesh_for_glb
from mlx_spatial.sam3d_render import (
    _nearest_neighbor_indices,
    optimize_sam3d_layout_alignment,
    optimize_sam3d_layout_render_and_compare,
    render_sam3d_gaussian_multiview,
    sam3d_gaussian_fields_to_raster_inputs,
    sam3d_layout_render_and_compare_score,
    sam3d_orbit_cameras,
)


def _fixture_gaussians():
    rgb = np.array([[1.0, 0.25, 0.0]], dtype=np.float32)
    return {
        "xyz": np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
        "features_dc": ((rgb - 0.5) / SAM3D_SH_C0).reshape(1, 1, 3).astype(np.float32),
        "opacity": np.array([[8.0]], dtype=np.float32),
        "scale": np.full((1, 3), np.log(0.18), dtype=np.float32),
        "rotation": np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
    }


def test_render_orbit_camera_setup_keeps_target_centered_and_in_front():
    cameras = sam3d_orbit_cameras(view_count=4, image_size=(16, 20), radius=3.0)
    target_h = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    assert len(cameras) == 4
    for camera in cameras:
        camera_target = camera.view_matrix @ target_h
        projected = camera.intrinsics @ camera_target[:3]
        projected = projected[:2] / projected[2]
        np.testing.assert_allclose(camera_target[2], 3.0, atol=1e-6)
        np.testing.assert_allclose(projected, np.array([10.0, 8.0], dtype=np.float32), atol=1e-5)


def test_render_sam3d_gaussian_multiview_produces_consistent_renders():
    result = render_sam3d_gaussian_multiview(
        **_fixture_gaussians(),
        image_size=(16, 16),
        view_count=4,
        camera_radius=2.5,
        use_metal=False,
    )

    assert result.rgba.shape == (4, 16, 16, 4)
    assert result.depth.shape == (4, 16, 16)
    assert result.metadata["view_count"] == 4
    assert result.metadata["rotation_source_convention"] == "SAM3D WXYZ"
    assert all(count > 0 for count in result.pixel_counts)
    alpha_sums = result.rgba[..., 3].sum(axis=(1, 2))
    np.testing.assert_allclose(alpha_sums, np.full((4,), alpha_sums[0]), rtol=1e-5, atol=1e-5)


def test_render_adapter_converts_sam3d_fields_to_raster_inputs():
    means, quats, scales, alphas, sh_dc = sam3d_gaussian_fields_to_raster_inputs(**_fixture_gaussians())

    np.testing.assert_allclose(means, np.array([[0.0, 0.0, 0.0]], dtype=np.float32))
    np.testing.assert_allclose(quats, np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32))
    np.testing.assert_allclose(scales, np.full((1, 3), 0.18, dtype=np.float32), rtol=1e-6)
    assert alphas[0] > 0.99
    assert sh_dc.shape == (1, 1, 3)


def test_layout_post_optimization_improves_scene_alignment():
    target = np.array(
        [
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    angle = np.deg2rad(20.0)
    rotation = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    source = (target @ rotation.T) + np.array([0.5, -0.25, 0.2], dtype=np.float32)

    result = optimize_sam3d_layout_alignment(source, target, iterations=4)

    assert result.improved
    assert result.optimized_rmse < result.initial_rmse * 0.1
    np.testing.assert_allclose(result.aligned_points, target, atol=1e-5)


def test_holes_postprocess_fills_clean_mesh_holes():
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.001, 0.0, 0.0],
            [0.0, 0.001, 0.0],
            [0.0, 0.0, 0.001],
        ],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int64)

    result = postprocess_sam3d_mesh_for_glb(vertices, faces, target_faces=0, simplify=False, min_component_faces=1)

    assert result.stats.hole_fill.filled_loops == 1
    assert result.stats.hole_fill.faces_added == 3
    assert result.faces.shape[0] > faces.shape[0]


def test_render_and_compare_score_io_u_on_aligned_vs_misaligned_point_clouds():
    target = np.array(
        [
            [-0.5, -0.5, 0.0],
            [0.5, -0.5, 0.0],
            [0.5, 0.5, 0.0],
            [-0.5, 0.5, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    source_aligned = target + np.float32(1e-4)

    score_aligned = sam3d_layout_render_and_compare_score(
        source_aligned, target, view_count=4, image_size=(64, 64)
    )
    score_offset = sam3d_layout_render_and_compare_score(
        source_aligned + np.array([0.2, 0.15, 0.0], dtype=np.float32),
        target,
        view_count=4,
        image_size=(64, 64),
    )

    assert 0.0 <= score_aligned <= 1.0
    assert 0.0 <= score_offset <= 1.0
    assert score_aligned >= score_offset


def test_render_and_compare_score_returns_zero_for_no_valid_target():
    source = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
    target = np.array([[0.5, 0.5, 0.5]], dtype=np.float32)

    score = sam3d_layout_render_and_compare_score(
        source, target, target_valid_mask=np.array([False])
    )

    assert score == 0.0


def test_optimize_sam3d_layout_render_and_compare_produces_valid_result():
    target = np.array(
        [
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    source = target + np.array([0.3, -0.2, 0.15], dtype=np.float32)

    result = optimize_sam3d_layout_render_and_compare(
        source, target, iterations=32, max_translation=0.8, max_rotation_degrees=20.0, view_count=4
    )

    assert result.transform.shape == (4, 4)
    assert result.aligned_points.shape == source.shape
    assert result.iterations == 32
    assert np.all(np.isfinite(result.transform))
    assert np.all(np.isfinite(result.aligned_points))


def test_nearest_neighbor_indices_matches_bruteforce_and_scales_cleanly():
    rng = np.random.default_rng(123)
    source = rng.normal(size=(64, 3)).astype(np.float64)
    target = rng.normal(size=(80, 3)).astype(np.float32)

    indices = _nearest_neighbor_indices(source, target)
    brute = np.argmin(np.sum((source[:, None, :] - target.astype(np.float64)[None, :, :]) ** 2, axis=-1), axis=1)

    assert indices.dtype == np.int64
    assert indices.shape == (64,)
    np.testing.assert_array_equal(indices, brute)

    empty_indices = _nearest_neighbor_indices(np.empty((0, 3), dtype=np.float64), target)
    assert empty_indices.dtype == np.int64
    assert empty_indices.shape == (0,)

    with pytest.raises(ValueError):
        _nearest_neighbor_indices(source[:4], np.empty((0, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="2D"):
        _nearest_neighbor_indices(np.array([1.0, 2.0, 3.0]), target)
    bad_source = source[:4].copy()
    bad_source[1, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        _nearest_neighbor_indices(bad_source, target)
    bad_target = target[:4].copy()
    bad_target[2, 1] = np.inf
    with pytest.raises(ValueError, match="finite"):
        _nearest_neighbor_indices(source[:4], bad_target)

    large_source = rng.normal(size=(2000, 3)).astype(np.float32)
    large_target = rng.normal(size=(2000, 3)).astype(np.float32)
    large_indices = _nearest_neighbor_indices(large_source, large_target)
    assert large_indices.dtype == np.int64
    assert large_indices.shape == (2000,)
    assert int(large_indices.min()) >= 0
    assert int(large_indices.max()) < large_target.shape[0]
    sample_brute = np.argmin(
        np.sum((large_source[:32, None, :].astype(np.float64) - large_target[None, :, :].astype(np.float64)) ** 2, axis=-1),
        axis=1,
    )
    np.testing.assert_array_equal(large_indices[:32], sample_brute)


def test_render_sam3d_gaussian_multiview_reuses_single_renderer_across_views(monkeypatch):
    real_rasterize = sam3d_render.rasterize_gaussians
    seen_renderers: list[object] = []

    def spy_rasterize(*args, **kwargs):
        seen_renderers.append(kwargs.get("renderer"))
        return real_rasterize(*args, **kwargs)

    monkeypatch.setattr(sam3d_render, "rasterize_gaussians", spy_rasterize)

    result = render_sam3d_gaussian_multiview(
        **_fixture_gaussians(),
        image_size=(12, 12),
        view_count=4,
        camera_radius=2.5,
        use_metal=False,
    )

    assert result.rgba.shape == (4, 12, 12, 4)
    assert len(seen_renderers) == 4
    assert isinstance(seen_renderers[0], GaussianSplatRenderer)
    assert all(renderer is seen_renderers[0] for renderer in seen_renderers)
