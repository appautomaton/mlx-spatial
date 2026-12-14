import numpy as np
import pytest
from PIL import Image

from mlx_spatial.vggt_omega_geometry import (
    build_point_confidence_mask,
    camera_to_encoding,
    closed_form_inverse_se3,
    compute_depth_edge_mask,
    encoding_to_camera,
    mat_to_quat,
    quat_to_mat,
    rotation_geodesic_error_deg,
    unproject_depth_to_world_points,
)
from mlx_spatial.vggt_omega_preprocess import (
    compute_vggt_omega_target_size,
    discover_vggt_omega_images,
    load_and_preprocess_vggt_omega_images,
    preprocess_vggt_omega_pil_images,
)


def test_preprocess_rgba_compositing_aspect_crop_and_white_center_padding(tmp_path):
    # Semi-transparent red over white -> (1.0, 0.5, 0.5)
    rgba = Image.new("RGBA", (64, 64), (255, 0, 0, 128))
    out = preprocess_vggt_omega_pil_images([rgba], image_resolution=64, mode="balanced", patch_size=16)
    assert out.images_nhwc.shape == (1, 64, 64, 3)
    assert out.valid_masks.all()
    np.testing.assert_allclose(out.images_nhwc[0, 32, 32], np.array([1.0, 127 / 255, 127 / 255]), atol=1e-2)

    # Extreme aspect ratio (>2:1 tall) gets center-cropped to 2:1 before resizing
    tall = Image.new("RGB", (100, 400), (10, 20, 30))
    wide = Image.new("RGB", (400, 100), (200, 100, 50))
    batch = preprocess_vggt_omega_pil_images([tall, wide], image_resolution=128, mode="max_size", patch_size=16)
    assert batch.resized_sizes == ((128, 64), (64, 128))
    assert batch.processed_size == (128, 128)
    assert batch.patch_grid == (8, 8)
    # Left/right padded border of frame 0 must be constant white (1.0) and masked False
    assert not batch.valid_masks[0, 64, 0]
    assert batch.valid_masks[0, 64, 64]
    np.testing.assert_allclose(batch.images_nhwc[0, 64, 0], np.array([1.0, 1.0, 1.0]), atol=1e-6)
    # Top/bottom padded border of frame 1 must be constant white (1.0) and masked False
    assert not batch.valid_masks[1, 0, 64]
    assert batch.valid_masks[1, 64, 64]
    np.testing.assert_allclose(batch.images_nhwc[1, 0, 64], np.array([1.0, 1.0, 1.0]), atol=1e-6)

    # Discovery + stride + max_frames
    for idx in range(5):
        Image.new("RGB", (64, 48), (idx * 40, 10, 20)).save(tmp_path / f"frame_{idx:02d}.png")
    discovered = discover_vggt_omega_images(tmp_path, stride=2, max_frames=2)
    assert [p.name for p in discovered] == ["frame_00.png", "frame_02.png"]

    loaded = load_and_preprocess_vggt_omega_images(tmp_path, image_resolution=64, stride=2, max_frames=2)
    assert loaded.frame_count == 2
    assert loaded.images_nhwc.dtype == np.float32


def test_compute_target_size_matches_upstream_balanced_and_max_size():
    assert compute_vggt_omega_target_size(1080, 1920, image_resolution=512, mode="balanced") == (384, 688)
    assert compute_vggt_omega_target_size(1080, 1920, image_resolution=512, mode="max_size") == (288, 512)
    with pytest.raises(ValueError, match="multiple of patch_size"):
        compute_vggt_omega_target_size(64, 64, image_resolution=500, mode="balanced")


def test_quaternion_and_camera_encoding_roundtrip_and_unprojection():
    # Include identity, arbitrary rotations, and 180-degree rotations around each axis
    quats = np.array(
        [
            [0.0, 0.0, 0.0, 1.0],
            [0.1, -0.2, 0.3, 0.9],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    mats = quat_to_mat(quats)
    for mat in mats:
        np.testing.assert_allclose(mat @ mat.T, np.eye(3), atol=1e-6)
        assert np.isclose(np.linalg.det(mat), 1.0, atol=1e-6)

    recovered_quats = mat_to_quat(mats)
    assert np.all(recovered_quats[..., 3] >= 0.0)
    recovered_mats = quat_to_mat(recovered_quats)
    errs = rotation_geodesic_error_deg(recovered_mats, mats)
    assert np.max(errs) < 1e-3

    # Pose encoding round-trip (batch of 2 frames)
    pose_enc = np.array(
        [
            [0.1, -0.2, 0.5, 0.0, 0.0, 0.0, 1.0, 0.9, 1.2],
            [-0.4, 0.3, 1.1, 0.0, np.sin(0.2), 0.0, np.cos(0.2), 0.85, 1.15],
        ],
        dtype=np.float32,
    )
    extrinsics, intrinsics = encoding_to_camera(pose_enc, (384, 512))
    assert extrinsics.shape == (2, 3, 4)
    assert intrinsics.shape == (2, 3, 3)
    np.testing.assert_allclose(intrinsics[:, 0, 2], 256.0, atol=1e-5)
    np.testing.assert_allclose(intrinsics[:, 1, 2], 192.0, atol=1e-5)

    reencoded = camera_to_encoding(extrinsics, intrinsics, (384, 512))
    ext2, intr2 = encoding_to_camera(reencoded, (384, 512))
    np.testing.assert_allclose(ext2, extrinsics, atol=1e-5)
    np.testing.assert_allclose(intr2, intrinsics, atol=1e-4)

    # SE(3) inverse and COLMAP +0.5 pixel-center unprojection / reprojection check
    inv = closed_form_inverse_se3(extrinsics)
    ext_4x4 = np.tile(np.eye(4, dtype=np.float32), (2, 1, 1))
    ext_4x4[:, :3, :] = extrinsics
    np.testing.assert_allclose(ext_4x4 @ inv, np.tile(np.eye(4), (2, 1, 1)), atol=1e-5)

    height, width = 8, 12
    ext_small, intr_small = encoding_to_camera(pose_enc, (height, width))
    depth = np.full((2, height, width), 2.5, dtype=np.float32)
    world_pts = unproject_depth_to_world_points(depth, ext_small, intr_small)
    assert world_pts.shape == (2, height, width, 3)

    # Project world_pts back to pixels using extrinsics and intrinsics
    for frame in range(2):
        cam_pts = (world_pts[frame] @ ext_small[frame, :3, :3].T) + ext_small[frame, :3, 3]
        np.testing.assert_allclose(cam_pts[..., 2], depth[frame], atol=1e-5)
        u_proj = cam_pts[..., 0] / cam_pts[..., 2] * intr_small[frame, 0, 0] + intr_small[frame, 0, 2]
        v_proj = cam_pts[..., 1] / cam_pts[..., 2] * intr_small[frame, 1, 1] + intr_small[frame, 1, 2]
        expected_u = np.broadcast_to(np.arange(width, dtype=np.float32) + 0.5, (height, width))
        expected_v = np.broadcast_to((np.arange(height, dtype=np.float32) + 0.5)[:, None], (height, width))
        np.testing.assert_allclose(u_proj, expected_u, atol=1e-4)
        np.testing.assert_allclose(v_proj, expected_v, atol=1e-4)

    # Confidence mask helper (both (S, H, W) and (S, H, W, 1) depth & depth_conf)
    conf = np.linspace(1.0, 10.0, 2 * height * width, dtype=np.float32).reshape(2, height, width)
    valid = np.ones((2, height, width), dtype=np.bool_)
    valid[0, 0, 0] = False
    mask = build_point_confidence_mask(depth, conf, valid_masks=valid, conf_percentile=50.0)
    mask_4d = build_point_confidence_mask(
        depth[..., None], conf[..., None], valid_masks=valid, conf_percentile=50.0
    )
    np.testing.assert_array_equal(mask, mask_4d)
    assert not mask[0, 0, 0]
    assert 0.45 <= mask.mean() <= 0.55

    # Exact geodesic angles: 0, 90, 180 degrees
    r0 = np.eye(3, dtype=np.float32)
    r90 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float32)
    r180 = np.diag([1.0, -1.0, -1.0]).astype(np.float32)
    angles = rotation_geodesic_error_deg(np.stack([r0, r90, r180]), np.stack([r0, r0, r0]))
    np.testing.assert_allclose(angles, np.array([0.0, 90.0, 180.0]), atol=1e-4)

    # pixel_center_offset=0.0 matches integer pixel coordinates (demo_gradio.py convention)
    world_pts_zero = unproject_depth_to_world_points(
        depth, ext_small, intr_small, pixel_center_offset=0.0
    )
    cam0 = (world_pts_zero[0] @ ext_small[0, :3, :3].T) + ext_small[0, :3, 3]
    u0 = cam0[..., 0] / cam0[..., 2] * intr_small[0, 0, 0] + intr_small[0, 0, 2]
    np.testing.assert_allclose(
        u0, np.broadcast_to(np.arange(width, dtype=np.float32), (height, width)), atol=1e-4
    )

    # Non-finite depth, non-positive depth, and all-masked edge cases
    bad_depth = depth.copy()
    bad_depth[0, 1, 1] = np.nan
    bad_depth[0, 1, 2] = 0.0
    mask_bad = build_point_confidence_mask(bad_depth, conf, conf_percentile=0.0)
    assert not mask_bad[0, 1, 1]
    assert not mask_bad[0, 1, 2]
    assert not build_point_confidence_mask(
        np.zeros_like(depth), conf, conf_percentile=20.0
    ).any()


def test_preprocess_non_rgba_alpha_modes_composite_over_white():
    # Grayscale + alpha ("LA") with 0 alpha must become white (1.0), not black (0.0).
    la = Image.new("LA", (32, 32), (0, 0))
    out_la = preprocess_vggt_omega_pil_images([la], image_resolution=32, mode="balanced", patch_size=16)
    np.testing.assert_allclose(out_la.images_nhwc[0, 16, 16], np.array([1.0, 1.0, 1.0]), atol=1e-5)

    # Palette ("P") image with transparency index must also composite over white.
    pal = Image.new("P", (32, 32), 0)
    pal.putpalette([0, 0, 0, 255, 0, 0] + [0] * (254 * 3))
    pal.info["transparency"] = 0
    out_pal = preprocess_vggt_omega_pil_images([pal], image_resolution=32, mode="balanced", patch_size=16)
    np.testing.assert_allclose(out_pal.images_nhwc[0, 16, 16], np.array([1.0, 1.0, 1.0]), atol=1e-5)


def test_discovery_skips_macos_dotfiles_natural_sorts_and_depth_edge_filters(tmp_path):
    # Create out-of-order numbered images + macOS AppleDouble dotfile junk.
    for name in ("frame_10.png", "frame_2.png", "frame_1.png"):
        Image.new("RGB", (32, 32), (10, 20, 30)).save(tmp_path / name)
    (tmp_path / "._frame_1.png").write_bytes(b"not an image")

    discovered = discover_vggt_omega_images(tmp_path)
    assert [p.name for p in discovered] == ["frame_1.png", "frame_2.png", "frame_10.png"]

    # EXIF orientation tag 6 (rotate 90 CW) on 64x32 image -> 32x64 when exif_transpose=True
    exif_path = tmp_path / "rotated.jpg"
    img = Image.new("RGB", (64, 32), (100, 150, 200))
    exif = img.getexif()
    exif[274] = 6  # Orientation = Rotate 90 CW
    img.save(exif_path, exif=exif)

    transposed = load_and_preprocess_vggt_omega_images(exif_path, image_resolution=64, exif_transpose=True)
    raw = load_and_preprocess_vggt_omega_images(exif_path, image_resolution=64, exif_transpose=False)
    assert transposed.original_sizes == ((64, 32),)
    assert raw.original_sizes == ((32, 64),)
    assert transposed.crop_boxes_xyxy == ((0, 0, 32, 64),)
    assert transposed.pad_top_left_hw == ((0, 0),)

    # 3x3 relative depth discontinuity ("flying pixel") mask
    step_depth = np.ones((1, 8, 8), dtype=np.float32)
    step_depth[:, :, 4:] = 5.0
    edges = compute_depth_edge_mask(step_depth, rtol=0.03)
    assert edges.shape == (1, 8, 8)
    assert edges[0, 4, 3] and edges[0, 4, 4]
    assert not edges[0, 4, 0] and not edges[0, 4, 7]

    conf = np.ones_like(step_depth) * 10.0
    mask_edges_filtered = build_point_confidence_mask(
        step_depth, conf, conf_percentile=0.0, edge_rtol=0.03
    )
    mask_edges_kept = build_point_confidence_mask(
        step_depth, conf, conf_percentile=0.0, edge_rtol=None
    )
    assert not mask_edges_filtered[0, 4, 3]
    assert mask_edges_kept[0, 4, 3]

    # NaN hole adjacent to a real edge must NOT hide the edge, Inf must be flagged, and empty axis works.
    nan_depth = step_depth.copy()
    nan_depth[0, 3, 3] = np.nan
    nan_depth[0, 0, 0] = np.inf
    nan_edges = compute_depth_edge_mask(nan_depth, rtol=0.03)
    assert nan_edges[0, 4, 3]  # neighbor of NaN hole still sees the 1.0->5.0 step edge!
    assert nan_edges[0, 3, 3]  # NaN itself flagged
    assert nan_edges[0, 0, 0]  # Inf itself flagged
    assert compute_depth_edge_mask(np.empty((1, 0, 4), dtype=np.float32)).shape == (1, 0, 4)
    with pytest.raises(ValueError, match="finite and positive"):
        compute_depth_edge_mask(step_depth, rtol=float("nan"))
