"""Unit and contract tests for VGGT-Omega Scene GLB and COLMAP sparse exporters."""

from __future__ import annotations

import math
import struct
from pathlib import Path
import zipfile

import numpy as np
import pytest
from PIL import Image

from mlx_spatial.coordinate_systems import OPENCV_Y_DOWN, vertices_to_gltf_y_up
from mlx_spatial.spatialkit.glb_compare import parse_glb
from mlx_spatial.vggt_omega_colmap import (
    export_vggt_omega_colmap,
    resolve_colmap_image_names,
)
from mlx_spatial.vggt_omega_export import export_vggt_omega_scene_npz
from mlx_spatial.vggt_omega_geometry import (
    quat_to_mat,
    remap_vggt_omega_intrinsics_for_colmap,
    unproject_depth_to_world_points,
)
from mlx_spatial.vggt_omega_preprocess import load_and_preprocess_vggt_omega_images
from mlx_spatial.vggt_omega_scene_glb import (
    build_vggt_omega_scene_glb_payload,
    export_vggt_omega_scene_glb,
)


def _qvec2rotmat_scalar_first(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    """Independent COLMAP scalar-first `(qw, qx, qy, qz)` -> 3x3 rotation matrix."""

    return np.array(
        [
            [
                1.0 - 2.0 * qy * qy - 2.0 * qz * qz,
                2.0 * qx * qy - 2.0 * qz * qw,
                2.0 * qx * qz + 2.0 * qy * qw,
            ],
            [
                2.0 * qx * qy + 2.0 * qz * qw,
                1.0 - 2.0 * qx * qx - 2.0 * qz * qz,
                2.0 * qy * qz - 2.0 * qx * qw,
            ],
            [
                2.0 * qx * qz - 2.0 * qy * qw,
                2.0 * qy * qz + 2.0 * qx * qw,
                1.0 - 2.0 * qx * qx - 2.0 * qy * qy,
            ],
        ],
        dtype=np.float64,
    )


def _unpack_accessor(document: dict, bin_blob: bytes, accessor_index: int) -> np.ndarray:
    acc = document["accessors"][accessor_index]
    bv = document["bufferViews"][acc["bufferView"]]
    offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    count = int(acc["count"])
    comp_map = {
        5121: np.dtype("<u1"),
        5123: np.dtype("<u2"),
        5125: np.dtype("<u4"),
        5126: np.dtype("<f4"),
    }
    type_widths = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
    dtype = comp_map[int(acc["componentType"])]
    width = type_widths[str(acc["type"])]
    nbytes = count * width * dtype.itemsize
    arr = np.frombuffer(bin_blob, dtype=dtype, count=count * width, offset=offset)
    return arr.reshape((count, width)) if width > 1 else arr


def _validate_glb_strict(payload: bytes) -> tuple[dict, bytes]:
    """Validate glTF 2.0 binary container alignment, padding bytes, and accessor bounds."""

    assert len(payload) >= 28
    magic, version, total_length = struct.unpack_from("<III", payload, 0)
    assert magic == 0x46546C67
    assert version == 2
    assert total_length == len(payload)
    assert total_length % 4 == 0

    json_len, json_type = struct.unpack_from("<I4s", payload, 12)
    assert json_type == b"JSON"
    assert json_len % 4 == 0
    json_slice = payload[20 : 20 + json_len]
    # Any trailing JSON chunk padding bytes must strictly be ASCII spaces (0x20).
    stripped_json = json_slice.rstrip(b" ")
    assert stripped_json.endswith(b"}")
    assert set(json_slice[len(stripped_json) :]) <= {0x20}

    bin_header_off = 20 + json_len
    bin_len, bin_type = struct.unpack_from("<I4s", payload, bin_header_off)
    assert bin_type == b"BIN\x00"
    assert bin_len % 4 == 0
    assert bin_header_off + 8 + bin_len == total_length

    parsed = parse_glb(payload)
    doc = parsed.document
    bin_blob = parsed.bin_blob
    assert len(bin_blob) == bin_len
    assert doc["asset"]["version"] == "2.0"
    assert "KHR_materials_unlit" in doc["extensionsUsed"]
    assert "extensionsRequired" not in doc
    assert doc["buffers"][0]["byteLength"] == len(bin_blob)

    for bv in doc["bufferViews"]:
        assert int(bv["byteOffset"]) % 4 == 0
        assert int(bv["byteOffset"]) + int(bv["byteLength"]) <= len(bin_blob)
        assert int(bv["target"]) in {34962, 34963}

    # Verify all inter-view alignment padding and trailing BIN chunk padding bytes are strictly 0x00.
    sorted_views = sorted(doc["bufferViews"], key=lambda v: int(v["byteOffset"]))
    cursor = 0
    for bv in sorted_views:
        start = int(bv["byteOffset"])
        end = start + int(bv["byteLength"])
        assert start >= cursor
        assert set(bin_blob[cursor:start]) <= {0x00}
        cursor = end
    assert set(bin_blob[cursor:]) <= {0x00}

    for mesh in doc["meshes"]:
        for prim in mesh["primitives"]:
            attrs = prim["attributes"]
            pos_acc = doc["accessors"][attrs["POSITION"]]
            assert pos_acc["componentType"] == 5126
            assert pos_acc["type"] == "VEC3"
            pos_data = _unpack_accessor(doc, bin_blob, attrs["POSITION"])
            assert np.all(np.isfinite(pos_data))
            np.testing.assert_allclose(pos_acc["min"], pos_data.min(axis=0), atol=1e-6)
            np.testing.assert_allclose(pos_acc["max"], pos_data.max(axis=0), atol=1e-6)

            col_acc = doc["accessors"][attrs["COLOR_0"]]
            assert col_acc["componentType"] == 5121
            assert col_acc["type"] == "VEC4"
            assert col_acc["normalized"] is True
            assert col_acc["count"] == pos_acc["count"]

            if "indices" in prim:
                idx_acc = doc["accessors"][prim["indices"]]
                assert idx_acc["type"] == "SCALAR"
                idx_data = _unpack_accessor(doc, bin_blob, prim["indices"])
                assert int(idx_data.min()) >= 0
                assert int(idx_data.max()) < int(pos_acc["count"])
                assert idx_acc["min"] == [int(idx_data.min())]
                assert idx_acc["max"] == [int(idx_data.max())]
                if int(pos_acc["count"]) < 65535:
                    assert idx_acc["componentType"] == 5123
                else:
                    assert idx_acc["componentType"] == 5125

    return doc, bin_blob


def _make_pose(rx: float, ry: float, rz: float, tx: float, ty: float, tz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    rot_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    rot_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rot_z = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rot = rot_z @ rot_y @ rot_x
    mat = np.zeros((3, 4), dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = [tx, ty, tz]
    return mat


def test_scene_glb_coordinates_linear_color_winding_aspect_and_align_to_frame0(tmp_path) -> None:
    ext = np.stack(
        [
            _make_pose(0.25, -0.4, 0.15, 1.2, -0.5, 2.0),
            _make_pose(-0.1, 0.6, -0.2, -0.8, 0.3, 1.5),
        ],
        axis=0,
    ).astype(np.float32)
    intr = np.array(
        [
            [[400.0, 0.0, 256.0], [0.0, 400.0, 256.0], [0.0, 0.0, 1.0]],
            [[400.0, 0.0, 256.0], [0.0, 400.0, 256.0], [0.0, 0.0, 1.0]],
        ],
        dtype=np.float32,
    )
    # Mixed portrait (512x256) and landscape (256x512) padded inside 512x512
    resized_sizes = [(512, 256), (256, 512)]
    pad_top_left = [(0, 128), (128, 0)]

    pts = np.array(
        [
            [1.0, 2.0, 3.0],
            [-1.5, 0.5, 4.0],
            [0.2, -0.7, 2.5],
            [2.0, 1.2, 5.0],
        ],
        dtype=np.float32,
    )
    srgb = np.array(
        [
            [0.0, 0.5, 1.0],
            [0.03, 0.25, 0.75],
            [1.0, 0.0, 0.5],
            [0.2, 0.8, 0.4],
        ],
        dtype=np.float32,
    )

    out_glb = tmp_path / "scene.glb"
    stats = export_vggt_omega_scene_glb(
        out_glb,
        extrinsics=ext,
        intrinsics=intr,
        processed_size_hw=(512, 512),
        selected_points_xyz=pts,
        selected_colors_rgb_float=srgb,
        resized_sizes_hw=resized_sizes,
        pad_top_left_hw=pad_top_left,
        frustum_scale=0.1,
        align_to_frame0=False,
    )
    assert stats.path == out_glb
    assert stats.point_count == 4
    assert stats.camera_count == 2
    assert stats.align_to_frame0 is False
    assert not any(p.name.endswith(".tmp") for p in tmp_path.iterdir())

    doc, bin_blob = _validate_glb_strict(out_glb.read_bytes())
    assert [node["name"] for node in doc["nodes"]] == [
        "VGGT_Omega_Scene",
        "PointCloud",
        "CameraFrustums",
    ]
    assert doc["nodes"][0]["children"] == [1, 2]

    # 1. Verify OpenCV -> glTF Y-up coordinate mapping (x, -y, -z)
    pt_prim = doc["meshes"][0]["primitives"][0]
    assert pt_prim["mode"] == 0
    pos_gltf = _unpack_accessor(doc, bin_blob, pt_prim["attributes"]["POSITION"])
    expected_gltf = vertices_to_gltf_y_up(pts, source_coordinate_system=OPENCV_Y_DOWN)
    np.testing.assert_allclose(pos_gltf, expected_gltf, atol=1e-6)

    # 2. Verify IEC 61966-2-1 sRGB -> linear RGB u8 RGBA conversion (0.5 sRGB -> 55 linear, NOT 128)
    col_rgba = _unpack_accessor(doc, bin_blob, pt_prim["attributes"]["COLOR_0"])
    expected_lin_05 = int(round((((0.5 + 0.055) / 1.055) ** 2.4) * 255.0))
    expected_lin_003 = int(round((0.03 / 12.92) * 255.0))
    assert tuple(col_rgba[0]) == (0, expected_lin_05, 255, 255)
    assert int(col_rgba[1, 0]) == expected_lin_003
    assert expected_lin_05 == 55

    # 3. Verify outward CCW winding on camera frustum walls and prism struts,
    #    plus active unpadded aspect ratios (portrait 0.5 vs landscape 2.0)
    cam_prims = doc["meshes"][1]["primitives"]
    assert len(cam_prims) == 2
    assert cam_prims[0]["mode"] == 4
    assert cam_prims[1]["mode"] == 4
    assert doc["materials"][cam_prims[0]["material"]]["alphaMode"] == "BLEND"
    assert doc["materials"][cam_prims[1]["material"]]["alphaMode"] == "OPAQUE"

    wall_pos = _unpack_accessor(doc, bin_blob, cam_prims[0]["attributes"]["POSITION"]).astype(np.float64)
    wall_idx = _unpack_accessor(doc, bin_blob, cam_prims[0]["indices"]).reshape(-1, 3)
    for cam_i in range(2):
        verts_c = wall_pos[cam_i * 5 : (cam_i + 1) * 5]
        center_c = verts_c.mean(axis=0)
        for tri in wall_idx[cam_i * 4 : (cam_i + 1) * 4]:
            p0, p1, p2 = wall_pos[tri[0]], wall_pos[tri[1]], wall_pos[tri[2]]
            normal = np.cross(p1 - p0, p2 - p0)
            tri_center = (p0 + p1 + p2) / 3.0
            assert float(np.dot(normal, tri_center - center_c)) > 0.0

        width_base = float(np.linalg.norm(verts_c[2] - verts_c[1]))
        height_base = float(np.linalg.norm(verts_c[4] - verts_c[1]))
        expected_aspect = 0.5 if cam_i == 0 else 2.0
        assert width_base / height_base == pytest.approx(expected_aspect, rel=1e-4)

    # Check outward CCW normals on every 6-vertex prism strut (first 48 vertices per camera)
    # and verify the top-edge up-orientation fin triangle (last 3 vertices per camera).
    strut_pos = _unpack_accessor(doc, bin_blob, cam_prims[1]["attributes"]["POSITION"]).astype(np.float64)
    strut_idx = _unpack_accessor(doc, bin_blob, cam_prims[1]["indices"]).reshape(-1, 3)
    assert strut_pos.shape[0] == 2 * 51  # 2 cameras * (8*6 prism verts + 3 fin verts)
    for cam_i in range(2):
        base_tri = cam_i * (8 * 6 + 1)
        for edge_i in range(8):
            tri_slice = strut_idx[base_tri + edge_i * 6 : base_tri + (edge_i + 1) * 6]
            prism_verts = strut_pos[np.unique(tri_slice)]
            prism_center = prism_verts.mean(axis=0)
            for tri in tri_slice:
                p0, p1, p2 = strut_pos[tri[0]], strut_pos[tri[1]], strut_pos[tri[2]]
                normal = np.cross(p1 - p0, p2 - p0)
                tri_center = (p0 + p1 + p2) / 3.0
                assert float(np.dot(normal, tri_center - prism_center)) > 0.0

        # Fin triangle: base sits on top edge (v1 -> v2) and tip points strictly along camera +Y up (v1 - v4)
        verts_c = wall_pos[cam_i * 5 : (cam_i + 1) * 5]
        v1, v2, v4 = verts_c[1], verts_c[2], verts_c[4]
        fin_verts = strut_pos[cam_i * 51 + 48 : cam_i * 51 + 51]
        f0, f2, f1 = fin_verts[0], fin_verts[1], fin_verts[2]
        np.testing.assert_allclose(f0, v1 + 0.35 * (v2 - v1), atol=1e-5)
        np.testing.assert_allclose(f1, v1 + 0.65 * (v2 - v1), atol=1e-5)
        fin_dir = f2 - 0.5 * (f0 + f1)
        cam_up = v1 - v4
        cos_up = float(np.dot(fin_dir, cam_up) / (np.linalg.norm(fin_dir) * np.linalg.norm(cam_up)))
        assert cos_up == pytest.approx(1.0, abs=1e-5)

    # 4. Verify align_to_frame0=True puts camera 0 at origin looking -Z with +Y up
    #    while preserving all pairwise Euclidean distances
    aligned_payload, aligned_stats = build_vggt_omega_scene_glb_payload(
        extrinsics=ext,
        intrinsics=intr,
        processed_size_hw=(512, 512),
        selected_points_xyz=pts,
        selected_colors_rgb_float=srgb,
        resized_sizes_hw=resized_sizes,
        pad_top_left_hw=pad_top_left,
        frustum_scale=0.1,
        align_to_frame0=True,
    )
    assert aligned_stats.align_to_frame0 is True
    a_doc, a_bin = _validate_glb_strict(aligned_payload)
    a_pts = _unpack_accessor(a_doc, a_bin, a_doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"])
    a_wall = _unpack_accessor(a_doc, a_bin, a_doc["meshes"][1]["primitives"][0]["attributes"]["POSITION"])

    # Camera 0 apex at (0, 0, 0); base center at (0, 0, -frustum_depth); v1 (top-left) has y > 0
    np.testing.assert_allclose(a_wall[0], [0.0, 0.0, 0.0], atol=1e-5)
    base_center_0 = a_wall[1:5].mean(axis=0)
    np.testing.assert_allclose(base_center_0, [0.0, 0.0, -aligned_stats.frustum_depth], atol=1e-5)
    assert float(a_wall[1, 1]) > 0.0 and float(a_wall[4, 1]) < 0.0

    # Pairwise distance matrix over [all points + all camera centers] is invariant
    orig_all = np.concatenate([pos_gltf, wall_pos[[0, 5]].astype(np.float32)], axis=0)
    algn_all = np.concatenate([a_pts, a_wall[[0, 5]]], axis=0)
    d_orig = np.linalg.norm(orig_all[:, None, :] - orig_all[None, :, :], axis=-1)
    d_algn = np.linalg.norm(algn_all[:, None, :] - algn_all[None, :, :], axis=-1)
    np.testing.assert_allclose(d_algn, d_orig, atol=1e-4)


def test_scene_glb_edge_cases_and_u32_index_promotion() -> None:
    ext1 = np.eye(3, 4, dtype=np.float32)[None]
    intr1 = np.array([[[200.0, 0.0, 64.0], [0.0, 200.0, 64.0], [0.0, 0.0, 1.0]]], dtype=np.float32)

    # 1. 0 points + 1 camera cleanly omits PointCloud node
    zero_pts_payload, zero_stats = build_vggt_omega_scene_glb_payload(
        extrinsics=ext1,
        intrinsics=intr1,
        processed_size_hw=(128, 128),
        selected_points_xyz=np.empty((0, 3), dtype=np.float32),
        selected_colors_rgb_float=np.empty((0, 3), dtype=np.float32),
    )
    assert zero_stats.point_count == 0
    assert zero_stats.camera_count == 1
    assert math.isfinite(zero_stats.frustum_depth) and zero_stats.frustum_depth > 0.0
    doc0, _ = _validate_glb_strict(zero_pts_payload)
    assert [node["name"] for node in doc0["nodes"]] == ["VGGT_Omega_Scene", "CameraFrustums"]

    # 2. 1 camera + 1 point produces finite positive frustum_depth
    one_pt_payload, one_stats = build_vggt_omega_scene_glb_payload(
        extrinsics=ext1,
        intrinsics=intr1,
        processed_size_hw=(128, 128),
        selected_points_xyz=np.array([[0.0, 0.0, 3.0]], dtype=np.float32),
        selected_colors_rgb_float=np.array([[0.5, 0.5, 0.5]], dtype=np.float32),
    )
    assert one_stats.point_count == 1
    assert one_stats.frustum_depth == pytest.approx(0.05 * 3.0, rel=1e-4)
    _validate_glb_strict(one_pt_payload)

    # 3. >= 65535 vertices promotes indices to UNSIGNED_INT (5125) while < 65535 stays UNSIGNED_SHORT (5123)
    # 1286 cameras -> 6,430 wall verts (< 65535 -> u16) and 65,586 strut verts (>= 65535 -> u32)
    num_many = 1286
    ext_many = np.repeat(ext1, num_many, axis=0)
    ext_many[:, 0, 3] = np.linspace(0.0, 10.0, num_many, dtype=np.float32)
    intr_many = np.repeat(intr1, num_many, axis=0)
    many_payload, many_stats = build_vggt_omega_scene_glb_payload(
        extrinsics=ext_many,
        intrinsics=intr_many,
        processed_size_hw=(128, 128),
    )
    assert many_stats.camera_count == num_many
    doc_many, _ = _validate_glb_strict(many_payload)
    prims = doc_many["meshes"][0]["primitives"]
    wall_idx_acc = doc_many["accessors"][prims[0]["indices"]]
    strut_idx_acc = doc_many["accessors"][prims[1]["indices"]]
    assert wall_idx_acc["componentType"] == 5123
    assert strut_idx_acc["componentType"] == 5125

    # 4. Points-only GLB (num_cams == 0) + (world_points, colors_rgb_float, mask) path + NaN/Inf RGB clamping
    wp = np.array([[[[1.0, 2.0, 3.0], [-1.0, 0.0, 2.0]]]], dtype=np.float32)
    rgb_dirty = np.array([[[[np.nan, np.inf, -np.inf], [-0.5, 1.5, 0.5]]]], dtype=np.float32)
    mask_wp = np.ones((1, 1, 2), dtype=np.bool_)
    pts_only_payload, pts_only_stats = build_vggt_omega_scene_glb_payload(
        extrinsics=np.empty((0, 3, 4), dtype=np.float32),
        intrinsics=np.empty((0, 3, 3), dtype=np.float32),
        processed_size_hw=(128, 128),
        world_points=wp,
        colors_rgb_float=rgb_dirty,
        mask=mask_wp,
    )
    assert pts_only_stats.point_count == 2 and pts_only_stats.camera_count == 0
    doc_pts, bin_pts = _validate_glb_strict(pts_only_payload)
    assert [node["name"] for node in doc_pts["nodes"]] == ["VGGT_Omega_Scene", "PointCloud"]
    col_pts = _unpack_accessor(doc_pts, bin_pts, doc_pts["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"])
    assert tuple(col_pts[0]) == (0, 255, 0, 255)
    assert tuple(col_pts[1]) == (0, 255, 55, 255)

    # 5. align_to_frame0 precision on large translations, 0 points, and non-orthogonal extrinsics
    ext_large = _make_pose(0.4, -0.3, 0.2, 5000.0, -3000.0, 2000.0)[None]
    aligned_zero_pts, _ = build_vggt_omega_scene_glb_payload(
        extrinsics=ext_large,
        intrinsics=intr1,
        processed_size_hw=(128, 128),
        align_to_frame0=True,
    )
    doc_lg, bin_lg = _validate_glb_strict(aligned_zero_pts)
    wall_lg = _unpack_accessor(doc_lg, bin_lg, doc_lg["meshes"][0]["primitives"][0]["attributes"]["POSITION"])
    np.testing.assert_allclose(wall_lg[0], [0.0, 0.0, 0.0], atol=1e-6)

    # Non-orthogonal scaled extrinsic keeps camera 0 apex and point at camera 0 center locked at (0, 0, 0)
    ext_scaled = ext_large.copy()
    ext_scaled[0, :3, :3] *= 1.5
    cam0_world_center = np.linalg.solve(ext_scaled[0, :3, :3], -ext_scaled[0, :3, 3]).astype(np.float32)
    non_ortho_payload, _ = build_vggt_omega_scene_glb_payload(
        extrinsics=ext_scaled,
        intrinsics=intr1,
        processed_size_hw=(128, 128),
        selected_points_xyz=cam0_world_center[None, :],
        selected_colors_rgb_float=np.array([[1.0, 1.0, 1.0]], dtype=np.float32),
        align_to_frame0=True,
    )
    doc_no, bin_no = _validate_glb_strict(non_ortho_payload)
    pt_no = _unpack_accessor(doc_no, bin_no, doc_no["meshes"][0]["primitives"][0]["attributes"]["POSITION"])
    wall_no = _unpack_accessor(doc_no, bin_no, doc_no["meshes"][1]["primitives"][0]["attributes"]["POSITION"])
    np.testing.assert_allclose(wall_no[0], [0.0, 0.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(pt_no[0], [0.0, 0.0, 0.0], atol=1e-3)

    # 6. Invalid arguments raise cleanly (overflow, negative fx, mismatched/non-positive resized_sizes_hw)
    with pytest.raises(ValueError, match="frustum_scale"):
        build_vggt_omega_scene_glb_payload(
            extrinsics=ext1, intrinsics=intr1, processed_size_hw=(128, 128), frustum_scale=0.0
        )
    with pytest.raises(ValueError, match="0 points and 0 cameras"):
        build_vggt_omega_scene_glb_payload(
            extrinsics=np.empty((0, 3, 4), dtype=np.float32),
            intrinsics=np.empty((0, 3, 3), dtype=np.float32),
            processed_size_hw=(128, 128),
        )
    with pytest.raises(ValueError, match="provided together"):
        build_vggt_omega_scene_glb_payload(
            extrinsics=ext1,
            intrinsics=intr1,
            processed_size_hw=(128, 128),
            selected_points_xyz=np.zeros((2, 3), dtype=np.float32),
        )
    ext_huge = np.eye(3, 4, dtype=np.float64)[None]
    ext_huge[0, 0, 3] = 1e40
    with pytest.raises(ValueError, match="float32 range"):
        build_vggt_omega_scene_glb_payload(
            extrinsics=ext_huge, intrinsics=intr1, processed_size_hw=(128, 128)
        )
    intr_neg = intr1.copy()
    intr_neg[0, 0, 0] = -100.0
    with pytest.raises(ValueError, match="focal lengths"):
        build_vggt_omega_scene_glb_payload(
            extrinsics=ext1, intrinsics=intr_neg, processed_size_hw=(128, 128)
        )
    with pytest.raises(ValueError, match="resized_sizes_hw"):
        build_vggt_omega_scene_glb_payload(
            extrinsics=ext1,
            intrinsics=intr1,
            processed_size_hw=(128, 128),
            resized_sizes_hw=[(0, 128)],
        )
    with pytest.raises(ValueError, match="resized_sizes_hw length"):
        build_vggt_omega_scene_glb_payload(
            extrinsics=ext1,
            intrinsics=intr1,
            processed_size_hw=(128, 128),
            resized_sizes_hw=[(128, 128), (128, 128)],
        )


@pytest.mark.parametrize("space", ["original", "processed"])
@pytest.mark.parametrize("pixel_center_offset", [0.5, 0.0])
def test_colmap_roundtrip_reprojection_extreme_odd_cropped_padded_batch(
    tmp_path: Path,
    space: str,
    pixel_center_offset: float,
) -> None:
    """Verify < 1e-4 px COLMAP reprojection on odd-cropped + extreme-cropped + center-padded frames."""

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    # Frame 0: extreme portrait 401x100 (cropped vertically + padded horizontally)
    # Frame 1: extreme landscape 100x401 (cropped horizontally + padded vertically)
    # Frame 2: odd regular 321x241
    shapes = [(401, 100), (100, 401), (321, 241)]
    paths = []
    for idx, (h, w) in enumerate(shapes):
        arr = np.full((h, w, 3), (idx * 60 + 40) % 255, dtype=np.uint8)
        p = img_dir / f"frame_{idx}.png"
        Image.fromarray(arr).save(p)
        paths.append(p)

    pre = load_and_preprocess_vggt_omega_images(
        paths, image_resolution=256, mode="balanced", patch_size=16
    )
    proc_h, proc_w = pre.processed_size
    num_frames = pre.frame_count
    assert num_frames == 3
    # Ensure both aspect cropping and center padding actually occurred!
    assert any(
        box != (0, 0, orig_w, orig_h)
        for box, (orig_h, orig_w) in zip(pre.crop_boxes_xyxy, pre.original_sizes, strict=True)
    )
    assert any(pad != (0, 0) for pad in pre.pad_top_left_hw)

    ext = np.stack(
        [
            _make_pose(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            _make_pose(0.18, -0.35, 0.12, 0.7, -0.25, 0.4),
            _make_pose(-0.22, 0.45, -0.3, -0.5, 0.6, 0.9),
        ],
        axis=0,
    )
    intr = np.array(
        [
            [[210.0, 0.0, proc_w / 2.0], [0.0, 215.0, proc_h / 2.0], [0.0, 0.0, 1.0]],
            [[195.0, 0.0, proc_w / 2.0], [0.0, 198.0, proc_h / 2.0], [0.0, 0.0, 1.0]],
            [[230.0, 0.0, proc_w / 2.0], [0.0, 228.0, proc_h / 2.0], [0.0, 0.0, 1.0]],
        ],
        dtype=np.float64,
    )

    depth = np.linspace(1.5, 4.5, num_frames * proc_h * proc_w, dtype=np.float32).reshape(
        num_frames, proc_h, proc_w
    )
    world_pts = unproject_depth_to_world_points(
        depth,
        ext.astype(np.float32),
        intr.astype(np.float32),
        pixel_center_offset=pixel_center_offset,
    )

    colmap_root = tmp_path / f"colmap_{space}_{pixel_center_offset}"
    stats = export_vggt_omega_colmap(
        colmap_root,
        image_paths=pre.image_paths,
        extrinsics=ext,
        intrinsics=intr,
        processed_size_hw=pre.processed_size,
        original_sizes_hw=pre.original_sizes,
        resized_sizes_hw=pre.resized_sizes,
        crop_boxes_xyxy=pre.crop_boxes_xyxy,
        pad_top_left_hw=pre.pad_top_left_hw,
        pixel_center_offset=pixel_center_offset,
        space=space,
        world_points=world_pts,
        colors_rgb_float=pre.images_nhwc,
        mask=pre.valid_masks,
        max_points=250,
    )

    assert stats.sparse_dir == colmap_root / "sparse" / "0"
    assert stats.camera_count == 3
    assert stats.image_count == 3
    assert stats.point_count == 250
    assert stats.space == space

    # Parse cameras.txt strictly
    cam_lines = [
        line
        for line in stats.cameras_txt.read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#")
    ]
    assert len(cam_lines) == 3

    # Parse images.txt strictly: exact 2 lines per image + trailing blank line at EOF
    raw_images_txt = stats.images_txt.read_text(encoding="utf-8")
    assert raw_images_txt.endswith("\n\n")
    img_all_lines = raw_images_txt.splitlines()
    comment_lines = [line for line in img_all_lines if line.startswith("#")]
    data_lines = img_all_lines[len(comment_lines) :]
    assert len(data_lines) == 2 * num_frames
    for frame_i in range(num_frames):
        assert data_lines[2 * frame_i + 1] == ""

    max_reproj_err = 0.0
    for frame_i in range(num_frames):
        cam_toks = cam_lines[frame_i].split()
        assert int(cam_toks[0]) == frame_i + 1
        assert cam_toks[1] == "PINHOLE"
        cam_w, cam_h = int(cam_toks[2]), int(cam_toks[3])
        fx_c, fy_c, cx_c, cy_c = (float(v) for v in cam_toks[4:8])

        if space == "original":
            assert (cam_h, cam_w) == pre.original_sizes[frame_i]
        else:
            assert (cam_h, cam_w) == pre.processed_size

        img_toks = data_lines[2 * frame_i].split(maxsplit=9)
        assert int(img_toks[0]) == frame_i + 1
        assert not img_toks[1].startswith("-")  # canonical qw >= 0, never -0.0000000000
        qw, qx, qy, qz = (float(v) for v in img_toks[1:5])
        tx, ty, tz = (float(v) for v in img_toks[5:8])
        assert int(img_toks[8]) == frame_i + 1
        assert img_toks[9] == f"frame_{frame_i}.png"
        assert qw >= 0.0
        assert math.isclose(math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz), 1.0, abs_tol=1e-9)

        rot_rec = _qvec2rotmat_scalar_first(qw, qx, qy, qz)
        np.testing.assert_allclose(rot_rec, ext[frame_i, :3, :3], atol=1e-7)
        t_rec = np.array([tx, ty, tz], dtype=np.float64)
        np.testing.assert_allclose(t_rec, ext[frame_i, :3, 3], atol=1e-7)

        # Sample 12 active pixels spread across the unpadded active region and verify reprojection!
        pad_top, pad_left = pre.pad_top_left_hw[frame_i]
        res_h, res_w = pre.resized_sizes[frame_i]
        left, top, right, bottom = pre.crop_boxes_xyxy[frame_i]
        sx = float(right - left) / float(res_w)
        sy = float(bottom - top) / float(res_h)

        ys = np.linspace(pad_top, pad_top + res_h - 1, 4, dtype=np.int64)
        xs = np.linspace(pad_left, pad_left + res_w - 1, 3, dtype=np.int64)
        for vp in ys:
            for up in xs:
                assert pre.valid_masks[frame_i, vp, up]
                pw = world_pts[frame_i, vp, up].astype(np.float64)
                pc = rot_rec @ pw + t_rec
                u_reproj = fx_c * (pc[0] / pc[2]) + cx_c
                v_reproj = fy_c * (pc[1] / pc[2]) + cy_c

                if space == "processed":
                    u_expected = float(up) + 0.5
                    v_expected = float(vp) + 0.5
                else:
                    u_expected = float(left) + sx * (float(up - pad_left) + 0.5)
                    v_expected = float(top) + sy * (float(vp - pad_top) + 0.5)

                err = math.hypot(u_reproj - u_expected, v_reproj - v_expected)
                max_reproj_err = max(max_reproj_err, err)

    assert max_reproj_err < 1e-4

    # Verify full row-by-row parity between points3D.txt and 27 B/pt points3D.ply (zero normals)
    pts_txt_lines = [
        line
        for line in stats.points3d_txt.read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#")
    ]
    assert len(pts_txt_lines) == 250

    ply_raw = stats.points3d_ply.read_bytes()
    header_end = ply_raw.index(b"end_header\n") + len(b"end_header\n")
    header_text = ply_raw[:header_end].decode("ascii")
    assert "element vertex 250\n" in header_text
    assert "property float nx\nproperty float ny\nproperty float nz\n" in header_text
    body = ply_raw[header_end:]
    assert len(body) == 250 * 27
    for row_i, line in enumerate(pts_txt_lines):
        toks = line.split()
        assert int(toks[0]) == row_i + 1
        assert toks[7] == "0.0"
        tx_p, ty_p, tz_p = float(toks[1]), float(toks[2]), float(toks[3])
        tr, tg, tb = int(toks[4]), int(toks[5]), int(toks[6])
        x, y, z, nx, ny, nz, r, g, b = struct.unpack_from("<ffffffBBB", body, row_i * 27)
        assert (nx, ny, nz) == (0.0, 0.0, 0.0)
        assert (r, g, b) == (tr, tg, tb)
        np.testing.assert_allclose([x, y, z], [tx_p, ty_p, tz_p], atol=2e-6)


def test_colmap_image_name_disambiguation_and_zero_point_export(tmp_path: Path) -> None:
    # 1. Unique basenames stay short
    assert resolve_colmap_image_names([Path("/a/001.jpg"), Path("/b/002.jpg")]) == (
        "001.jpg",
        "002.jpg",
    )

    # 2. Duplicate basenames across subdirectories keep common-parent POSIX relative paths
    assert resolve_colmap_image_names(
        [tmp_path / "camA" / "0001.jpg", tmp_path / "camB" / "0001.jpg"]
    ) == ("camA/0001.jpg", "camB/0001.jpg")

    # 3. Case-insensitive APFS basename collisions also disambiguate
    apfs_names = resolve_colmap_image_names(
        [tmp_path / "dir1" / "IMG.JPG", tmp_path / "dir2" / "img.jpg"]
    )
    assert apfs_names == ("dir1/IMG.JPG", "dir2/img.jpg")

    # 4. Identical repeated path gets deterministic unique frame-indexed fallback even when
    #    a file matching `{idx:06d}_{name}` already exists earlier in the batch
    preexisting = tmp_path / "dir" / "000002_foo.png"
    repeated = tmp_path / "dir" / "foo.png"
    rep_names = resolve_colmap_image_names([preexisting, repeated, repeated])
    assert len({name.lower() for name in rep_names}) == 3
    assert rep_names == ("000002_foo.png", "foo.png", "000002_1_foo.png")

    # 5. Synthetic <memory:i>, degenerate paths (".", "/", ".."), and control chars (\t, \r, \n) are sanitized
    syn_names = resolve_colmap_image_names(
        ["<memory:0>", ".", "/", "..", "  dir/bad\t\r\nname.png  "]
    )
    assert syn_names == (
        "frame_000000.png",
        "frame_000001.png",
        "frame_000002.png",
        "frame_000003.png",
        "badname.png",
    )

    # 6. Zero-point COLMAP export + multi-chunk points3D.txt (> 20,000 rows) + -0.0 qw canonicalization
    ext = np.eye(3, 4, dtype=np.float32)[None]
    # 180-deg X rotation yields w == 0.0 (potentially -0.0 depending on float sign); must never write "-0.000..."
    ext_180 = np.array([[[1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0]]], dtype=np.float64)
    intr = np.array([[[100.0, 0.0, 32.0], [0.0, 100.0, 32.0], [0.0, 0.0, 1.0]]], dtype=np.float32)
    zero_stats = export_vggt_omega_colmap(
        tmp_path / "colmap_empty",
        image_paths=[tmp_path / "frame0.png"],
        extrinsics=ext_180,
        intrinsics=intr,
        processed_size_hw=(64, 64),
        original_sizes_hw=[(64, 64)],
        resized_sizes_hw=[(64, 64)],
        selected_points_xyz=np.empty((0, 3), dtype=np.float32),
        selected_colors_rgb_float=np.empty((0, 3), dtype=np.float32),
    )
    assert zero_stats.point_count == 0
    img_line_180 = [
        l for l in zero_stats.images_txt.read_text(encoding="utf-8").splitlines()
        if l and not l.startswith("#")
    ][0]
    assert "-0.0000000000" not in img_line_180
    txt_data = [
        line
        for line in zero_stats.points3d_txt.read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#")
    ]
    assert txt_data == []
    ply_bytes = zero_stats.points3d_ply.read_bytes()
    header_end = ply_bytes.index(b"end_header\n") + len(b"end_header\n")
    assert b"element vertex 0\n" in ply_bytes[:header_end]
    assert len(ply_bytes[header_end:]) == 0

    # Multi-chunk points3D.txt streaming (> 20,000 points) preserves contiguous 1-based IDs
    n_many = 25_005
    many_xyz = np.linspace(0.0, 10.0, n_many * 3, dtype=np.float32).reshape(n_many, 3)
    many_rgb = np.full((n_many, 3), 0.5, dtype=np.float32)
    many_stats = export_vggt_omega_colmap(
        tmp_path / "colmap_chunked",
        image_paths=[tmp_path / "frame0.png"],
        extrinsics=ext,
        intrinsics=intr,
        processed_size_hw=(64, 64),
        original_sizes_hw=[(64, 64)],
        resized_sizes_hw=[(64, 64)],
        selected_points_xyz=many_xyz,
        selected_colors_rgb_float=many_rgb,
    )
    assert many_stats.point_count == n_many
    chunked_lines = [
        l for l in many_stats.points3d_txt.read_text(encoding="utf-8").splitlines()
        if l and not l.startswith("#")
    ]
    assert len(chunked_lines) == n_many
    assert chunked_lines[0].startswith("1 ")
    assert chunked_lines[19_999].startswith("20000 ")
    assert chunked_lines[20_000].startswith("20001 ")
    assert chunked_lines[-1].startswith(f"{n_many} ")

    # 7. Remap helper default crop_boxes_xyxy=()/pad_top_left_hw=() fallbacks & NumPy array inputs + errors
    remapped_def, sizes_def = remap_vggt_omega_intrinsics_for_colmap(
        intr,
        processed_size_hw=(64, 64),
        original_sizes_hw=[(128, 128)],
        resized_sizes_hw=[(32, 64)],
        space="original",
    )
    assert sizes_def == ((128, 128),)
    # sy = 128/32 = 4, sx = 128/64 = 2, pad_top = (64-32)//2 = 16, pad_left = 0
    assert remapped_def[0, 0, 0] == pytest.approx(200.0)
    assert remapped_def[0, 1, 1] == pytest.approx(400.0)
    assert remapped_def[0, 0, 2] == pytest.approx(64.0)
    assert remapped_def[0, 1, 2] == pytest.approx(64.0)

    # NumPy array crop_boxes_xyxy / pad_top_left_hw must not trigger ValueError on truthiness
    remapped_np, _ = remap_vggt_omega_intrinsics_for_colmap(
        intr,
        processed_size_hw=(64, 64),
        original_sizes_hw=[(128, 128)],
        resized_sizes_hw=[(32, 64)],
        crop_boxes_xyxy=np.array([[0, 0, 128, 128]], dtype=np.int64),
        pad_top_left_hw=np.array([[16, 0]], dtype=np.int64),
        space="original",
    )
    np.testing.assert_allclose(remapped_np, remapped_def)

    with pytest.raises(ValueError, match="space"):
        remap_vggt_omega_intrinsics_for_colmap(
            intr,
            processed_size_hw=(64, 64),
            original_sizes_hw=[(64, 64)],
            resized_sizes_hw=[(64, 64)],
            space="invalid",
        )
    # 8. quat_to_mat / scalar-first consistency sanity check on 180-deg rotation
    q180 = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)  # scalar-last (x=1, y=0, z=0, w=0)
    rot180 = quat_to_mat(q180)[0]
    np.testing.assert_allclose(rot180, _qvec2rotmat_scalar_first(0.0, 1.0, 0.0, 0.0), atol=1e-6)


@pytest.mark.parametrize("pixel_center_offset", [0.5, 0.0])
def test_scene_npz_atomic_compressed_uint8_and_world_points_roundtrip(
    tmp_path: Path,
    monkeypatch,
    pixel_center_offset: float,
) -> None:
    """Verify scene.npz is atomic, ZIP_DEFLATED, stores uint8 images, omits world_points, and round-trips."""

    num_frames, height, width = 2, 16, 24
    rng = np.random.default_rng(123)
    images_u8_expected = rng.integers(0, 256, size=(num_frames, height, width, 3), dtype=np.uint8)
    images_f32 = images_u8_expected.astype(np.float32) * np.float32(1.0 / 255.0)
    valid_masks = np.ones((num_frames, height, width), dtype=np.bool_)
    pose_enc = np.zeros((num_frames, 9), dtype=np.float32)
    pose_enc[:, 6] = 1.0
    pose_enc[:, 7:9] = 1.0
    ext = np.stack(
        [
            _make_pose(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            _make_pose(0.15, -0.25, 0.1, 0.5, -0.2, 0.3),
        ],
        axis=0,
    ).astype(np.float32)
    intr = np.repeat(
        np.array([[[28.0, 0.0, width / 2.0], [0.0, 26.0, height / 2.0], [0.0, 0.0, 1.0]]], dtype=np.float32),
        num_frames,
        axis=0,
    )
    depth = np.linspace(1.2, 4.0, num_frames * height * width, dtype=np.float32).reshape(
        num_frames, height, width, 1
    )
    depth_conf = np.full((num_frames, height, width), 3.5, dtype=np.float32)
    expected_world_points = unproject_depth_to_world_points(
        depth,
        ext,
        intr,
        pixel_center_offset=pixel_center_offset,
    )
    image_paths = [Path(f"view_{i:02d}.png") for i in range(num_frames)]

    out_dir = tmp_path / f"npz_{pixel_center_offset}"
    out_path = out_dir / "scene.npz"
    # Pass deprecated world_points kwarg to verify backward-compatible signature acceptance.
    written = export_vggt_omega_scene_npz(
        out_path,
        images_nhwc=images_f32,
        valid_masks=valid_masks,
        pose_enc=pose_enc,
        extrinsics=ext,
        intrinsics=intr,
        depth=depth,
        depth_conf=depth_conf,
        world_points=expected_world_points,
        pixel_center_offset=pixel_center_offset,
        image_paths=image_paths,
    )
    assert written == out_path
    assert [p.name for p in out_dir.iterdir()] == ["scene.npz"]

    with zipfile.ZipFile(out_path, "r") as zf:
        infos = zf.infolist()
        assert infos
        assert all(info.compress_type == zipfile.ZIP_DEFLATED for info in infos)

    with np.load(out_path) as bundle:
        assert "world_points" not in bundle.files
        assert "pixel_center_offset" in bundle.files
        assert bundle["images"].dtype == np.uint8
        np.testing.assert_array_equal(bundle["images"], images_u8_expected)
        assert bundle["pixel_center_offset"].dtype == np.float32
        assert float(bundle["pixel_center_offset"]) == pytest.approx(pixel_center_offset)
        reconstructed_wp = unproject_depth_to_world_points(
            bundle["depth"],
            bundle["extrinsics"],
            bundle["intrinsics"],
            pixel_center_offset=float(bundle["pixel_center_offset"]),
        )
        np.testing.assert_allclose(reconstructed_wp, expected_world_points, atol=1e-6)

    # Passing uint8 images directly (without world_points) keeps exact uint8 values.
    u8_path = out_dir / "scene_u8.npz"
    export_vggt_omega_scene_npz(
        u8_path,
        images_nhwc=images_u8_expected,
        valid_masks=valid_masks,
        pose_enc=pose_enc,
        extrinsics=ext,
        intrinsics=intr,
        depth=depth,
        depth_conf=depth_conf,
        pixel_center_offset=pixel_center_offset,
        image_paths=image_paths,
    )
    with np.load(u8_path) as bundle_u8:
        assert bundle_u8["images"].dtype == np.uint8
        np.testing.assert_array_equal(bundle_u8["images"], images_u8_expected)

    # Default pixel_center_offset aligns with pipeline/geometry default (0.5) and honors process umask.
    default_path = out_dir / "scene_default.npz"
    export_vggt_omega_scene_npz(
        default_path,
        images_nhwc=images_u8_expected,
        valid_masks=valid_masks,
        pose_enc=pose_enc,
        extrinsics=ext,
        intrinsics=intr,
        depth=depth,
        depth_conf=depth_conf,
        image_paths=image_paths,
    )
    with np.load(default_path) as bundle_default:
        assert float(bundle_default["pixel_center_offset"]) == pytest.approx(0.5)
    probe_file = out_dir / "umask_probe.bin"
    probe_file.write_bytes(b"x")
    assert (default_path.stat().st_mode & 0o777) == (probe_file.stat().st_mode & 0o777)
    probe_file.unlink()
    default_path.unlink()

    # Atomic failure safety: an exception mid-write preserves existing scene.npz and leaves no temp files.
    orig_bytes = out_path.read_bytes()

    def _fail_savez(*args, **kwargs):
        raise OSError("simulated write failure")

    monkeypatch.setattr(np, "savez_compressed", _fail_savez)
    with pytest.raises(OSError, match="simulated write failure"):
        export_vggt_omega_scene_npz(
            out_path,
            images_nhwc=images_f32,
            valid_masks=valid_masks,
            pose_enc=pose_enc,
            extrinsics=ext,
            intrinsics=intr,
            depth=depth,
            depth_conf=depth_conf,
            pixel_center_offset=pixel_center_offset,
            image_paths=image_paths,
        )
    assert out_path.read_bytes() == orig_bytes
    assert sorted(p.name for p in out_dir.iterdir()) == ["scene.npz", "scene_u8.npz"]

    with pytest.raises(ValueError, match="pixel_center_offset"):
        export_vggt_omega_scene_npz(
            out_path,
            images_nhwc=images_f32,
            valid_masks=valid_masks,
            pose_enc=pose_enc,
            extrinsics=ext,
            intrinsics=intr,
            depth=depth,
            depth_conf=depth_conf,
            pixel_center_offset=float("nan"),
            image_paths=image_paths,
        )

    with pytest.raises(ValueError, match="pixel_center_offset"):
        export_vggt_omega_scene_npz(
            out_path,
            images_nhwc=images_f32,
            valid_masks=valid_masks,
            pose_enc=pose_enc,
            extrinsics=ext,
            intrinsics=intr,
            depth=depth,
            depth_conf=depth_conf,
            pixel_center_offset=True,  # type: ignore[arg-type]
            image_paths=image_paths,
        )
