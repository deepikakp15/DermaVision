import base64
from io import BytesIO
import json
import json
import os
from pathlib import Path
import struct
import sys
import unittest

import cv2
import numpy as np
import trimesh

from reconstruction import (
    _deca_face_crop,
    _dense_uv_coordinates,
    _ensure_ninja_on_path,
    _encode_uv_projection,
    _legacy_flame_pickle_compat,
    _bake_uv_atlas,
    _photo_projection,
    _photo_face_triangles,
    _photo_visible_faces,
    _has_closed_lip_aperture,
    _compact_surface_mesh,
    _retain_connected_surface_faces,
    _soft_uv_edge_alpha,
    _camera_space_geometry,
    _mesh_diagnostics,
    _runtime_dependency_errors,
    _texture_mesh_glb,
    _uv_face_region_faces,
    _visible_dense_faces,
    UV_TEXTURE_SIZE,
    capability,
    project_skin_maps_to_uv,
)


class ReconstructionHelpersTests(unittest.TestCase):
    def test_closed_lip_landmarks_detect_only_a_negligible_inner_lip_gap(self):
        landmarks = np.zeros((478, 3), dtype=np.float32)
        landmarks[61, :2] = [0.2, 0.5]
        landmarks[291, :2] = [0.8, 0.5]
        landmarks[13, :2] = [0.5, 0.5]
        landmarks[14, :2] = [0.5, 0.508]
        self.assertTrue(_has_closed_lip_aperture(landmarks))

        landmarks[14, 1] = 0.55
        self.assertFalse(_has_closed_lip_aperture(landmarks))
        self.assertFalse(_has_closed_lip_aperture(landmarks[:100]))

    def test_camera_space_geometry_matches_deca_weak_perspective_projection(self):
        vertices = np.array(
            [[0.2, -0.1, 0.4], [-0.3, 0.5, -0.2]],
            dtype=np.float32,
        )
        camera = np.array([1.7, 0.08, -0.04], dtype=np.float32)

        projected = _camera_space_geometry(vertices, camera)

        expected = np.column_stack(
            [
                camera[0] * (vertices[:, 0] + camera[1]),
                camera[0] * (vertices[:, 1] + camera[2]),
                camera[0] * vertices[:, 2],
            ]
        )
        np.testing.assert_allclose(projected, expected)

    def test_photo_surface_contains_only_selected_observed_triangles(self):
        faces = np.array(
            [[0, 1, 2], [3, 4, 5], [6, 7, 8]],
            dtype=np.int64,
        )

        selected = _photo_face_triangles(faces, np.array([1]))

        np.testing.assert_array_equal(selected, [[3, 4, 5]])
        with self.assertRaisesRegex(RuntimeError, "photo-visible"):
            _photo_face_triangles(faces, np.array([], dtype=np.int64))
        with self.assertRaisesRegex(RuntimeError, "photo-visible"):
            _photo_face_triangles(faces, np.array([3]))

    def test_ninja_from_active_environment_is_added_to_path(self):
        environment_bin = str(Path(sys.executable).parent)
        with unittest.mock.patch.dict(os.environ, {"PATH": "/usr/bin"}):
            with unittest.mock.patch("reconstruction.shutil.which", return_value=None):
                with unittest.mock.patch("reconstruction.Path.is_file", return_value=True):
                    with unittest.mock.patch("reconstruction.os.access", return_value=True):
                        _ensure_ninja_on_path()
            self.assertEqual(
                os.environ["PATH"].split(os.pathsep)[0], environment_bin
            )

    def test_ninja_from_another_environment_is_not_used(self):
        environment_bin = str(Path(sys.executable).parent)
        with unittest.mock.patch.dict(os.environ, {"PATH": "/usr/bin"}):
            with unittest.mock.patch(
                "reconstruction.shutil.which", return_value="/usr/bin/ninja"
            ):
                with unittest.mock.patch(
                    "reconstruction.Path.is_file", return_value=True
                ):
                    with unittest.mock.patch(
                        "reconstruction.os.access", return_value=True
                    ):
                        _ensure_ninja_on_path()
            self.assertEqual(
                os.environ["PATH"].split(os.pathsep)[0], environment_bin
            )

    def test_dependency_detection_reports_import_failures_and_ninja_binary(self):
        def fail_deca_dependencies(module_name):
            if module_name in {"yacs", "kornia"}:
                raise ModuleNotFoundError(f"No module named '{module_name}'")
            return object()

        with (
            unittest.mock.patch(
                "reconstruction.import_module", side_effect=fail_deca_dependencies
            ),
            unittest.mock.patch("reconstruction.shutil.which", return_value=None),
            unittest.mock.patch.object(Path, "is_file", return_value=False),
            unittest.mock.patch("reconstruction.os.access", return_value=False),
            unittest.mock.patch("reconstruction.sys.executable", "/wrong/python"),
            unittest.mock.patch(
                "reconstruction.sys.prefix",
                str(Path.home() / ".cache" / "dermavision" / "deca-venv"),
            ),
        ):
            errors = _runtime_dependency_errors()

        self.assertTrue(any("yacs" in error and "/wrong/python" in error for error in errors))
        self.assertTrue(any("kornia" in error and "/wrong/python" in error for error in errors))
        self.assertTrue(any("DECA Ninja executable" in error for error in errors))

    def test_dependency_detection_does_not_probe_anaconda_for_deca_packages(self):
        with (
            unittest.mock.patch(
                "reconstruction.sys.executable", "/opt/anaconda3/bin/python"
            ),
            unittest.mock.patch("reconstruction.sys.prefix", "/opt/anaconda3"),
            unittest.mock.patch("reconstruction.import_module") as import_module,
        ):
            errors = _runtime_dependency_errors()

        self.assertEqual(len(errors), 1)
        self.assertIn("not the configured DECA environment", errors[0])
        self.assertIn("/opt/anaconda3/bin/python", errors[0])
        self.assertIn("dependencies were not checked", errors[0])
        import_module.assert_not_called()

    def test_vscode_api_task_uses_the_dedicated_environment_launcher(self):
        project = Path(__file__).resolve().parents[1]
        tasks = json.loads(
            (project / ".vscode" / "tasks.json").read_text(encoding="utf-8")
        )
        task = next(
            item
            for item in tasks["tasks"]
            if item["label"] == "DermaVision: Start DECA API"
        )

        self.assertEqual(task["command"], "/bin/bash")
        self.assertEqual(
            task["args"][0],
            "${workspaceFolder}/start_deca_api.sh",
        )
        self.assertEqual(task["runOptions"]["instanceLimit"], 1)

    def test_legacy_flame_chumpy_array_can_be_read_without_installing_chumpy(self):
        with unittest.mock.patch(
            "reconstruction.importlib.util.find_spec", return_value=None
        ):
            with _legacy_flame_pickle_compat():
                import chumpy.ch

                value = chumpy.ch.Ch()
                value.__setstate__({"x": np.array([1.0, 2.0], dtype=np.float32)})
                np.testing.assert_array_equal(np.asarray(value), [1.0, 2.0])

        self.assertNotIn("chumpy", sys.modules)
        self.assertNotIn("chumpy.ch", sys.modules)

    def test_deca_crop_and_projection_map_back_to_portrait(self):
        image = np.zeros((320, 320, 3), dtype=np.uint8)
        landmarks = np.zeros((478, 3), dtype=np.float32)
        landmarks[[10, 152, 234, 454], :2] = np.array(
            [[0.5, 0.2], [0.5, 0.8], [0.28, 0.5], [0.72, 0.5]],
            dtype=np.float32,
        )
        _, image_to_crop = _deca_face_crop(image, landmarks)
        crop_to_image = cv2.invertAffineTransform(image_to_crop)
        crop_points = cv2.transform(
            np.array([[[112, 112], [56, 56]]], dtype=np.float32),
            image_to_crop,
        )[0]
        template = {
            "img_size": 256,
            "valid_pixel_3d_faces": np.array([[0, 1, 2]], dtype=np.int64),
            "valid_pixel_b_coords": np.array([[1, 0, 0]], dtype=np.float32),
            "valid_pixel_ids": np.array([0]),
            "x_coords": np.array([2.5], dtype=np.float32),
            "y_coords": np.array([2.5], dtype=np.float32),
        }
        projected = np.array(
            [[-1, -1, 0], [1, -1, 0], [-1, 1, 0]],
            dtype=np.float32,
        )
        photo_xy = _photo_projection(
            projected,
            image_to_crop,
            template,
            image_size=(320, 320),
            crop_size=224,
        )
        expected = cv2.transform(
            np.array([[[0, 0]]], dtype=np.float32), crop_to_image
        )[0, 0] / 319
        np.testing.assert_allclose(photo_xy[0], expected, atol=1e-5)
        self.assertEqual(crop_points.shape, (2, 2))

    def test_uv_face_region_uses_deca_face_and_eye_mask(self):
        uv = np.asarray(
            [
                [0.1, 0.8], [0.2, 0.8], [0.15, 0.7],
                [0.8, 0.8], [0.9, 0.8], [0.85, 0.7],
            ],
            dtype=np.float32,
        )
        faces = np.asarray([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
        mask = np.zeros((4, 4), dtype=np.float32)
        mask[1, 0] = 1

        selected = _uv_face_region_faces(uv, faces, mask)

        np.testing.assert_array_equal(selected, [0])

    def test_uv_face_region_keeps_triangles_inside_enclosed_mask_holes(self):
        uv = np.asarray(
            [[0.5, 0.5], [0.6, 0.5], [0.5, 0.4]],
            dtype=np.float32,
        )
        faces = np.asarray([[0, 1, 2]], dtype=np.int64)
        mask = np.zeros((16, 16), dtype=np.float32)
        mask[2:14, 2:14] = 1.0
        mask[6:10, 6:10] = 0.0

        selected = _uv_face_region_faces(uv, faces, mask)

        np.testing.assert_array_equal(selected, [0])

    def test_dense_uv_coordinates_follow_deca_texture_pixel_layout(self):
        template = {
            "img_size": 256,
            "valid_pixel_ids": np.array([1, 4]),
            "x_coords": np.array([0, 3.5, 1, 1, 8.5], dtype=np.float32),
            "y_coords": np.array([0, 0, 0, 4.5, 0], dtype=np.float32),
        }
        uv = _dense_uv_coordinates(template)
        np.testing.assert_allclose(uv[0], [3.5 / 255, 1.0])
        np.testing.assert_allclose(uv[1], [8.5 / 255, 1.0])

    def test_uv_projection_projects_maps_and_preserves_image_dimensions(self):
        photo_xy = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32)
        uv = np.array([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]], dtype=np.float32)
        faces = np.array([[0, 1, 2]], dtype=np.int64)
        projection = _encode_uv_projection(photo_xy, faces, uv, UV_TEXTURE_SIZE)
        source = np.full((16, 16), 192, dtype=np.uint8)
        success, encoded = cv2.imencode(".png", source)
        self.assertTrue(success)
        result = project_skin_maps_to_uv(
            {"pigmentation": base64.b64encode(encoded).decode("ascii")},
            projection,
            (16, 16),
        )
        decoded = cv2.imdecode(
            np.frombuffer(base64.b64decode(result["pigmentation"]), dtype=np.uint8),
            cv2.IMREAD_GRAYSCALE,
        )
        self.assertEqual(decoded.shape, (UV_TEXTURE_SIZE, UV_TEXTURE_SIZE))
        self.assertGreater(int(decoded.max()), 0)

    def test_uv_texture_bakes_source_rgb_into_high_resolution_atlas(self):
        source = np.zeros((32, 32, 3), dtype=np.uint8)
        source[:, :16] = (224, 148, 126)
        source[:, 16:] = (92, 35, 49)
        photo_xy = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32)
        uv = np.array([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]], dtype=np.float32)
        faces = np.array([[0, 1, 2]], dtype=np.int64)
        initial_texture = np.full((UV_TEXTURE_SIZE, UV_TEXTURE_SIZE, 3), 128, dtype=np.uint8)

        atlas = _bake_uv_atlas(
            source,
            photo_xy,
            faces,
            uv,
            faces,
            np.array([0]),
            UV_TEXTURE_SIZE,
            initial_texture,
        )

        self.assertEqual(atlas.shape, (UV_TEXTURE_SIZE, UV_TEXTURE_SIZE, 3))
        self.assertGreater(int(atlas[:, :, 0].max()), int(atlas[:, :, 0].min()))
        self.assertGreater(int(atlas[:, :, 2].max()), int(atlas[:, :, 2].min()))

    def test_soft_uv_edge_alpha_preserves_interior_and_fades_mesh_boundary(self):
        uv = np.asarray(
            [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]],
            dtype=np.float32,
        )
        faces = np.asarray([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
        alpha = _soft_uv_edge_alpha(uv, faces, 128)

        self.assertEqual(alpha.shape, (128, 128))
        self.assertEqual(int(alpha[0, 0]), 0)
        self.assertGreater(int(alpha[64, 64]), 245)
        self.assertTrue(0 < int(alpha[64, 47]) < 255)

    def test_soft_uv_edge_alpha_does_not_fade_enclosed_uv_holes(self):
        uv = np.asarray(
            [
                [0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9],
                [0.4, 0.4], [0.6, 0.4], [0.6, 0.6], [0.4, 0.6],
            ],
            dtype=np.float32,
        )
        faces = np.asarray(
            [
                [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
            ],
            dtype=np.int64,
        )

        alpha = _soft_uv_edge_alpha(uv, faces, 128, feather_pixels=8)

        self.assertEqual(int(alpha[0, 0]), 0)
        self.assertGreater(int(alpha[64, 64]), 245)

    def test_textured_glb_exports_soft_edge_alpha_as_blended_material(self):
        vertices = np.asarray(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
            dtype=np.float32,
        )
        faces = np.asarray([[0, 1, 2]], dtype=np.int64)
        uv = np.asarray([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]], dtype=np.float32)
        texture = np.full((16, 16, 4), (210, 140, 120, 128), dtype=np.uint8)

        loaded = trimesh.load(
            BytesIO(_texture_mesh_glb(vertices, faces, uv, faces, texture)),
            file_type="glb",
            force="mesh",
        )

        self.assertEqual(loaded.visual.material.alphaMode, "BLEND")
        self.assertEqual(loaded.visual.material.baseColorTexture.mode, "RGBA")

    def test_photo_projection_excludes_faces_outside_portrait_bounds(self):
        photo_xy = np.array(
            [[0.2, 0.2], [0.8, 0.2], [0.2, 0.8], [1.2, 0.5]],
            dtype=np.float32,
        )
        faces = np.array([[0, 1, 2], [0, 1, 3]], dtype=np.int64)

        alpha = np.ones((64, 64), dtype=np.float32)
        depth = np.full((64, 64), 0.25, dtype=np.float32)
        photo_depth = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)
        result = _photo_visible_faces(
            photo_xy,
            photo_depth,
            faces,
            np.array([0, 1]),
            np.array([[63 / 319, 0, 0], [0, 63 / 319, 0]], dtype=np.float32),
            (320, 320),
            alpha,
            depth,
        )

        np.testing.assert_array_equal(result, [0])

    def test_photo_projection_rejects_occluded_overlapping_triangles(self):
        triangle = np.array([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]], dtype=np.float32)
        photo_xy = np.concatenate([triangle, triangle])
        photo_depth = np.array([0.2] * 3 + [0.8] * 3, dtype=np.float32)
        faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
        alpha = np.ones((64, 64), dtype=np.float32)
        depth = np.full((64, 64), 0.2, dtype=np.float32)

        result = _photo_visible_faces(
            photo_xy,
            photo_depth,
            faces,
            np.array([0, 1]),
            np.array([[63 / 63, 0, 0], [0, 63 / 63, 0]], dtype=np.float32),
            (64, 64),
            alpha,
            depth,
        )

        np.testing.assert_array_equal(result, [0])

    def test_photo_projection_keeps_triangles_supported_at_the_face_boundary(self):
        triangle = np.asarray(
            [[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]], dtype=np.float32
        )
        alpha = np.zeros((64, 64), dtype=np.float32)
        alpha[6, 6] = 1.0
        alpha[6, 57] = 1.0
        result = _photo_visible_faces(
            triangle,
            np.full(3, 0.25, dtype=np.float32),
            np.asarray([[0, 1, 2]], dtype=np.int64),
            np.asarray([0], dtype=np.int64),
            np.asarray([[1, 0, 0], [0, 1, 0]], dtype=np.float32),
            (64, 64),
            alpha,
            np.full((64, 64), 0.25, dtype=np.float32),
        )

        np.testing.assert_array_equal(result, [0])

    def test_photo_projection_keeps_visible_reversed_winding_triangles(self):
        triangle = np.asarray(
            [[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]], dtype=np.float32
        )
        photo_xy = triangle.copy()
        faces = np.asarray([[0, 1, 2], [0, 2, 1]], dtype=np.int64)
        alpha = np.ones((64, 64), dtype=np.float32)
        depth = np.full((64, 64), 0.25, dtype=np.float32)

        result = _photo_visible_faces(
            photo_xy,
            np.full(3, 0.25, dtype=np.float32),
            faces,
            np.asarray([0, 1], dtype=np.int64),
            np.asarray([[1, 0, 0], [0, 1, 0]], dtype=np.float32),
            (64, 64),
            alpha,
            depth,
        )

        np.testing.assert_array_equal(result, [0, 1])

    def test_surface_component_filter_removes_only_tiny_disconnected_fragments(self):
        faces = np.asarray(
            [
                [0, 1, 2],
                [2, 1, 3],
                [2, 3, 4],
                [4, 3, 5],
                [6, 7, 8],
                [9, 10, 11],
                [9, 11, 12],
                [9, 12, 13],
                [9, 13, 14],
            ],
            dtype=np.int64,
        )

        retained = _retain_connected_surface_faces(faces)

        np.testing.assert_array_equal(retained, faces[[0, 1, 2, 3, 5, 6, 7, 8]])

    def test_compact_surface_mesh_preserves_photo_and_uv_correspondence(self):
        vertices = np.asarray(
            [[-1, 0, 0], [1, 0, 0], [0, 1, 0], [99, 99, 99]],
            dtype=np.float32,
        )
        photo_xy = np.asarray(
            [[0.1, 0.2], [0.8, 0.2], [0.5, 0.9], [0.4, 0.4]],
            dtype=np.float32,
        )
        uv = np.asarray(
            [[0.2, 0.3], [0.8, 0.3], [0.5, 0.9], [0.0, 0.0]],
            dtype=np.float32,
        )
        faces = np.asarray([[0, 1, 2]], dtype=np.int64)

        compacted = _compact_surface_mesh(vertices, photo_xy, uv, faces)

        np.testing.assert_array_equal(compacted[0], vertices[:3])
        np.testing.assert_array_equal(compacted[1], photo_xy[:3])
        np.testing.assert_array_equal(compacted[2], uv[:3])
        np.testing.assert_array_equal(compacted[3], faces)

    def test_mesh_diagnostics_reject_degenerate_triangles_and_bad_indices(self):
        vertices = np.asarray(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
            dtype=np.float32,
        )
        faces = np.asarray([[0, 1, 2]], dtype=np.int64)
        uv = np.asarray([[0, 0], [1, 0], [0.5, 1]], dtype=np.float32)

        diagnostics = _mesh_diagnostics(vertices, faces, uv, faces)

        self.assertEqual(diagnostics["vertices"], 3)
        self.assertEqual(diagnostics["triangles"], 1)
        self.assertEqual(diagnostics["boundary_edges"], 3)
        self.assertEqual(diagnostics["invalid_indices"], 0)
        with self.assertRaisesRegex(RuntimeError, "invalid_indices=1"):
            _mesh_diagnostics(vertices, np.asarray([[0, 1, 3]]), uv, faces)
        with self.assertRaisesRegex(RuntimeError, "degenerate triangles"):
            _mesh_diagnostics(
                vertices,
                np.asarray([[0, 1, 1]], dtype=np.int64),
                uv,
                np.asarray([[0, 1, 1]], dtype=np.int64),
            )

    def test_textured_glb_round_trips_as_nonempty_triangle_mesh(self):
        vertices = np.array(
            [[-1, -1, 0], [1, -1, 0], [0, 1, 0], [0, 0, 1]],
            dtype=np.float32,
        )
        faces = np.array([[0, 1, 2], [0, 3, 1], [1, 3, 2], [2, 3, 0]])
        uv = np.array([[0, 0], [1, 0], [0.5, 1], [0.5, 0.5]], dtype=np.float32)
        image = np.full((16, 16, 3), (225, 110, 90), dtype=np.uint8)
        glb = _texture_mesh_glb(vertices, faces, uv, faces, image)
        json_length = struct.unpack_from("<I", glb, 12)[0]
        document = json.loads(
            glb[20 : 20 + json_length].decode("utf-8").rstrip(" \0")
        )
        attributes = document["meshes"][0]["primitives"][0]["attributes"]
        self.assertIn("NORMAL", attributes)
        loaded = trimesh.load(BytesIO(glb), file_type="glb", force="mesh")
        if not isinstance(loaded, trimesh.Trimesh):
            self.fail("GLB did not load as a triangle mesh.")
        self.assertEqual(len(loaded.vertices), 4)
        self.assertEqual(len(loaded.faces), 4)
        self.assertTrue(np.isfinite(loaded.vertices).all())
        self.assertIsNotNone(loaded.visual.material.baseColorTexture)

    def test_textured_glb_keeps_uncovered_model_faces(self):
        vertices = np.array(
            [
                [-1, -1, 0], [1, -1, 0], [0, 1, 0],
                [-1, -1, 1], [1, -1, 1], [0, 1, 1],
            ],
            dtype=np.float32,
        )
        faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
        uv = np.array(
            [
                [0, 0], [1, 0], [0.5, 1],
                [0, 0], [1, 0], [0.5, 1],
            ],
            dtype=np.float32,
        )
        texture = np.full((16, 16, 3), (225, 110, 90), dtype=np.uint8)

        glb = _texture_mesh_glb(vertices, faces, uv, faces, texture)
        loaded = trimesh.load(BytesIO(glb), file_type="glb", force="mesh")

        if not isinstance(loaded, trimesh.Trimesh):
            self.fail("GLB did not load as a triangle mesh.")
        self.assertEqual(len(loaded.faces), 2)
        self.assertEqual(len(loaded.vertices), 6)
        self.assertEqual(float(loaded.vertices[:, 2].max()), 1.0)

    def test_textured_glb_preserves_face_to_uv_correspondence_at_seams(self):
        vertices = np.asarray(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
            dtype=np.float32,
        )
        faces = np.asarray([[0, 1, 2], [0, 3, 1]], dtype=np.int64)
        uv = np.asarray(
            [[0.1, 0.2], [0.8, 0.2], [0.5, 0.9], [0.9, 0.8], [0.2, 0.8]],
            dtype=np.float32,
        )
        uv_faces = np.asarray([[0, 1, 2], [4, 3, 1]], dtype=np.int64)
        texture = np.full((16, 16, 3), (225, 110, 90), dtype=np.uint8)

        loaded = trimesh.load(
            BytesIO(_texture_mesh_glb(vertices, faces, uv, uv_faces, texture)),
            file_type="glb",
            force="mesh",
            process=False,
        )

        self.assertIsInstance(loaded, trimesh.Trimesh)
        for source_face, source_uv_face, loaded_face in zip(
            faces, uv_faces, loaded.faces, strict=True
        ):
            np.testing.assert_allclose(loaded.vertices[loaded_face], vertices[source_face])
            np.testing.assert_allclose(loaded.visual.uv[loaded_face], uv[source_uv_face])

    def test_glb_winding_repair_keeps_vertex_uv_correspondence(self):
        vertices = np.asarray(
            [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
            dtype=np.float32,
        )
        faces = np.asarray([[0, 1, 2], [0, 3, 2]], dtype=np.int64)
        uv = np.asarray(
            [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]],
            dtype=np.float32,
        )
        texture = np.full((16, 16, 3), (225, 110, 90), dtype=np.uint8)

        loaded = trimesh.load(
            BytesIO(_texture_mesh_glb(vertices, faces, uv, faces, texture)),
            file_type="glb",
            force="mesh",
            process=False,
        )

        self.assertIsInstance(loaded, trimesh.Trimesh)
        self.assertTrue(loaded.is_winding_consistent)
        for loaded_vertex, loaded_uv in zip(
            loaded.vertices, loaded.visual.uv, strict=True
        ):
            source_index = int(np.flatnonzero(np.all(vertices == loaded_vertex, axis=1))[0])
            np.testing.assert_allclose(loaded_uv, uv[source_index], atol=1e-6)

    def test_visible_face_selection_rejects_degenerate_projection(self):
        vertices = np.zeros((3, 3), dtype=np.float32)
        faces = np.array([[0, 1, 2]], dtype=np.int64)
        with self.assertRaisesRegex(RuntimeError, "no visible"):
            _visible_dense_faces(vertices, faces)

    def test_capability_never_claims_ready_without_pretrained_assets(self):
        missing_model = Path("/missing/authorized-flame-model.pkl")
        with unittest.mock.patch(
            "reconstruction._deca_paths",
            return_value=(Path("/unused"), Path("/unused/data"), {"FLAME model": missing_model}),
        ):
            status = capability()
        self.assertEqual(
            status["method"],
            "Single-view DECA/FLAME parametric facial-surface estimate",
        )
        self.assertFalse(status["available"])
        self.assertIn("DECA reconstruction is unavailable", status["reason"])
        self.assertIn(
            "bash ./start_deca_api.sh --host 127.0.0.1 --port 8000",
            status["reason"],
        )
        self.assertIn(str(missing_model), status["reason"])
        self.assertFalse(status["relative_elevation_visualization"]["available"])
        self.assertIn(
            "separately validated skin-height field",
            status["relative_elevation_visualization"]["reason"],
        )


if __name__ == "__main__":
    unittest.main()
