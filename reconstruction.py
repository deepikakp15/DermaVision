"""Single-photo DECA reconstruction and photo-to-UV texture projection."""

from __future__ import annotations

import base64
from contextlib import contextmanager
from importlib import import_module
import importlib.util
import json
import logging
import os
import shutil
import struct
import sys
import threading
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
import torch
import trimesh
from PIL import Image
from mediapipe.tasks.python import vision
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

PROJECT_DIR = Path(__file__).resolve().parent
LANDMARK_MODEL = PROJECT_DIR / "face_landmarker.task"
UV_TEXTURE_SIZE = 1024
UV_EDGE_FEATHER_PIXELS = 24
DECA_CROP_SCALE = 1.45
PHOTO_DEPTH_TOLERANCE = 0.16
MIN_SURFACE_COMPONENT_TRIANGLES = 4
CLOSED_MOUTH_APERTURE_RATIO = 0.02
UV_PROJECTION_HEADER = struct.Struct("<4sBIII")
DECA_SETUP = (
    "Install the local DECA environment with `python3.13 -m venv "
    "~/.cache/dermavision/deca-venv` and "
    "`~/.cache/dermavision/deca-venv/bin/python -m pip install "
    "-r requirements-deca.txt`. Start the API with "
    "`bash ./start_deca_api.sh --host 127.0.0.1 --port 8000`; the launcher "
    "validates the dedicated runtime and starts the API with its Python. The "
    "API must run in this environment for DECA to be "
    "available. Obtain DECA and FLAME assets only through "
    "their authorized instructions; see README.md. This integration is "
    "local-only and for permitted non-commercial use."
)
logger = logging.getLogger("dermavision.reconstruction")
logger.setLevel(logging.INFO)
_inference_lock = threading.Lock()


def _deca_paths() -> tuple[Path, Path, dict[str, Path]]:
    configured_root = os.environ.get("DERMAVISION_DECA_ROOT")
    root = (
        Path(configured_root).expanduser().resolve()
        if configured_root
        else Path.home() / ".cache" / "dermavision" / "DECA_pt-apple"
    )
    data = Path(
        os.environ.get("DERMAVISION_DECA_DATA", root / "data")
    ).expanduser().resolve()
    flame_model_candidates = (
        data / "FLAME2020" / "generic_model.pkl",
        data / "generic_model.pkl",
    )
    landmark_candidates = (
        data / "FLAME2020" / "landmark_embedding.npy",
        data / "landmark_embedding.npy",
    )
    assets = {
        "DECA inference source": root / "decalib" / "deca.py",
        "pretrained DECA checkpoint": data / "deca_model.tar",
        "FLAME topology": data / "head_template.obj",
        "dense texture template": data / "texture_data_256.npy",
        "fixed displacement map": data / "fixed_displacement_256.npy",
        "FLAME model": next(
            (path for path in flame_model_candidates if path.is_file()),
            flame_model_candidates[0],
        ),
        "FLAME landmark embedding": next(
            (path for path in landmark_candidates if path.is_file()),
            landmark_candidates[0],
        ),
        "UV face mask": data / "uv_face_mask.png",
        "UV face/eye mask": data / "uv_face_eye_mask.png",
        "mean texture": data / "mean_texture.jpg",
    }
    return root, data, assets


def _runtime_dependency_errors() -> list[str]:
    expected_environment = (
        Path.home() / ".cache" / "dermavision" / "deca-venv"
    ).resolve()
    active_environment = Path(sys.prefix).resolve()
    if active_environment != expected_environment:
        return [
            "DECA API process is using "
            f"{sys.executable} ({active_environment}), not the configured DECA "
            f"environment {expected_environment}; DECA dependencies were not "
            "checked in this unrelated Python environment"
        ]

    errors = []
    for module_name in (
        "torch",
        "torchvision",
        "yaml",
        "scipy",
        "skimage",
        "yacs",
        "kornia",
    ):
        try:
            import_module(module_name)
        except Exception as exc:
            errors.append(
                f"Python dependency {module_name} failed in {sys.executable}: "
                f"{type(exc).__name__}: {exc}"
            )

    environment_ninja = expected_environment / "bin" / "ninja"
    if not environment_ninja.is_file() or not os.access(environment_ninja, os.X_OK):
        errors.append(
            f"DECA Ninja executable is missing or not executable: {environment_ninja}"
        )
    return errors


def capability() -> dict[str, Any]:
    """Report whether DECA source, pretrained weights, FLAME, and dependencies are ready."""
    root, data, assets = _deca_paths()
    missing: list[str] = []
    if not LANDMARK_MODEL.is_file():
        missing.append(f"MediaPipe landmark model: {LANDMARK_MODEL}")
    missing.extend(
        f"{name}: {path}" for name, path in assets.items() if not path.is_file()
    )
    missing.extend(_runtime_dependency_errors())

    available = not missing
    return {
        "available": available,
        "method": "Single-view DECA/FLAME parametric facial-surface estimate",
        "device": _configured_device(),
        "python_executable": sys.executable,
        "reason": (
            "DECA and required FLAME assets are configured."
            if available
            else "DECA reconstruction is unavailable: "
            + "; ".join(missing)
            + f". {DECA_SETUP}"
        ),
        "geometry": (
            "DECA estimates FLAME identity, expression, pose, and learned detail "
            "from one photo. The returned mesh is restricted to DECA's UV-defined "
            "face-and-eye region and the photo-visible surface. It is not measured "
            "skin relief; hidden surfaces and physical scale cannot be recovered."
        ),
        "relative_elevation_visualization": {
            "available": False,
            "reason": (
                "DECA's learned displacement contributes to the inferred facial "
                "mesh, but the pipeline does not expose a separately validated "
                "skin-height field or reference surface. Relative elevation is "
                "therefore unavailable and cannot indicate acne depth."
            ),
        },
        "checkpoint": (
            str(assets["pretrained DECA checkpoint"])
            if "pretrained DECA checkpoint" in assets
            else None
        ),
        "model_root": str(root),
        "data_root": str(data),
        "license": (
            "DECA code and pretrained model are restricted to permitted "
            "non-commercial scientific research, education, or artistic use. "
            "Third-party access and commercial use require written permission "
            "or a separate license."
        ),
    }


@lru_cache(maxsize=1)
def _landmarker():
    if not LANDMARK_MODEL.is_file():
        raise RuntimeError(f"Face landmark model is missing: {LANDMARK_MODEL}")
    options = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(LANDMARK_MODEL)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )
    return vision.FaceLandmarker.create_from_options(options)


def detect_face_landmarks(image: Image.Image) -> list[list[float]]:
    """Return normalized MediaPipe x/y/z landmarks for the first detected face."""
    pixels = np.asarray(image.convert("RGB"))
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=pixels)
    result = _landmarker().detect(mp_image)
    if not result.face_landmarks:
        raise ValueError(
            "No face found. Try a clear, front-facing portrait with the full face visible."
        )
    return [
        [float(point.x), float(point.y), float(point.z)]
        for point in result.face_landmarks[0]
    ]


def _configured_device() -> str:
    requested = os.environ.get("DERMAVISION_DECA_DEVICE", "auto").lower()
    if requested not in {"auto", "mps", "cpu"}:
        raise RuntimeError("DERMAVISION_DECA_DEVICE must be 'auto', 'mps', or 'cpu'.")
    if requested == "cpu":
        return "cpu"
    mps_available = torch.backends.mps.is_available()
    if requested == "mps" and not mps_available:
        raise RuntimeError("DECA was configured for MPS, but Apple Metal is unavailable.")
    return "mps" if requested == "mps" or (requested == "auto" and mps_available) else "cpu"


def _ready_deca_configuration() -> tuple[Path, Path, dict[str, Path]]:
    status = capability()
    if not status["available"]:
        raise RuntimeError(status["reason"])
    return _deca_paths()


def _ensure_ninja_on_path() -> None:
    environment_bin = Path(sys.executable).parent
    ninja = environment_bin / "ninja"
    active_ninja = shutil.which("ninja")
    if (
        ninja.is_file()
        and os.access(ninja, os.X_OK)
        and (
            active_ninja is None
            or Path(active_ninja).resolve() != ninja.resolve()
        )
    ):
        os.environ["PATH"] = os.pathsep.join(
            [str(environment_bin), os.environ.get("PATH", "")]
        )


@contextmanager
def _legacy_flame_pickle_compat():
    if importlib.util.find_spec("chumpy") is not None:
        yield
        return

    chumpy_module = ModuleType("chumpy")
    chumpy_module.__path__ = []
    chumpy_ch_module = ModuleType("chumpy.ch")

    class LegacyChumpyArray:
        def __setstate__(self, state: dict[str, Any]) -> None:
            self.__dict__.update(state)

        def __array__(
            self, dtype: np.dtype[Any] | None = None, copy: bool | None = None
        ) -> np.ndarray:
            value = np.asarray(self.x, dtype=dtype)
            return value.copy() if copy else value

    chumpy_ch_module.Ch = LegacyChumpyArray
    chumpy_module.ch = chumpy_ch_module
    previous_chumpy = sys.modules.get("chumpy")
    previous_chumpy_ch = sys.modules.get("chumpy.ch")
    sys.modules["chumpy"] = chumpy_module
    sys.modules["chumpy.ch"] = chumpy_ch_module
    try:
        yield
    finally:
        if previous_chumpy is None:
            sys.modules.pop("chumpy", None)
        else:
            sys.modules["chumpy"] = previous_chumpy
        if previous_chumpy_ch is None:
            sys.modules.pop("chumpy.ch", None)
        else:
            sys.modules["chumpy.ch"] = previous_chumpy_ch


@lru_cache(maxsize=1)
def _deca_runtime() -> Any:
    root, _, assets = _ready_deca_configuration()
    _ensure_ninja_on_path()
    root_string = str(root)
    if root_string not in sys.path:
        sys.path.insert(0, root_string)

    try:
        deca_module = import_module("decalib.deca")
        config_module = import_module("decalib.utils.config")
    except ImportError as exc:
        raise RuntimeError(
            f"Could not import DECA or one of its dependencies ({exc}). {DECA_SETUP}"
        ) from exc

    try:
        config = config_module.get_cfg_defaults()
        config.deca_dir = str(root)
        config.pretrained_modelpath = str(assets["pretrained DECA checkpoint"])
        config.model.topology_path = str(assets["FLAME topology"])
        config.model.dense_template_path = str(assets["dense texture template"])
        config.model.fixed_displacement_path = str(assets["fixed displacement map"])
        config.model.flame_model_path = str(assets["FLAME model"])
        config.model.flame_lmk_embedding_path = str(assets["FLAME landmark embedding"])
        config.model.face_mask_path = str(assets["UV face mask"])
        config.model.face_eye_mask_path = str(assets["UV face/eye mask"])
        config.model.mean_tex_path = str(assets["mean texture"])
        config.model.use_tex = False
        config.model.extract_tex = True
        config.rasterizer_type = "standard"
        with _legacy_flame_pickle_compat():
            model = deca_module.DECA(config=config, device=_configured_device())
        model.eval()
    except Exception as exc:
        raise RuntimeError(
            f"DECA could not load its configured source, checkpoint, or FLAME assets: {exc}. "
            f"{DECA_SETUP}"
        ) from exc
    return model


def _bake_uv_atlas(
    source: np.ndarray,
    photo_xy: np.ndarray,
    faces: np.ndarray,
    uv_coordinates: np.ndarray,
    uv_faces: np.ndarray,
    visible_faces: np.ndarray,
    size: int,
    initial_color: tuple[int, ...] | np.ndarray,
) -> np.ndarray:
    channels = 1 if source.ndim == 2 else source.shape[2]
    shape = (size, size) if channels == 1 else (size, size, channels)
    if isinstance(initial_color, np.ndarray):
        if initial_color.dtype != np.uint8 or initial_color.shape != shape:
            raise ValueError("The initial UV texture has invalid dimensions or type.")
        atlas = initial_color.copy()
    else:
        atlas = np.empty(shape, dtype=np.uint8)
        atlas[...] = initial_color[0] if channels == 1 else initial_color
    source_height, source_width = source.shape[:2]
    source_scale = np.array([source_width - 1, source_height - 1], dtype=np.float32)

    for face_index in visible_faces:
        vertex_indices = faces[face_index]
        source_triangle = photo_xy[vertex_indices] * source_scale
        uv_triangle = uv_coordinates[uv_faces[face_index]]
        atlas_triangle = np.column_stack(
            [uv_triangle[:, 0] * (size - 1), (1.0 - uv_triangle[:, 1]) * (size - 1)]
        )
        x0 = max(0, int(np.floor(atlas_triangle[:, 0].min())))
        y0 = max(0, int(np.floor(atlas_triangle[:, 1].min())))
        x1 = min(size, int(np.ceil(atlas_triangle[:, 0].max())) + 1)
        y1 = min(size, int(np.ceil(atlas_triangle[:, 1].max())) + 1)
        if x1 <= x0 or y1 <= y0:
            continue

        a, b, c = atlas_triangle
        denominator = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(float(denominator)) < 1e-8:
            continue

        grid_x, grid_y = np.meshgrid(
            np.arange(x0, x1, dtype=np.float32),
            np.arange(y0, y1, dtype=np.float32),
        )
        weight_a = (
            (b[1] - c[1]) * (grid_x - c[0])
            + (c[0] - b[0]) * (grid_y - c[1])
        ) / denominator
        weight_b = (
            (c[1] - a[1]) * (grid_x - c[0])
            + (a[0] - c[0]) * (grid_y - c[1])
        ) / denominator
        weight_c = 1.0 - weight_a - weight_b
        inside = (weight_a >= -1e-4) & (weight_b >= -1e-4) & (weight_c >= -1e-4)
        if not np.any(inside):
            continue

        photo_x = (
            weight_a * source_triangle[0, 0]
            + weight_b * source_triangle[1, 0]
            + weight_c * source_triangle[2, 0]
        ).astype(np.float32)
        photo_y = (
            weight_a * source_triangle[0, 1]
            + weight_b * source_triangle[1, 1]
            + weight_c * source_triangle[2, 1]
        ).astype(np.float32)
        sampled = cv2.remap(
            source,
            photo_x,
            photo_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        atlas_roi = atlas[y0:y1, x0:x1]
        atlas_roi[inside] = sampled[inside]

    return atlas


def _soft_uv_edge_alpha(
    uv_coordinates: np.ndarray,
    uv_faces: np.ndarray,
    size: int,
    feather_pixels: int = UV_EDGE_FEATHER_PIXELS,
) -> np.ndarray:
    """Create a narrow, antialiased alpha fade along the exported UV boundary."""
    if feather_pixels < 1 or size < 2:
        raise ValueError("UV edge feather dimensions must be positive.")
    coverage = np.zeros((size, size), dtype=np.uint8)
    for uv_face in uv_faces:
        triangle = uv_coordinates[uv_face]
        polygon = np.column_stack(
            [
                triangle[:, 0] * (size - 1),
                (1.0 - triangle[:, 1]) * (size - 1),
            ]
        )
        cv2.fillConvexPoly(
            coverage,
            np.rint(polygon).astype(np.int32),
            255,
            lineType=cv2.LINE_8,
        )
    padded = cv2.copyMakeBorder(
        coverage, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0
    )
    flooded = padded.copy()
    cv2.floodFill(flooded, None, (0, 0), 255)
    outside = flooded[1:-1, 1:-1]
    coverage = np.maximum(coverage, 255 - outside)
    distance = cv2.distanceTransform(coverage, cv2.DIST_L2, 3)
    fade = np.clip(distance / feather_pixels, 0.0, 1.0)
    alpha = fade * fade * (3.0 - 2.0 * fade)
    return np.rint(alpha * 255.0).astype(np.uint8)


def _texture_mesh_glb(
    vertices: np.ndarray,
    faces: np.ndarray,
    uv_coordinates: np.ndarray,
    uv_faces: np.ndarray,
    texture: np.ndarray,
) -> bytes:
    oriented_faces = np.asarray(faces, dtype=np.int64).copy()
    oriented_uv_faces = np.asarray(uv_faces, dtype=np.int64).copy()
    topology = trimesh.Trimesh(
        vertices=np.asarray(vertices, dtype=np.float32),
        faces=oriented_faces,
        process=False,
    )
    if not topology.is_winding_consistent:
        topology.fix_normals(multibody=True)
        corrected_faces = np.asarray(topology.faces, dtype=np.int64)
        for face_index, (original, corrected) in enumerate(
            zip(oriented_faces, corrected_faces, strict=True)
        ):
            corner_by_vertex = {
                int(vertex_index): corner
                for corner, vertex_index in enumerate(original)
            }
            try:
                permutation = [
                    corner_by_vertex[int(vertex_index)]
                    for vertex_index in corrected
                ]
            except KeyError as exc:
                raise RuntimeError(
                    "Mesh winding repair changed the face's vertex correspondence."
                ) from exc
            oriented_uv_faces[face_index] = oriented_uv_faces[
                face_index, permutation
            ]
        oriented_faces = corrected_faces
    if not topology.is_winding_consistent:
        raise RuntimeError("The reconstructed surface has inconsistent triangle winding.")

    source_normals = np.asarray(topology.vertex_normals, dtype=np.float32)
    used_vertices = np.unique(oriented_faces)
    normal_lengths = np.linalg.norm(source_normals[used_vertices], axis=1)
    if (
        not np.isfinite(source_normals[used_vertices]).all()
        or np.any(normal_lengths <= 1e-8)
    ):
        raise RuntimeError("The reconstructed surface has invalid vertex normals.")

    vertex_by_corner: dict[tuple[int, int], int] = {}
    mesh_vertices: list[np.ndarray] = []
    mesh_normals: list[np.ndarray] = []
    mesh_uvs: list[np.ndarray] = []
    mesh_faces: list[list[int]] = []
    for face, uv_face in zip(oriented_faces, oriented_uv_faces, strict=True):
        output_face: list[int] = []
        for vertex_index, uv_index in zip(face, uv_face, strict=True):
            corner = (int(vertex_index), int(uv_index))
            output_index = vertex_by_corner.get(corner)
            if output_index is None:
                output_index = len(mesh_vertices)
                vertex_by_corner[corner] = output_index
                mesh_vertices.append(vertices[vertex_index])
                mesh_normals.append(source_normals[vertex_index])
                mesh_uvs.append(uv_coordinates[uv_index])
            output_face.append(output_index)
        mesh_faces.append(output_face)

    mesh = trimesh.Trimesh(
        vertices=np.asarray(mesh_vertices, dtype=np.float32),
        faces=np.asarray(mesh_faces, dtype=np.int64),
        vertex_normals=np.asarray(mesh_normals, dtype=np.float32),
        process=False,
    )
    mesh.visual = TextureVisuals(
        uv=np.asarray(mesh_uvs, dtype=np.float32),
        material=PBRMaterial(
            baseColorTexture=Image.fromarray(texture),
            metallicFactor=0.0,
            roughnessFactor=1.0,
            alphaMode="BLEND" if texture.ndim == 3 and texture.shape[2] == 4 else "OPAQUE",
        ),
    )
    glb = mesh.export(file_type="glb")
    if not isinstance(glb, bytes):
        raise RuntimeError("The DECA textured mesh could not be exported as a GLB file.")
    return glb


def _deca_face_crop(
    image: np.ndarray, landmarks: np.ndarray, crop_size: int = 224
) -> tuple[np.ndarray, np.ndarray]:
    height, width = image.shape[:2]
    face_bounds = landmarks[[10, 152, 234, 454], :2] * np.array(
        [width - 1, height - 1], dtype=np.float32
    )
    minimum = face_bounds.min(axis=0)
    maximum = face_bounds.max(axis=0)
    side = max(float(np.ptp(face_bounds[:, 0])), float(np.ptp(face_bounds[:, 1]))) * DECA_CROP_SCALE
    if not np.isfinite(side) or side < 2:
        raise ValueError("No usable face bounds were detected.")
    center = (minimum + maximum) * 0.5
    half_side = side * 0.5
    source = np.array(
        [
            [center[0] - half_side, center[1] - half_side],
            [center[0] - half_side, center[1] + half_side],
            [center[0] + half_side, center[1] - half_side],
        ],
        dtype=np.float32,
    )
    target = np.array(
        [[0, 0], [0, crop_size - 1], [crop_size - 1, 0]],
        dtype=np.float32,
    )
    transform = cv2.getAffineTransform(source, target)
    crop = cv2.warpAffine(
        image,
        transform,
        (crop_size, crop_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return crop, transform


def _has_closed_lip_aperture(landmarks: np.ndarray) -> bool:
    """Return whether MediaPipe's inner-lip gap is negligible relative to mouth width."""
    points = np.asarray(landmarks, dtype=np.float32)
    if points.ndim != 2 or points.shape[0] <= 291 or points.shape[1] < 2:
        return False
    lip_gap = float(np.linalg.norm(points[13, :2] - points[14, :2]))
    mouth_width = float(np.linalg.norm(points[61, :2] - points[291, :2]))
    return (
        np.isfinite(lip_gap)
        and np.isfinite(mouth_width)
        and mouth_width > 1e-6
        and lip_gap / mouth_width <= CLOSED_MOUTH_APERTURE_RATIO
    )


def _dense_uv_coordinates(dense_template: dict[str, Any]) -> np.ndarray:
    image_size = int(dense_template["img_size"])
    valid_pixel_ids = np.asarray(dense_template["valid_pixel_ids"], dtype=np.int64)
    x_coords = np.asarray(dense_template["x_coords"], dtype=np.float32)[valid_pixel_ids]
    y_coords = np.asarray(dense_template["y_coords"], dtype=np.float32)[valid_pixel_ids]
    return np.column_stack(
        [x_coords / (image_size - 1), 1.0 - y_coords / (image_size - 1)]
    ).astype(np.float32)


def _uv_face_region_faces(
    uv_coordinates: np.ndarray,
    faces: np.ndarray,
    uv_face_mask: np.ndarray,
) -> np.ndarray:
    if (
        uv_coordinates.ndim != 2
        or uv_coordinates.shape[1] != 2
        or faces.ndim != 2
        or faces.shape[1] != 3
        or uv_face_mask.ndim != 2
        or not uv_face_mask.size
        or faces.size
        and (
            np.any(faces < 0)
            or np.any(faces >= len(uv_coordinates))
        )
        or not np.isfinite(uv_coordinates).all()
        or np.any(uv_coordinates < -1e-5)
        or np.any(uv_coordinates > 1.00001)
        or not np.isfinite(uv_face_mask).all()
    ):
        raise ValueError("DECA's facial UV region data is invalid.")
    coverage = (uv_face_mask > 0.5).astype(np.uint8) * 255
    padded = cv2.copyMakeBorder(
        coverage, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0
    )
    outside = padded.copy()
    cv2.floodFill(outside, None, (0, 0), 255)
    coverage = np.maximum(coverage, 255 - outside[1:-1, 1:-1])
    height, width = uv_face_mask.shape
    uv_centroids = uv_coordinates[faces].mean(axis=1)
    x = np.rint(uv_centroids[:, 0] * (width - 1)).astype(np.int32)
    y = np.rint((1.0 - uv_centroids[:, 1]) * (height - 1)).astype(np.int32)
    inside = (
        (x >= 0)
        & (x < width)
        & (y >= 0)
        & (y < height)
    )
    selected = np.zeros(len(faces), dtype=bool)
    selected[inside] = coverage[y[inside], x[inside]] > 0
    return np.flatnonzero(selected)


def _photo_projection(
    projected_vertices: np.ndarray,
    image_to_crop: np.ndarray,
    dense_template: dict[str, Any],
    image_size: tuple[int, int],
    crop_size: int,
) -> np.ndarray:
    crop_xy = (projected_vertices[:, :2] + 1.0) * ((crop_size - 1) / 2.0)
    crop_to_image = cv2.invertAffineTransform(image_to_crop)
    image_xy = cv2.transform(crop_xy[None, :, :], crop_to_image)[0]
    width, height = image_size
    normalized = image_xy / np.array([max(width - 1, 1), max(height - 1, 1)], dtype=np.float32)

    valid_faces = np.asarray(dense_template["valid_pixel_3d_faces"], dtype=np.int64)
    barycentric = np.asarray(dense_template["valid_pixel_b_coords"], dtype=np.float32)
    dense_xy = np.einsum("nkj,nk->nj", normalized[valid_faces], barycentric)
    return dense_xy.astype(np.float32)


def _photo_visible_faces(
    photo_xy: np.ndarray,
    photo_depth: np.ndarray,
    faces: np.ndarray,
    candidates: np.ndarray,
    image_to_crop: np.ndarray,
    image_size: tuple[int, int],
    alpha_image: np.ndarray,
    depth_image: np.ndarray,
    depth_tolerance: float = PHOTO_DEPTH_TOLERANCE,
) -> np.ndarray:
    if (
        photo_xy.ndim != 2
        or photo_xy.shape[1] != 2
        or photo_depth.shape != (len(photo_xy),)
        or faces.ndim != 2
        or faces.shape[1] != 3
        or candidates.ndim != 1
        or alpha_image.ndim != 2
        or depth_image.shape != alpha_image.shape
    ):
        raise ValueError("DECA's projected mesh visibility data is invalid.")
    if not len(candidates):
        return candidates

    triangles = faces[candidates]
    triangle_xy = photo_xy[triangles]
    triangle_depth = photo_depth[triangles]
    signed_area = (
        (triangle_xy[:, 1, 0] - triangle_xy[:, 0, 0])
        * (triangle_xy[:, 2, 1] - triangle_xy[:, 0, 1])
        - (triangle_xy[:, 1, 1] - triangle_xy[:, 0, 1])
        * (triangle_xy[:, 2, 0] - triangle_xy[:, 0, 0])
    )
    nondegenerate = np.abs(signed_area) > 1e-10
    if not np.any(nondegenerate):
        return np.empty(0, dtype=np.int64)
    finite = np.isfinite(triangle_xy).all(axis=(1, 2)) & np.isfinite(triangle_depth).all(axis=1)
    covered = (
        (triangle_xy >= 0.0).all(axis=(1, 2))
        & (triangle_xy <= 1.0).all(axis=(1, 2))
    )
    candidate_mask = nondegenerate & finite & covered
    if not np.any(candidate_mask):
        return np.empty(0, dtype=np.int64)

    selected = candidates[candidate_mask]
    samples_xy = np.concatenate(
        [triangle_xy[candidate_mask].mean(axis=1, keepdims=True), triangle_xy[candidate_mask]],
        axis=1,
    )
    samples_depth = np.concatenate(
        [triangle_depth[candidate_mask].mean(axis=1, keepdims=True), triangle_depth[candidate_mask]],
        axis=1,
    )
    width, height = image_size
    image_pixels = samples_xy * np.array(
        [max(width - 1, 1), max(height - 1, 1)], dtype=np.float32
    )
    crop_pixels = cv2.transform(
        image_pixels.reshape(1, -1, 2), image_to_crop
    )[0].reshape(-1, 4, 2)
    y = np.rint(crop_pixels[:, :, 1]).astype(np.int32)
    x = np.rint(crop_pixels[:, :, 0]).astype(np.int32)
    in_view = (
        (x >= 0)
        & (x < alpha_image.shape[1])
        & (y >= 0)
        & (y < alpha_image.shape[0])
    )
    safe_x = np.clip(x, 0, alpha_image.shape[1] - 1)
    safe_y = np.clip(y, 0, alpha_image.shape[0] - 1)
    visible_samples = (
        in_view
        & (alpha_image[safe_y, safe_x] > 0.5)
        & (
            np.abs(depth_image[safe_y, safe_x] - samples_depth)
            <= depth_tolerance
        )
    )
    visible = np.count_nonzero(visible_samples, axis=1) >= 2
    return selected[visible]


def _visible_dense_faces(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    triangles = vertices[faces]
    first_edge = triangles[:, 1, :2] - triangles[:, 0, :2]
    second_edge = triangles[:, 2, :2] - triangles[:, 0, :2]
    signed_area = (
        first_edge[:, 0] * second_edge[:, 1]
        - first_edge[:, 1] * second_edge[:, 0]
    )
    positive = signed_area > 1e-9
    negative = signed_area < -1e-9
    if not np.any(positive) and not np.any(negative):
        raise RuntimeError("DECA returned no visible face surface triangles.")
    return np.flatnonzero(positive if positive.sum() >= negative.sum() else negative)


def _encode_uv_projection(
    photo_xy: np.ndarray,
    faces: np.ndarray,
    uv_coordinates: np.ndarray,
    size: int,
) -> str:
    vertex_count = len(photo_xy)
    face_count = len(faces)
    if vertex_count > np.iinfo(np.uint16).max + 1 or (
        faces.size and int(faces.max()) > np.iinfo(np.uint16).max
    ):
        raise RuntimeError("The dense face mesh is too large for compact UV projection.")
    header = UV_PROJECTION_HEADER.pack(b"DVUV", 1, size, vertex_count, face_count)
    photo_u16 = np.rint(np.clip(photo_xy, 0.0, 1.0) * 65535).astype("<u2")
    uv_u16 = np.rint(np.clip(uv_coordinates, 0.0, 1.0) * 65535).astype("<u2")
    faces_u16 = faces.astype("<u2", copy=False)
    payload = header + photo_u16.tobytes() + uv_u16.tobytes() + faces_u16.tobytes()
    return "dvuv1:" + base64.b64encode(payload).decode("ascii")


def _photo_face_triangles(
    faces: np.ndarray, photo_faces: np.ndarray
) -> np.ndarray:
    selected = np.asarray(photo_faces, dtype=np.int64)
    if (
        faces.ndim != 2
        or faces.shape[1] != 3
        or selected.ndim != 1
        or not len(selected)
        or np.any(selected < 0)
        or np.any(selected >= len(faces))
    ):
        raise RuntimeError("DECA did not produce a valid photo-visible face surface.")
    return faces[selected]


def _retain_connected_surface_faces(
    faces: np.ndarray,
    minimum_triangles: int = MIN_SURFACE_COMPONENT_TRIANGLES,
) -> np.ndarray:
    """Drop only tiny disconnected fragments, preserving full facial and eye islands."""
    if (
        faces.ndim != 2
        or faces.shape[1] != 3
        or faces.dtype.kind not in "iu"
        or minimum_triangles < 1
    ):
        raise ValueError("The selected surface topology is invalid.")
    if not len(faces):
        return faces.copy()

    parents = np.arange(len(faces), dtype=np.int64)

    def find(face_index: int) -> int:
        while parents[face_index] != face_index:
            parents[face_index] = parents[parents[face_index]]
            face_index = int(parents[face_index])
        return face_index

    def union(first: int, second: int) -> None:
        first_root = find(first)
        second_root = find(second)
        if first_root != second_root:
            parents[second_root] = first_root

    edge_owners: dict[tuple[int, int], int] = {}
    for face_index, face in enumerate(faces):
        for first, second in (
            (face[0], face[1]),
            (face[1], face[2]),
            (face[2], face[0]),
        ):
            edge = (min(int(first), int(second)), max(int(first), int(second)))
            owner = edge_owners.setdefault(edge, face_index)
            union(face_index, owner)

    roots = np.fromiter((find(i) for i in range(len(faces))), dtype=np.int64)
    component_sizes = np.bincount(roots)
    return faces[component_sizes[roots] >= minimum_triangles]


def _compact_surface_mesh(
    vertices: np.ndarray,
    photo_xy: np.ndarray,
    uv_coordinates: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Remove unused vertices while keeping photo and UV coordinates in correspondence."""
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or photo_xy.shape != (len(vertices), 2)
        or uv_coordinates.shape != (len(vertices), 2)
        or faces.ndim != 2
        or faces.shape[1] != 3
        or faces.dtype.kind not in "iu"
        or not len(faces)
        or np.any(faces < 0)
        or np.any(faces >= len(vertices))
    ):
        raise ValueError("The selected surface arrays cannot be compacted.")
    used_vertices = np.unique(faces)
    remap = np.full(len(vertices), -1, dtype=np.int64)
    remap[used_vertices] = np.arange(len(used_vertices), dtype=np.int64)
    return (
        vertices[used_vertices],
        photo_xy[used_vertices],
        uv_coordinates[used_vertices],
        remap[faces],
    )


def _camera_space_geometry(vertices: np.ndarray, camera: np.ndarray) -> np.ndarray:
    camera = np.asarray(camera, dtype=np.float32).reshape(-1)
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or camera.shape != (3,)
        or not np.isfinite(vertices).all()
        or not np.isfinite(camera).all()
        or camera[0] <= 0
    ):
        raise RuntimeError("DECA returned invalid camera-space geometry parameters.")
    projected = vertices.astype(np.float32, copy=True)
    projected[:, 0] = camera[0] * (vertices[:, 0] + camera[1])
    projected[:, 1] = camera[0] * (vertices[:, 1] + camera[2])
    projected[:, 2] = camera[0] * vertices[:, 2]
    return projected


def _mesh_diagnostics(
    vertices: np.ndarray,
    faces: np.ndarray,
    uv_coordinates: np.ndarray,
    uv_faces: np.ndarray,
) -> dict[str, Any]:
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or not len(vertices)
        or faces.ndim != 2
        or faces.shape[1] != 3
        or not len(faces)
        or faces.dtype.kind not in "iu"
        or uv_coordinates.ndim != 2
        or uv_coordinates.shape[1] != 2
        or not len(uv_coordinates)
        or uv_faces.shape != faces.shape
        or uv_faces.dtype.kind not in "iu"
    ):
        raise RuntimeError("DECA returned malformed mesh or UV arrays.")

    invalid_indices = int(
        np.count_nonzero((faces < 0) | (faces >= len(vertices)))
    )
    invalid_uv_indices = int(
        np.count_nonzero((uv_faces < 0) | (uv_faces >= len(uv_coordinates)))
    )
    nonfinite_vertices = int(np.count_nonzero(~np.isfinite(vertices)))
    nonfinite_uvs = int(np.count_nonzero(~np.isfinite(uv_coordinates)))
    uv_out_of_range = int(
        np.count_nonzero((uv_coordinates < -1e-5) | (uv_coordinates > 1.00001))
    )
    if invalid_indices or invalid_uv_indices or nonfinite_vertices or nonfinite_uvs or uv_out_of_range:
        raise RuntimeError(
            "DECA mesh validation failed: "
            f"invalid_indices={invalid_indices}, invalid_uv_indices={invalid_uv_indices}, "
            f"nonfinite_vertices={nonfinite_vertices}, nonfinite_uvs={nonfinite_uvs}, "
            f"uv_out_of_range={uv_out_of_range}."
        )

    triangles = vertices[faces]
    cross_products = np.cross(
        triangles[:, 1] - triangles[:, 0],
        triangles[:, 2] - triangles[:, 0],
    )
    areas = np.linalg.norm(cross_products, axis=1) * 0.5
    extent = float(np.ptp(vertices, axis=0).max()) if len(vertices) else 0.0
    area_epsilon = max(extent * extent * 1e-12, 1e-15)
    degenerate_triangles = int(np.count_nonzero(areas <= area_epsilon))
    if degenerate_triangles:
        raise RuntimeError(
            f"DECA mesh validation found {degenerate_triangles} degenerate triangles."
        )

    edges = np.sort(
        np.concatenate(
            [faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]],
            axis=0,
        ),
        axis=1,
    )
    _, edge_counts = np.unique(edges, axis=0, return_counts=True)
    nonmanifold_edges = int(np.count_nonzero(edge_counts > 2))
    if nonmanifold_edges:
        raise RuntimeError(
            f"DECA mesh validation found {nonmanifold_edges} non-manifold edges."
        )
    return {
        "vertices": int(len(vertices)),
        "triangles": int(len(faces)),
        "duplicate_vertices": int(
            len(np.unique(faces))
            - len(np.unique(vertices[np.unique(faces)], axis=0))
        ),
        "degenerate_triangles": degenerate_triangles,
        "boundary_edges": int(np.count_nonzero(edge_counts == 1)),
        "nonmanifold_edges": nonmanifold_edges,
        "invalid_indices": invalid_indices,
        "invalid_uv_indices": invalid_uv_indices,
        "nonfinite_vertices": nonfinite_vertices,
        "nonfinite_uvs": nonfinite_uvs,
        "uv_out_of_range": uv_out_of_range,
        "uv_min": float(uv_coordinates.min()),
        "uv_max": float(uv_coordinates.max()),
    }


def reconstruct_face(
    image: Image.Image, landmark_list: list[list[float]] | None = None
) -> dict[str, Any]:
    """Estimate a photo-visible, UV-defined FLAME facial surface and return a GLB."""
    if landmark_list is None:
        landmark_list = detect_face_landmarks(image)
    points = np.asarray(landmark_list, dtype=np.float32)
    if points.ndim != 2 or points.shape[0] < 468 or points.shape[1] < 2:
        raise ValueError("A complete MediaPipe face landmark set is required.")
    source_rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    crop_rgb, image_to_crop = _deca_face_crop(source_rgb, points)
    try:
        with _inference_lock:
            model = _deca_runtime()
            deca_util = import_module("decalib.utils.util")

            crop_tensor = (
                torch.from_numpy(crop_rgb.copy())
                .permute(2, 0, 1)
                .to(device=model.device, dtype=torch.float32)
                .div_(255.0)
                .unsqueeze(0)
            )
            with torch.inference_mode():
                codedict = model.encode(crop_tensor, use_detail=True)
                if _has_closed_lip_aperture(points):
                    codedict["pose"] = codedict["pose"].clone()
                    codedict["pose"][:, 3:] = 0
                opdict, _ = model.decode(
                    codedict,
                    rendering=True,
                    vis_lmk=False,
                    return_vis=True,
                    use_detail=True,
                )
                coarse_vertices = opdict["verts"][0].detach().cpu().numpy().astype(np.float32)
                coarse_faces = model.render.faces[0].detach().cpu().numpy().astype(np.int64)
                coarse_normals = opdict["normals"][0].detach().cpu().numpy().astype(np.float32)
                displacement = (
                    opdict["displacement_map"][0, 0]
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )
                uv_texture = opdict["uv_texture_gt"][0].detach().cpu().numpy()
                projected_coarse_vertices = (
                    opdict["trans_verts"][0].detach().cpu().numpy().astype(np.float32)
                )
                texture_rgb = np.clip(
                    uv_texture.transpose(1, 2, 0) * 255.0, 0, 255
                ).astype(np.uint8)
                dense_vertices, _, dense_faces = deca_util.upsample_mesh(
                    coarse_vertices,
                    coarse_normals,
                    coarse_faces,
                    displacement,
                    texture_rgb,
                    model.dense_template,
                )
                dense_vertices = np.asarray(dense_vertices, dtype=np.float32)
                dense_faces = np.asarray(dense_faces, dtype=np.int64)
                dense_uv = _dense_uv_coordinates(model.dense_template)
                dense_diagnostics = _mesh_diagnostics(
                    dense_vertices, dense_faces, dense_uv, dense_faces
                )
                camera = codedict["cam"][0].detach().cpu().numpy().astype(np.float32)
                dense_vertices = _camera_space_geometry(dense_vertices, camera)
                dense_template = model.dense_template
                projected_dense_vertices = _photo_projection(
                    projected_coarse_vertices,
                    image_to_crop,
                    dense_template,
                    image.size,
                    model.image_size,
                )
                dense_uv = _dense_uv_coordinates(dense_template)
                projected_depth = projected_coarse_vertices[:, 2]
                depth_range = float(np.ptp(projected_depth))
                if depth_range <= 1e-8:
                    raise RuntimeError("DECA returned a degenerate projected face depth.")
                coarse_depth = (projected_depth.max() - projected_depth) / depth_range
                dense_depth = np.einsum(
                    "nk,nk->n",
                    coarse_depth[np.asarray(dense_template["valid_pixel_3d_faces"], dtype=np.int64)],
                    np.asarray(dense_template["valid_pixel_b_coords"], dtype=np.float32),
                )
                alpha_image = opdict["alpha_images"][0, 0].detach().cpu().numpy()
                depth_image = (
                    model.render.render_depth(opdict["trans_verts"])[0, 0]
                    .detach()
                    .cpu()
                    .numpy()
                )
                uv_face_mask = (
                    model.uv_face_eye_mask[0, 0]
                    .detach()
                    .cpu()
                    .numpy()
                )
                facial_region_faces = _uv_face_region_faces(
                    dense_uv, dense_faces, uv_face_mask
                )
                photo_faces = _photo_visible_faces(
                    projected_dense_vertices,
                    dense_depth,
                    dense_faces,
                    facial_region_faces,
                    image_to_crop,
                    image.size,
                    alpha_image,
                    depth_image,
                )
                if not len(photo_faces):
                    raise RuntimeError(
                        "The portrait did not cover any visible DECA facial-region triangles."
                    )
                photo_surface_faces = _photo_face_triangles(dense_faces, photo_faces)
                candidate_triangle_count = len(photo_surface_faces)
                photo_surface_faces = _retain_connected_surface_faces(
                    photo_surface_faces
                )
                if not len(photo_surface_faces):
                    raise RuntimeError(
                        "DECA produced no connected photo-visible facial surface."
                    )
                if len(photo_surface_faces) != candidate_triangle_count:
                    logger.info(
                        "Removed %d isolated surface triangles from the photo-visible mesh.",
                        candidate_triangle_count - len(photo_surface_faces),
                    )
                (
                    surface_vertices,
                    projected_surface_xy,
                    surface_uv,
                    photo_surface_faces,
                ) = _compact_surface_mesh(
                    dense_vertices,
                    projected_dense_vertices,
                    dense_uv,
                    photo_surface_faces,
                )
                projection = _encode_uv_projection(
                    projected_surface_xy,
                    photo_surface_faces,
                    surface_uv,
                    UV_TEXTURE_SIZE,
                )
                photo_texture = np.zeros(
                    (UV_TEXTURE_SIZE, UV_TEXTURE_SIZE, 3), dtype=np.uint8
                )
                texture_rgb = _bake_uv_atlas(
                    source_rgb,
                    projected_surface_xy,
                    photo_surface_faces,
                    surface_uv,
                    photo_surface_faces,
                    np.arange(len(photo_surface_faces), dtype=np.int64),
                    UV_TEXTURE_SIZE,
                    photo_texture,
                )
                edge_alpha = _soft_uv_edge_alpha(
                    surface_uv,
                    photo_surface_faces,
                    UV_TEXTURE_SIZE,
                )
                texture_rgba = np.dstack([texture_rgb, edge_alpha])
                exported_diagnostics = _mesh_diagnostics(
                    surface_vertices,
                    photo_surface_faces,
                    surface_uv,
                    photo_surface_faces,
                )
                logger.info(
                    "DECA mesh diagnostics: full_vertices=%d full_triangles=%d "
                    "vertices=%d triangles=%d duplicate_vertices=%d "
                    "degenerate_triangles=%d boundary_edges=%d nonmanifold_edges=%d "
                    "uv_range=[%.5f, %.5f] "
                    "invalid_indices=%d invalid_uv_indices=%d nonfinite_vertices=%d "
                    "nonfinite_uvs=%d uv_out_of_range=%d texture=%dx%d",
                    dense_diagnostics["vertices"],
                    dense_diagnostics["triangles"],
                    exported_diagnostics["vertices"],
                    exported_diagnostics["triangles"],
                    exported_diagnostics["duplicate_vertices"],
                    exported_diagnostics["degenerate_triangles"],
                    exported_diagnostics["boundary_edges"],
                    exported_diagnostics["nonmanifold_edges"],
                    exported_diagnostics["uv_min"],
                    exported_diagnostics["uv_max"],
                    exported_diagnostics["invalid_indices"],
                    exported_diagnostics["invalid_uv_indices"],
                    exported_diagnostics["nonfinite_vertices"],
                    exported_diagnostics["nonfinite_uvs"],
                    exported_diagnostics["uv_out_of_range"],
                    UV_TEXTURE_SIZE,
                    UV_TEXTURE_SIZE,
                )
                glb = _texture_mesh_glb(
                    surface_vertices,
                    photo_surface_faces,
                    surface_uv,
                    photo_surface_faces,
                    texture_rgba,
                )
                result = {
                    "success": True,
                    "method": "Photo-visible face-and-eye surface from single-view DECA/FLAME geometry",
                    "model_glb": base64.b64encode(glb).decode("ascii"),
                    "vertices": int(len(surface_vertices)),
                    "triangles": int(len(photo_surface_faces)),
                    "uv_size": UV_TEXTURE_SIZE,
                    "texture_resolution": UV_TEXTURE_SIZE,
                    "inference_resolution": int(model.image_size),
                    "mesh_diagnostics": exported_diagnostics,
                    "projection": projection,
                    "device": model.device,
                    "geometry_kind": "single_view_parametric_estimate",
                    "surface_scope": "photo-visible DECA UV face-and-eye region",
                    "texture_source": "uploaded photograph projected into DECA UV coordinates",
                    "relative_elevation_visualization": {
                        "available": False,
                        "reason": (
                            "DECA's learned displacement contributes to inferred "
                            "facial shape; no separately validated skin-height field "
                            "or reference surface is returned."
                        ),
                    },
                    "limitations": [
                        "Geometry is inferred by DECA/FLAME from one image; it is not measured skin topography, physical depth, or calibrated scale.",
                        "Only photo-visible triangles inside DECA's UV-defined face-and-eye region are exported. Hidden anatomy, ears, neck, hair, and shoulders are excluded.",
                        "The mesh texture contains projected input-photo pixels only; black atlas regions are unused UV space, not observed skin.",
                        "The separate trained acne detector may return projected boxes. Other feature overlays are experimental image-cue candidates, not validated detections or lesion segmentations.",
                    ],
                }
                del (
                    crop_tensor,
                    codedict,
                    opdict,
                    coarse_vertices,
                    coarse_faces,
                    coarse_normals,
                    displacement,
                    uv_texture,
                    projected_coarse_vertices,
                    dense_vertices,
                    dense_faces,
                    photo_surface_faces,
                    dense_uv,
                    dense_template,
                    texture_rgb,
                )
                if model.device == "mps":
                    torch.mps.empty_cache()
    except Exception as exc:
        logger.exception("DECA single-image reconstruction failed")
        try:
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except (AttributeError, RuntimeError):
            logger.debug("Could not release cached MPS allocations.", exc_info=True)
        raise RuntimeError(f"DECA could not reconstruct this portrait: {exc}") from exc
    return result


def project_skin_maps_to_uv(
    encoded_maps: dict[str, str],
    projection: dict[str, Any] | str,
    image_size: tuple[int, int],
) -> dict[str, str]:
    """Project native-photo grayscale appearance maps into the DECA UV atlas."""
    try:
        if isinstance(projection, str) and projection.startswith("dvuv1:"):
            packed = base64.b64decode(projection[6:], validate=True)
            if len(packed) < UV_PROJECTION_HEADER.size:
                raise ValueError("Packed projection header is truncated.")
            magic, version, size, vertex_count, face_count = UV_PROJECTION_HEADER.unpack_from(packed)
            if magic != b"DVUV" or version != 1:
                raise ValueError("Packed projection format is unsupported.")
            expected_size = (
                UV_PROJECTION_HEADER.size
                + vertex_count * 4
                + vertex_count * 4
                + face_count * 6
            )
            if len(packed) != expected_size:
                raise ValueError("Packed projection size does not match its header.")
            offset = UV_PROJECTION_HEADER.size
            photo_xy = (
                np.frombuffer(packed, dtype="<u2", count=vertex_count * 2, offset=offset)
                .reshape(vertex_count, 2)
                .astype(np.float32)
                / 65535.0
            )
            offset += vertex_count * 4
            uv_coordinates = (
                np.frombuffer(packed, dtype="<u2", count=vertex_count * 2, offset=offset)
                .reshape(vertex_count, 2)
                .astype(np.float32)
                / 65535.0
            )
            offset += vertex_count * 4
            faces = np.frombuffer(
                packed, dtype="<u2", count=face_count * 3, offset=offset
            ).reshape(face_count, 3).astype(np.int64)
            uv_faces = faces
            visible_faces = np.arange(face_count, dtype=np.int64)
        else:
            projection_data = (
                json.loads(projection) if isinstance(projection, str) else projection
            )
            if not isinstance(projection_data, dict):
                raise ValueError("Projection JSON must be an object.")
            photo_xy = np.asarray(projection_data["photo_xy"], dtype=np.float32)
            faces = np.asarray(projection_data["faces"], dtype=np.int64)
            uv_coordinates = np.asarray(
                projection_data["uv_coordinates"], dtype=np.float32
            )
            uv_faces = np.asarray(
                projection_data.get("uv_faces", projection_data["faces"]),
                dtype=np.int64,
            )
            visible_faces = np.asarray(
                projection_data.get("visible_faces", np.arange(len(faces))),
                dtype=np.int64,
            )
            size = int(projection_data["uv_size"])
    except (KeyError, TypeError, ValueError, struct.error) as exc:
        raise ValueError("The face UV projection data is incomplete.") from exc

    if (
        size != UV_TEXTURE_SIZE
        or photo_xy.ndim != 2
        or photo_xy.shape[1] != 2
        or faces.ndim != 2
        or faces.shape[1] != 3
        or uv_faces.shape != faces.shape
        or uv_coordinates.ndim != 2
        or uv_coordinates.shape[1] != 2
        or visible_faces.ndim != 1
        or not np.isfinite(photo_xy).all()
        or not np.isfinite(uv_coordinates).all()
        or np.any(faces < 0)
        or np.any(faces >= len(photo_xy))
        or np.any(uv_faces < 0)
        or np.any(uv_faces >= len(uv_coordinates))
        or np.any(visible_faces < 0)
        or np.any(visible_faces >= len(faces))
    ):
        raise ValueError("The face UV projection data has invalid dimensions or indices.")

    expected_width, expected_height = image_size
    output: dict[str, str] = {}
    for name, encoded in encoded_maps.items():
        binary = base64.b64decode(encoded, validate=True)
        decoded = cv2.imdecode(np.frombuffer(binary, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if decoded is None:
            raise ValueError(f"The {name} appearance map could not be decoded.")
        source = cv2.resize(
            decoded,
            (expected_width, expected_height),
            interpolation=cv2.INTER_LINEAR,
        )
        atlas = _bake_uv_atlas(
            source,
            photo_xy,
            faces,
            uv_coordinates,
            uv_faces,
            visible_faces,
            size,
            (0,),
        )
        success, png = cv2.imencode(".png", atlas, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        if not success:
            raise RuntimeError(f"Could not encode the {name} UV appearance map.")
        output[name] = base64.b64encode(png).decode("ascii")
    return output
