from __future__ import annotations

import base64
import os
from pathlib import Path
import unittest
from io import BytesIO

import trimesh
from fastapi.testclient import TestClient

import main


@unittest.skipUnless(
    os.getenv("DERMAVISION_DECA_TEST_IMAGE"),
    "Set DERMAVISION_DECA_TEST_IMAGE to a permitted portrait for real DECA inference.",
)
class DecaIntegrationTests(unittest.TestCase):
    def test_api_returns_a_photo_textured_deca_glb(self):
        image_path = Path(os.environ["DERMAVISION_DECA_TEST_IMAGE"]).expanduser()
        self.assertTrue(image_path.is_file(), f"Portrait not found: {image_path}")
        content_type = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".webp": "image/webp",
        }[image_path.suffix.lower()]

        with TestClient(main.app) as client:
            response = client.post(
                "/api/reconstruct-face",
                files={
                    "image": (
                        image_path.name,
                        image_path.read_bytes(),
                        content_type,
                    )
                },
            )

        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertTrue(result["success"])
        self.assertEqual(
            result["texture_source"],
            "uploaded photograph projected into DECA UV coordinates",
        )
        self.assertGreater(result["vertices"], 0)
        self.assertGreater(result["triangles"], 0)
        self.assertEqual(result["texture_resolution"], result["uv_size"])
        glb = base64.b64decode(result["model_glb"], validate=True)
        mesh = trimesh.load(BytesIO(glb), file_type="glb", force="mesh")
        self.assertIsInstance(mesh, trimesh.Trimesh)
        self.assertGreater(len(mesh.vertices), 0)
        self.assertGreater(len(mesh.faces), 0)
        self.assertIsNotNone(mesh.visual.material.baseColorTexture)


if __name__ == "__main__":
    unittest.main()
