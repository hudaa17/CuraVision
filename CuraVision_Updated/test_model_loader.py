"""Tests for model-file diagnostics and the Grad-CAM overlay.

These run without TensorFlow. (Loading the real model needs TensorFlow; use
`python model_loader.py --check` on your machine for that.)
Run: python -m unittest test_model_loader.py -v
"""
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

import model_loader as ml
from model_loader import GradCamError, ModelLoadError, inspect_model_file, overlay_heatmap, parse_version

REAL_MODEL = Path(__file__).resolve().parent / "final_model.keras"


def make_keras_zip(path, members=ml.EXPECTED_MEMBERS, keras_version="3.15.1", pad=ml.MIN_PLAUSIBLE_BYTES + 10):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        for name in members:
            if name == "metadata.json":
                z.writestr(name, json.dumps({"keras_version": keras_version, "date_saved": "2026-12-10@06:14:00"}))
            elif name == "model.weights.h5":
                z.writestr(name, b"\0" * pad)
            else:
                z.writestr(name, "{}")
        z.writestr("padding.bin", b"\0" * pad)   # keep the archive above the "too small" threshold


class VersionTests(unittest.TestCase):
    def test_parse_version(self):
        self.assertEqual(parse_version("3.15.1"), (3, 15, 1))
        self.assertEqual(parse_version("2.20.0+cpu"), (2, 20, 0))
        self.assertEqual(parse_version("3.15.1.dev2026"), (3, 15, 1))
        self.assertEqual(parse_version(None), ())
        self.assertGreater(parse_version("3.15.1"), parse_version("3.12.4"))
        self.assertGreater(parse_version("3.10.0"), parse_version("3.9.2"))   # not a string comparison


class InspectFileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def expect(self, path, stage_text):
        with self.assertRaises(ModelLoadError) as ctx:
            inspect_model_file(path)
        self.assertEqual(ctx.exception.stage, "file")
        self.assertIn(stage_text, ctx.exception.message + ctx.exception.hint)
        return ctx.exception

    def test_missing_file(self):
        err = self.expect(self.tmp / "final_model.keras", "not found")
        self.assertIn("same folder", err.hint)

    def test_directory(self):
        self.expect(self.tmp, "folder")

    def test_git_lfs_pointer(self):
        p = self.tmp / "m.keras"
        p.write_bytes(b"version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 7669902\n")
        self.expect(p, "Git-LFS")

    def test_truncated_file(self):
        p = self.tmp / "m.keras"
        p.write_bytes(b"PK\x03\x04 short")
        self.expect(p, "incomplete")

    def test_not_a_zip(self):
        p = self.tmp / "m.keras"
        p.write_bytes(b"\x89HDF\r\n\x1a\n" + b"\0" * (ml.MIN_PLAUSIBLE_BYTES + 5))
        self.expect(p, "not a valid .keras archive")

    def test_missing_members(self):
        p = self.tmp / "m.keras"
        make_keras_zip(p, members=("config.json", "metadata.json"))
        self.expect(p, "model.weights.h5")

    def test_valid_synthetic_archive(self):
        p = self.tmp / "m.keras"
        make_keras_zip(p)
        info = inspect_model_file(p)
        self.assertEqual(info["saved_keras_version"], "3.15.1")

    @unittest.skipUnless(REAL_MODEL.exists(), "final_model.keras not present")
    def test_real_packaged_model_is_a_valid_archive(self):
        info = inspect_model_file(REAL_MODEL)
        self.assertGreater(info["size_bytes"], 1_000_000)
        self.assertIsNotNone(info["saved_keras_version"])


class LoadFailureHintTests(unittest.TestCase):
    def test_newer_saved_version_gets_upgrade_hint(self):
        hint = ml._load_failure_hint(ValueError("Unrecognized keyword arguments: ['x']"), "3.15.1", "3.12.4")
        self.assertIn("pip install", hint)
        self.assertIn("3.15.1", hint)
        self.assertIn("3.12.4", hint)

    def test_same_version_deserialisation_error_points_to_environment(self):
        hint = ml._load_failure_hint(ValueError("Could not locate class 'Foo'"), "3.15.1", "3.15.1")
        self.assertIn("Python 3.11", hint)

    def test_corrupt_weights_hint(self):
        hint = ml._load_failure_hint(OSError("Unable to open file (truncated file)"), "3.15.1", "3.15.1")
        self.assertIn("Copy final_model.keras again", hint)

    def test_unknown_error_still_gives_a_next_step(self):
        self.assertIn("--check", ml._load_failure_hint(RuntimeError("???"), None, None))


class LoadKerasModelTests(unittest.TestCase):
    def test_missing_file_is_reported_before_tensorflow_is_touched(self):
        with self.assertRaises(ModelLoadError) as ctx:
            ml.load_keras_model("/nonexistent/final_model.keras")
        self.assertEqual(ctx.exception.stage, "file")

    @unittest.skipUnless(REAL_MODEL.exists(), "final_model.keras not present")
    def test_missing_tensorflow_gives_install_instructions(self):
        with mock.patch.dict("sys.modules", {"tensorflow": None}):
            with self.assertRaises(ModelLoadError) as ctx:
                ml.load_keras_model(REAL_MODEL)
        self.assertEqual(ctx.exception.stage, "dependencies")
        self.assertIn("requirements.txt", ctx.exception.hint)
        self.assertIn("TensorFlow", ctx.exception.as_text())


class FakeLayer:
    def __init__(self, shape=None, boom=False):
        self._shape = shape
        self._boom = boom

    @property
    def output(self):
        if self._boom:
            raise AttributeError("no output")
        return mock.Mock(shape=self._shape)


class GradCamLayerSelectionTests(unittest.TestCase):
    def test_picks_last_four_dimensional_layer(self):
        model = mock.Mock(layers=[FakeLayer((None, 224, 224, 3)), FakeLayer((None, 7, 7, 1280)), FakeLayer((None, 4))])
        self.assertIs(ml.find_gradcam_layer(model), model.layers[1])

    def test_skips_layers_without_output_info(self):
        model = mock.Mock(layers=[FakeLayer((None, 7, 7, 64)), FakeLayer(boom=True)])
        self.assertIs(ml.find_gradcam_layer(model), model.layers[0])

    def test_no_feature_map_raises(self):
        with self.assertRaises(GradCamError):
            ml.find_gradcam_layer(mock.Mock(layers=[FakeLayer((None, 4))]))


class OverlayTests(unittest.TestCase):
    def test_overlay_has_image_size_and_blends_colours(self):
        base = Image.new("RGB", (224, 224), (128, 128, 128))
        heat = np.zeros((7, 7), dtype=np.float32)
        heat[3, 3] = 1.0
        out = overlay_heatmap(base, heat)
        self.assertEqual(out.size, (224, 224))
        self.assertEqual(out.mode, "RGB")
        centre, corner = out.getpixel((112, 112)), out.getpixel((2, 2))
        self.assertGreater(centre[0], corner[0])    # hot spot is red-ish
        self.assertGreater(corner[2], corner[0])    # background is blue-ish (jet low end)

    def test_overlay_rejects_bad_heatmaps(self):
        base = Image.new("RGB", (32, 32))
        for bad in (np.array([np.nan, 1.0]).reshape(1, 2), np.zeros((0, 0)), np.zeros((2, 2, 2))):
            with self.assertRaises(GradCamError):
                overlay_heatmap(base, bad)

    def test_overlay_uses_matplotlib_colormaps_api(self):
        # matplotlib.cm.get_cmap was removed in 3.9; the helper must not rely on it.
        import matplotlib
        if hasattr(matplotlib, "colormaps"):
            with mock.patch("matplotlib.cm.get_cmap", side_effect=AssertionError("removed API used"), create=True):
                overlay_heatmap(Image.new("RGB", (16, 16)), np.ones((2, 2), dtype=np.float32))


if __name__ == "__main__":
    unittest.main(verbosity=2)
