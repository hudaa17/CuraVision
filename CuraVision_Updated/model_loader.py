"""Keras model loading with actionable diagnostics, and Grad-CAM helpers.

Nothing here imports TensorFlow/Keras at module level, so the file inspection and
the image-overlay helpers work (and are unit-tested) without TensorFlow installed.

Diagnostics:  python model_loader.py --check [path/to/model.keras]
"""
from __future__ import annotations

import json
import re
import sys
import traceback
import zipfile
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

EXPECTED_MEMBERS = ("config.json", "metadata.json", "model.weights.h5")
EXPECTED_INPUT_HW = (224, 224)
EXPECTED_CLASSES = 4
MIN_PLAUSIBLE_BYTES = 100_000   # a real trained model is MBs; Git-LFS pointers / partial downloads are tiny

INSTALL_HINT = (
    "Use a Python 3.11 virtual environment and run: "
    "python -m pip install -r requirements.txt --default-timeout=600 --retries=15"
)


class ModelLoadError(Exception):
    """Model could not be loaded. Carries the stage, a readable message and a fix."""

    def __init__(self, stage: str, message: str, hint: str = "", details: str = ""):
        super().__init__(message)
        self.stage = stage
        self.message = message
        self.hint = hint
        self.details = details

    def as_dict(self) -> Dict[str, str]:
        return {"stage": self.stage, "message": self.message, "hint": self.hint, "details": self.details}

    def as_text(self) -> str:
        parts = [f"[{self.stage}] {self.message}"]
        if self.hint:
            parts.append(f"How to fix: {self.hint}")
        if self.details:
            parts.append(f"Details:\n{self.details}")
        return "\n\n".join(parts)


class GradCamError(Exception):
    """Grad-CAM could not be produced. The app reports this instead of showing a fake heatmap."""


class GradCamEmptyError(GradCamError):
    """The computation worked but there was no positive evidence for the class (flat heatmap)."""


def parse_version(text: Optional[str]) -> Tuple[int, ...]:
    """'3.15.1' -> (3, 15, 1); tolerant of suffixes such as '2.20.0+cpu' or '3.15.1.dev2026'."""
    if not text:
        return ()
    nums = []
    for piece in str(text).split("."):
        m = re.match(r"\d+", piece)
        if not m:
            break
        nums.append(int(m.group()))
    return tuple(nums)


# ─────────────────────────────────────────────────────────────
# File inspection (no TensorFlow needed)
# ─────────────────────────────────────────────────────────────
def inspect_model_file(path) -> Dict[str, Any]:
    """Validate the .keras archive and read which Keras version saved it. Raises ModelLoadError."""
    path = Path(path)
    if not path.exists():
        raise ModelLoadError("file", f"Model file not found: {path}",
                             f"Put '{path.name}' in the same folder as Cura_Vision_App.py "
                             "(re-extract the ZIP if it is missing).")
    if not path.is_file():
        raise ModelLoadError("file", f"{path} is a folder, not a model file.")
    size = path.stat().st_size
    head = path.read_bytes()[:200] if size < MIN_PLAUSIBLE_BYTES else b""
    if head.startswith(b"version https://git-lfs"):
        raise ModelLoadError("file", f"{path.name} is a Git-LFS pointer, not the real model.",
                             "Run 'git lfs pull', or copy the real final_model.keras from the original ZIP.")
    if size < MIN_PLAUSIBLE_BYTES:
        raise ModelLoadError("file", f"{path.name} is only {size} bytes, so it is incomplete.",
                             "Copy the file again from the original ZIP (the download was probably cut short).")
    if not zipfile.is_zipfile(path):
        raise ModelLoadError("file", f"{path.name} is not a valid .keras archive (it is not a ZIP file).",
                             "The file is corrupt or is an old .h5 model renamed to .keras. Copy it again from the original ZIP.")
    try:
        with zipfile.ZipFile(path) as archive:
            names = set(archive.namelist())
            missing = [m for m in EXPECTED_MEMBERS if m not in names]
            if missing:
                raise ModelLoadError("file", f"{path.name} is missing parts: {', '.join(missing)}.",
                                     "The archive is damaged. Copy the file again from the original ZIP.")
            bad_member = archive.testzip()
            if bad_member:
                raise ModelLoadError("file", f"{path.name} is corrupt (bad data in '{bad_member}').",
                                     "Copy the file again from the original ZIP.")
            metadata = json.loads(archive.read("metadata.json").decode("utf-8"))
    except ModelLoadError:
        raise
    except Exception as exc:
        raise ModelLoadError("file", f"{path.name} could not be read as a .keras archive.",
                             "Copy the file again from the original ZIP.", f"{type(exc).__name__}: {exc}")
    return {
        "path": str(path),
        "size_bytes": size,
        "saved_keras_version": metadata.get("keras_version"),
        "date_saved": metadata.get("date_saved"),
    }


def _load_failure_hint(exc: BaseException, saved: Optional[str], installed: Optional[str]) -> str:
    text = f"{type(exc).__name__}: {exc}".lower()
    newer_file = bool(saved and installed and parse_version(saved) > parse_version(installed))
    if newer_file:
        return (f"The model was saved with Keras {saved} but Keras {installed} is installed. "
                f"Upgrade it: python -m pip install \"keras>={saved}\" (requirements.txt already asks for this).")
    if any(k in text for k in ("unrecognized keyword", "could not locate class", "unknown layer", "deserializ",
                               "got an unexpected keyword", "layer 'functional'", "shape mismatch")):
        return ("The installed Keras/TensorFlow versions do not match the ones that saved this model"
                + (f" (saved with Keras {saved}, installed {installed})" if saved else "")
                + ". " + INSTALL_HINT)
    if any(k in text for k in ("unable to open", "truncated", "corrupt", "bad magic", "not a zip", "h5")):
        return "The weights file looks damaged. Copy final_model.keras again from the original ZIP."
    if "memory" in text or "resource exhausted" in text or "oom" in text:
        return "Not enough memory. Close other programs and restart the app."
    return "Run 'python model_loader.py --check' for step-by-step diagnostics. " + INSTALL_HINT


# ─────────────────────────────────────────────────────────────
# Loading
# ─────────────────────────────────────────────────────────────
def load_keras_model(path):
    """Load and sanity-check the Keras model. Raises ModelLoadError with a specific cause."""
    info = inspect_model_file(path)
    saved = info.get("saved_keras_version")

    try:
        import tensorflow as tf  # noqa: F401
    except Exception as exc:
        raise ModelLoadError("dependencies", "TensorFlow could not be imported.", INSTALL_HINT,
                             f"{type(exc).__name__}: {exc}")
    try:
        import keras
    except Exception as exc:
        raise ModelLoadError("dependencies", "Keras could not be imported.", INSTALL_HINT,
                             f"{type(exc).__name__}: {exc}")
    installed = getattr(keras, "__version__", None)

    model = None
    try:
        # Prefer safe deserialisation; the packaged model has no Lambda/custom layers.
        model = keras.models.load_model(str(path), compile=False)
    except Exception as first:
        message = str(first).lower()
        if "safe_mode" in message or "lambda" in message:
            try:
                model = keras.models.load_model(str(path), compile=False, safe_mode=False)
            except Exception as second:
                first = second
        if model is None:
            raise ModelLoadError(
                "model_load",
                f"Keras could not load {Path(path).name} (saved with Keras {saved}, installed Keras {installed}).",
                _load_failure_hint(first, saved, installed),
                "".join(traceback.format_exception_only(type(first), first)).strip(),
            )

    _sanity_check(model)
    return model


def _sanity_check(model) -> None:
    try:
        in_shape = tuple(model.input_shape)
        out_shape = tuple(model.output_shape)
    except Exception:
        in_shape = out_shape = None
    if in_shape and len(in_shape) == 4 and tuple(in_shape[1:3]) != EXPECTED_INPUT_HW:
        raise ModelLoadError("model_check", f"Model expects {in_shape[1]}×{in_shape[2]} input, but the app sends "
                                            f"{EXPECTED_INPUT_HW[0]}×{EXPECTED_INPUT_HW[1]}.",
                             "Use the matching final_model.keras, or change IMG_SIZE in Cura_Vision_App.py.")
    if out_shape and out_shape[-1] != EXPECTED_CLASSES:
        raise ModelLoadError("model_check", f"Model has {out_shape[-1]} outputs, but Cura Vision needs {EXPECTED_CLASSES} (Grade 1–4).",
                             "Use the 4-class severity model.")
    try:
        probe = np.zeros((1, EXPECTED_INPUT_HW[0], EXPECTED_INPUT_HW[1], 3), dtype=np.float32)
        out = np.asarray(model.predict(probe, verbose=0))
    except Exception as exc:
        raise ModelLoadError("model_check", "The model loaded but failed a test prediction.",
                             "Reinstall the packages from requirements.txt in a fresh Python 3.11 environment.",
                             f"{type(exc).__name__}: {exc}")
    if not np.isfinite(out).all():
        raise ModelLoadError("model_check", "The test prediction contained NaN/Inf values.",
                             "The model file or the Keras/TensorFlow install is inconsistent. " + INSTALL_HINT)
    if out.shape != (1, EXPECTED_CLASSES):
        raise ModelLoadError("model_check", f"The test prediction had shape {out.shape}; expected (1, {EXPECTED_CLASSES}).",
                             "Use the 4-class severity model. " + INSTALL_HINT)


# ─────────────────────────────────────────────────────────────
# Grad-CAM
# ─────────────────────────────────────────────────────────────
def _output_rank(layer) -> Optional[int]:
    for getter in (lambda: len(layer.output.shape), lambda: len(layer.output_shape)):
        try:
            return getter()
        except Exception:
            continue
    return None


def find_gradcam_layer(model):
    """Last layer whose output is a 4-D feature map (batch, h, w, channels).

    For this project that is the nested 'feature_extractor' (MobileNetV2 backbone) block.
    """
    for layer in reversed(model.layers):
        if _output_rank(layer) == 4:
            return layer
    raise GradCamError("No layer with a 4-D feature-map output was found in the model.")


def compute_gradcam_heatmap(model, x: np.ndarray, class_index: int) -> np.ndarray:
    """Return a float32 heatmap in [0, 1] (feature-map resolution). Raises GradCamError on failure.

    Two strategies are tried: (A) a gradient model built from the layer's graph tensor, and
    (B) re-running the layers one by one, which also works when the backbone is a nested model.
    """
    import tensorflow as tf
    import keras

    layer = find_gradcam_layer(model)
    errors = []

    def _finish(conv_out, grads) -> np.ndarray:
        if grads is None:
            raise GradCamError("TensorFlow returned no gradients for the selected layer.")
        pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
        heat = tf.reduce_sum(conv_out[0] * pooled, axis=-1)
        heat = tf.maximum(heat, 0).numpy().astype(np.float32)
        peak = float(heat.max()) if heat.size else 0.0
        if not np.isfinite(heat).all() or peak <= 1e-8:
            raise GradCamEmptyError("Grad-CAM was empty (no positive evidence for the predicted class).")
        return heat / peak

    # A: graph-based gradient model
    try:
        grad_model = keras.Model(model.inputs, [layer.output, model.output])
        with tf.GradientTape() as tape:
            conv_out, preds = grad_model(x, training=False)
            loss = preds[:, class_index]
        return _finish(conv_out, tape.gradient(loss, conv_out))
    except GradCamEmptyError:
        raise
    except Exception as exc:
        errors.append(f"graph method: {type(exc).__name__}: {exc}")

    # B: sequential re-run of the layers
    try:
        layers = [l for l in model.layers if not isinstance(l, keras.layers.InputLayer)]
        split = layers.index(layer)
        with tf.GradientTape() as tape:
            h = tf.convert_to_tensor(x)
            for l in layers[: split + 1]:
                h = l(h, training=False) if _accepts_training(l) else l(h)
            conv_out = h
            for l in layers[split + 1:]:
                h = l(h, training=False) if _accepts_training(l) else l(h)
            loss = h[:, class_index]
        return _finish(conv_out, tape.gradient(loss, conv_out))
    except GradCamEmptyError:
        raise
    except Exception as exc:
        errors.append(f"layer-by-layer method: {type(exc).__name__}: {exc}")

    raise GradCamError("Grad-CAM could not be computed.\n" + "\n".join(errors))


def _accepts_training(layer) -> bool:
    try:
        import inspect
        return "training" in inspect.signature(layer.call).parameters
    except Exception:
        return False


def _jet(values: np.ndarray) -> np.ndarray:
    import matplotlib
    try:
        cmap = matplotlib.colormaps["jet"]        # matplotlib >= 3.5
    except Exception:
        import matplotlib.cm as cm
        cmap = cm.get_cmap("jet")                 # older releases (removed in 3.9)
    return cmap(values)[:, :, :3]


def overlay_heatmap(image, heatmap: np.ndarray, alpha: float = 0.45):
    """Blend a [0, 1] heatmap over an RGB PIL image and return a new PIL image."""
    from PIL import Image

    base = image.convert("RGB")
    heat = np.clip(np.asarray(heatmap, dtype=np.float32), 0.0, 1.0)
    if heat.ndim != 2 or heat.size == 0 or not np.isfinite(heat).all():
        raise GradCamError("Heatmap must be a finite 2-D array.")
    heat_img = Image.fromarray((heat * 255).astype(np.uint8)).resize(base.size, Image.BILINEAR)
    colored = (_jet(np.asarray(heat_img, dtype=np.float32) / 255.0) * 255).astype(np.uint8)
    blended = (1 - alpha) * np.asarray(base, dtype=np.float32) + alpha * colored
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))


# ─────────────────────────────────────────────────────────────
# Command-line diagnostics
# ─────────────────────────────────────────────────────────────
def _run_check(path: Path) -> int:
    print(f"Python      : {sys.version.split()[0]}")
    try:
        info = inspect_model_file(path)
        print(f"Model file  : OK  {info['size_bytes'] / 1e6:.1f} MB, saved with Keras {info['saved_keras_version']} on {info['date_saved']}")
    except ModelLoadError as err:
        print(err.as_text())
        return 1
    try:
        import tensorflow as tf
        import keras
        print(f"tensorflow  : {tf.__version__}")
        print(f"keras       : {keras.__version__}")
        print(f"numpy       : {np.__version__}")
    except Exception as exc:
        print(f"FAIL [dependencies] {type(exc).__name__}: {exc}\nHow to fix: {INSTALL_HINT}")
        return 1
    try:
        model = load_keras_model(path)
        print("Model load  : OK (loaded and test prediction passed)")
    except ModelLoadError as err:
        print(err.as_text())
        return 1
    try:
        x = np.random.default_rng(0).uniform(-1, 1, (1, 224, 224, 3)).astype(np.float32)
        heat = compute_gradcam_heatmap(model, x, int(np.argmax(model.predict(x, verbose=0)[0])))
        print(f"Grad-CAM    : OK  heatmap {heat.shape}")
    except GradCamEmptyError:
        print("Grad-CAM    : OK  (gradients computed; map was flat for this synthetic test image)")
    except Exception as exc:
        print(f"Grad-CAM    : FAIL {exc}")
        return 1
    return 0


if __name__ == "__main__":
    target = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent / "final_model.keras"
    if len(sys.argv) > 1 and sys.argv[1] == "--check":
        raise SystemExit(_run_check(target))
    print("Usage: python model_loader.py --check [path/to/model.keras]")
