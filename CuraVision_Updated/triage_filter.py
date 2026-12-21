"""Experimental zero-shot first-stage screening for Cura Vision.

This is a research/demo filter, not a clinically validated DFU detector.
It uses OpenAI CLIP ViT-B/32 embeddings and conservative abstention rules.

Design rules
------------
* Fail closed: anything that goes wrong (missing packages, failed download,
  bad image, NaN output) returns REVIEW, never ACCEPT_DFU.
* Every failure is tagged with a *stage* and a human-readable *hint* so the
  app can tell the user what to fix instead of showing a bare traceback.
* The accept/reject/review rule (`decide_with_reason`) is pure Python so it
  can be unit-tested without PyTorch or Transformers.

Diagnostics:  python triage_filter.py --check [--image path/to/image.jpg]
Offline use:  set CURA_CLIP_PATH to a local folder that holds the CLIP files.
"""
from __future__ import annotations

import math
import os
import sys
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("USE_TF", "0")  # CLIP runs on PyTorch only; avoids a second TensorFlow load

MODEL_ID = "openai/clip-vit-base-patch32"
LOCAL_MODEL_ENV = "CURA_CLIP_PATH"

# CLIP's text transformer has a fixed context of 77 tokens (positional embeddings).
CLIP_CONTEXT_LENGTH = 77
CLIP_IMAGE_SIZE = 224
MIN_IMAGE_SIDE = 32          # smaller images carry no usable information
MAX_IMAGE_SIDE = 2048        # larger images are downscaled before CLIP resizing
PAD_TO_SQUARE = True         # keep the whole photo instead of centre-cropping the edges away
PAD_COLOUR = (122, 116, 104)  # approx. CLIP mean colour, so padding is "neutral" after normalisation

# Initial screening thresholds only. Calibrate these with representative local images.
MIN_SIMILARITY = 0.25
MIN_MARGIN = 0.025

LABELS = ("dfu_suspected", "healthy_foot", "not_foot")

PROMPTS = {
    "dfu_suspected": [
        "a clinical photograph of a diabetic foot ulcer on a human foot",
        "a close-up medical photograph of an open ulcer wound on the foot",
        "a clinical image showing a diabetic foot with an ulcer wound",
        "a medical photograph of an ulcerated human foot, with a visible wound",
    ],
    "healthy_foot": [
        "a clinical photograph of a healthy human foot with intact skin and no ulcer",
        "a close-up photograph of the sole of a healthy foot without any wound",
        "a medical photograph of a normal healthy foot without an ulcer",
        "a photograph of a person's foot with normal intact skin",
    ],
    "not_foot": [
        "a photograph of something other than a human foot, such as an animal, car, food, flower, building or landscape",
        "an everyday photograph unrelated to a human foot or foot wound",
        "a photograph of a person, pet, vehicle, object or scenery, not a foot",
        "a non-medical photograph that does not show a human foot",
    ],
}

INSTALL_HINT = (
    "Use a Python 3.11 virtual environment and run: "
    "python -m pip install -r requirements.txt --default-timeout=600 --retries=15"
)


# ─────────────────────────────────────────────────────────────
# Structured errors
# ─────────────────────────────────────────────────────────────
class TriageError(Exception):
    """A screening failure with the stage it happened in and a suggested fix."""

    def __init__(self, stage: str, message: str, hint: str = "", original: Optional[BaseException] = None):
        super().__init__(message)
        self.stage = stage
        self.message = message
        self.hint = hint
        self.original = original


def _exception_chain_text(exc: Optional[BaseException]) -> str:
    parts: List[str] = []
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        parts.append(f"{type(exc).__name__}: {exc}")
        exc = exc.__cause__ or exc.__context__
    return " | ".join(parts)


def _looks_like_network_error(exc: Optional[BaseException]) -> bool:
    text = _exception_chain_text(exc).lower()
    needles = (
        "connection", "max retries", "timed out", "timeout", "name resolution", "getaddrinfo",
        "temporary failure", "offline", "network is unreachable", "couldn't connect",
        "cannot send a request", "ssl", "proxy", "huggingface.co",
    )
    return any(n in text for n in needles)


def _model_load_hint(exc: BaseException, source: str) -> str:
    text = _exception_chain_text(exc).lower()
    if os.path.isdir(source) is False and source != MODEL_ID:
        return f"{LOCAL_MODEL_ENV} points to '{source}', which is not a folder. Fix the path or unset the variable."
    if "no space left" in text or "disk quota" in text:
        return "The disk is full. CLIP needs roughly 1 GB of free space (download + cache)."
    if any(k in text for k in ("401", "403", "gated", "unauthorized", "forbidden")):
        return "Hugging Face refused the download. Check proxy/firewall rules, or download the model on another machine and use CURA_CLIP_PATH."
    if _looks_like_network_error(exc):
        return (
            "The CLIP download needs internet on first use (about 600 MB). Connect and retry, or download "
            f"'{MODEL_ID}' on another machine and point {LOCAL_MODEL_ENV} at that folder for offline use."
        )
    if any(k in text for k in ("safetensors", "corrupt", "eof", "unexpected end", "checksum", "invalid load key", "pytorch_model.bin")):
        return (
            "The cached CLIP files look incomplete or corrupt. Delete the folder "
            "'models--openai--clip-vit-base-patch32' inside your Hugging Face cache "
            "(Windows: %USERPROFILE%\\.cache\\huggingface\\hub) and run again."
        )
    return "Run 'python triage_filter.py --check' for step-by-step diagnostics."


# ─────────────────────────────────────────────────────────────
# Stage 1 decision rule (pure Python, unit-tested)
# ─────────────────────────────────────────────────────────────
def _clean_scores(scores: Any) -> Optional[Dict[str, float]]:
    """Return {label: float} for the three required labels, or None if anything is invalid."""
    if not isinstance(scores, dict):
        return None
    cleaned: Dict[str, float] = {}
    for label in LABELS:
        if label not in scores:
            return None
        value = scores[label]
        if isinstance(value, bool):
            return None
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(number):
            return None
        cleaned[label] = round(number, 6)  # avoids 0.31-0.30 style float noise at the thresholds
    return cleaned


def decide_with_reason(scores: Dict[str, float], min_similarity: float = MIN_SIMILARITY,
                       min_margin: float = MIN_MARGIN) -> Tuple[str, str]:
    """Return (decision, reason). Decision is ACCEPT_DFU, REJECT or REVIEW.

    Only a *clear* top class passes: its similarity must reach `min_similarity` AND it must
    beat the runner-up by at least `min_margin`. Anything else is deferred to a clinician.
    """
    for name, value in (("min_similarity", min_similarity), ("min_margin", min_margin)):
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a finite, non-negative number (got {value!r})")

    clean = _clean_scores(scores)
    if clean is None:
        return "REVIEW", "INVALID_SCORES"

    order = {label: i for i, label in enumerate(LABELS)}
    ranked = sorted(clean.items(), key=lambda item: (-item[1], order[item[0]]))
    best_label, best_score = ranked[0]
    margin = round(best_score - ranked[1][1], 6)

    if best_score < round(min_similarity, 6):
        return "REVIEW", "LOW_SIMILARITY"
    if margin < round(min_margin, 6):
        return "REVIEW", "LOW_MARGIN"
    if best_label == "dfu_suspected":
        return "ACCEPT_DFU", "CLEAR_DFU"
    if best_label == "healthy_foot":
        return "REJECT", "CLEAR_HEALTHY"
    return "REJECT", "CLEAR_NOT_FOOT"


def decide_from_scores(scores: Dict[str, float], min_similarity: float = MIN_SIMILARITY,
                       min_margin: float = MIN_MARGIN) -> str:
    """Decision only (ACCEPT_DFU / REJECT / REVIEW). Used by the tests and the app."""
    return decide_with_reason(scores, min_similarity, min_margin)[0]


_MESSAGES = {
    "CLEAR_DFU": "The experimental filter suspects a diabetic foot ulcer. The existing severity model may now run; clinician review is still required.",
    "CLEAR_HEALTHY": "Healthy foot image: no ulcer detected. Stage 2 blocked.",
    "CLEAR_NOT_FOOT": "This image was classified as outside the DFU category (not a foot). Grade 1–4 severity prediction was not run.",
    "LOW_SIMILARITY": "Stage 2 blocked: this image was not detected as an ulcer image.",
    "LOW_MARGIN": "Stage 2 blocked: this image was not detected as an ulcer image.",
    "INVALID_SCORES": "The screening model returned unusable scores. Severity prediction was not run; send this image for clinician review.",
}


def build_result(scores: Dict[str, float], min_similarity: float = MIN_SIMILARITY,
                 min_margin: float = MIN_MARGIN) -> Dict[str, Any]:
    """Turn raw similarity scores into the result dictionary the app and evaluator consume."""
    decision, reason = decide_with_reason(scores, min_similarity, min_margin)
    clean = _clean_scores(scores) or {}
    ranked = sorted(clean.items(), key=lambda item: item[1], reverse=True)
    result: Dict[str, Any] = {
        "model": MODEL_ID,
        "decision": decision,
        "reason": reason,
        "message": _MESSAGES[reason],
        "scores": dict(clean),
        "top_class": ranked[0][0] if ranked else "unavailable",
        "top_similarity": ranked[0][1] if ranked else None,
        "margin": round(ranked[0][1] - ranked[1][1], 6) if len(ranked) > 1 else None,
        "thresholds": {"minimum_similarity": min_similarity, "minimum_margin": min_margin},
    }
    return result


FOOT_GAP = 0.03  # both foot classes must beat "not_foot" by at least this much


def is_foot_but_unsure(result: Dict[str, Any], foot_gap: float = FOOT_GAP) -> bool:
    """True when CLIP is sure the image is a foot, but cannot separate ulcer vs healthy.

    This is exactly the LOW_MARGIN case for real ulcer photos: dfu_suspected and healthy_foot
    score almost the same, while not_foot is clearly lower. Such an image may be sent to Stage 2
    only by an explicit clinician override; it is never accepted automatically.
    """
    if result.get("reason") != "LOW_MARGIN":
        return False
    scores = _clean_scores(result.get("scores"))
    if scores is None:
        return False
    foot_floor = min(scores["dfu_suspected"], scores["healthy_foot"])
    return scores["not_foot"] <= foot_floor - foot_gap and result.get("top_class") == "dfu_suspected"


def is_healthy_leaning(result: Dict[str, Any], foot_gap: float = FOOT_GAP) -> bool:
    """True when CLIP is sure it is a foot, the margin is low, but healthy_foot scores highest."""
    if result.get("reason") != "LOW_MARGIN" or result.get("top_class") != "healthy_foot":
        return False
    scores = _clean_scores(result.get("scores"))
    if scores is None:
        return False
    return scores["not_foot"] <= min(scores["dfu_suspected"], scores["healthy_foot"]) - foot_gap


def build_error_result(err: TriageError) -> Dict[str, Any]:
    """Fail-closed result: severity prediction stays blocked and the cause is reported."""
    technical = f"[{err.stage}] {err.message}"
    if err.original is not None:
        technical += f"\n{_exception_chain_text(err.original)}"
    return {
        "model": MODEL_ID,
        "decision": "REVIEW",
        "reason": "SCREENING_UNAVAILABLE",
        "top_class": "unavailable",
        "scores": {},
        "message": (f"The experimental screening model could not run (problem found at: {err.stage}). "
                    "Severity prediction was blocked; clinician review is required."),
        "error_stage": err.stage,
        "error_hint": err.hint,
        "technical_error": technical,
    }


# ─────────────────────────────────────────────────────────────
# Text side: tokenisation
# ─────────────────────────────────────────────────────────────
def flatten_prompts(prompts: Optional[Dict[str, List[str]]] = None) -> Tuple[List[str], List[str]]:
    prompts = prompts or PROMPTS
    labels = list(prompts.keys())
    flat = [p for label in labels for p in prompts[label]]
    return labels, flat


def encode_prompts(tokenizer: Any, flat_prompts: Sequence[str]) -> Dict[str, Any]:
    """Tokenise prompts the way CLIP was trained.

    * padding="max_length" + max_length=77 gives every prompt the same, full 77-token
      context (what CLIP's positional embeddings expect) instead of "longest in batch".
    * truncation=True guarantees we never exceed 77 tokens; prompts that *would* be cut
      are rejected up front so a silently truncated prompt can't skew the scores.
    """
    flat_prompts = list(flat_prompts)
    if not flat_prompts:
        raise TriageError("text_encoding", "No screening prompts are defined.")
    try:
        raw = tokenizer(list(flat_prompts))["input_ids"]
        too_long = [p for p, ids in zip(flat_prompts, raw) if len(ids) > CLIP_CONTEXT_LENGTH]
        if too_long:
            raise TriageError(
                "text_encoding",
                f"{len(too_long)} screening prompt(s) exceed CLIP's {CLIP_CONTEXT_LENGTH}-token limit: {too_long[0][:60]}...",
                "Shorten the prompt text in triage_filter.PROMPTS.",
            )
        tokens = tokenizer(
            list(flat_prompts),
            padding="max_length",
            max_length=CLIP_CONTEXT_LENGTH,
            truncation=True,
            return_tensors="pt",
        )
        input_ids = tokens["input_ids"]
        attention_mask = tokens["attention_mask"]
    except TriageError:
        raise
    except Exception as exc:
        raise TriageError("text_encoding", "CLIP could not tokenise the screening prompts.",
                          "Reinstall transformers/tokenizers: " + INSTALL_HINT, exc)

    expected = (len(flat_prompts), CLIP_CONTEXT_LENGTH)
    if tuple(input_ids.shape) != expected or tuple(attention_mask.shape) != expected:
        raise TriageError(
            "text_encoding",
            f"Unexpected token tensor shape {tuple(input_ids.shape)}; expected {expected}.",
            "The installed transformers version may be incompatible. " + INSTALL_HINT,
        )
    return {"input_ids": input_ids, "attention_mask": attention_mask}


# ─────────────────────────────────────────────────────────────
# Image side: preprocessing
# ─────────────────────────────────────────────────────────────
def prepare_image(image: Any):
    """Return a clean RGB PIL image: EXIF-rotated, alpha flattened on white, bounded size, optionally square."""
    from PIL import Image, ImageOps

    if image is None or not hasattr(image, "convert") or not hasattr(image, "size"):
        raise TriageError("image_preprocessing", "The uploaded object is not a PIL image.",
                          "Upload a valid JPG, PNG, WEBP or BMP file.")
    try:
        try:
            image = ImageOps.exif_transpose(image) or image
        except Exception:
            pass  # a damaged EXIF block must not block screening
        if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
            rgba = image.convert("RGBA")
            background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            image = Image.alpha_composite(background, rgba)
        rgb = image.convert("RGB")
    except Exception as exc:
        raise TriageError("image_preprocessing", "The image could not be converted to RGB.",
                          "Re-save the picture as JPG or PNG and upload it again.", exc)

    width, height = rgb.size
    if min(width, height) < MIN_IMAGE_SIDE:
        raise TriageError("image_preprocessing", f"The image is too small ({width}×{height} px).",
                          f"Upload an image at least {MIN_IMAGE_SIDE}×{MIN_IMAGE_SIDE} px; clinical photos should be much larger.")
    if max(width, height) > MAX_IMAGE_SIDE:
        rgb = rgb.copy()
        rgb.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
        width, height = rgb.size
    if PAD_TO_SQUARE and width != height:
        side = max(width, height)
        canvas = Image.new("RGB", (side, side), PAD_COLOUR)
        canvas.paste(rgb, ((side - width) // 2, (side - height) // 2))
        rgb = canvas
    return rgb


def preprocess_for_clip(rgb_image: Any, image_processor: Any):
    """Run CLIP's own image processor (resize → centre-crop 224 → rescale → normalise) and validate the result."""
    try:
        batch = image_processor(images=rgb_image, return_tensors="pt")
        pixel_values = batch["pixel_values"]
    except Exception as exc:
        raise TriageError("image_preprocessing", "CLIP's image processor failed.",
                          "Upload a different image, or reinstall transformers: " + INSTALL_HINT, exc)
    expected = (1, 3, CLIP_IMAGE_SIZE, CLIP_IMAGE_SIZE)
    if tuple(pixel_values.shape) != expected:
        raise TriageError("image_preprocessing",
                          f"Unexpected pixel tensor shape {tuple(pixel_values.shape)}; expected {expected}.",
                          "The installed transformers version may be incompatible. " + INSTALL_HINT)
    return pixel_values


# ─────────────────────────────────────────────────────────────
# Model loading and inference
# ─────────────────────────────────────────────────────────────
def _import_runtime():
    try:
        import torch  # noqa: F401
    except Exception as exc:
        hint = INSTALL_HINT
        if "numpy" in str(exc).lower():
            hint = "PyTorch 2.2 needs NumPy 1.x. Install numpy>=1.26,<2 (see requirements.txt). " + INSTALL_HINT
        raise TriageError("dependencies", "PyTorch could not be imported.", hint, exc)
    try:
        import transformers  # noqa: F401
    except Exception as exc:
        raise TriageError("dependencies", "Hugging Face Transformers could not be imported.", INSTALL_HINT, exc)
    import torch
    import transformers
    return torch, transformers


def _as_tensor(torch: Any, output: Any, what: str):
    """get_*_features returns a tensor in transformers 4.x; newer releases may wrap it in a ModelOutput."""
    tensor = output
    if not torch.is_tensor(tensor):
        tensor = getattr(output, "pooler_output", None)
        if tensor is None and isinstance(output, (tuple, list)) and output:
            tensor = output[0]
    if tensor is None or not torch.is_tensor(tensor):
        raise TriageError("inference", f"CLIP returned an unexpected {what} output type ({type(output).__name__}).",
                          "The installed transformers version may be incompatible. " + INSTALL_HINT)
    return tensor


def _unit_rows(torch: Any, features: Any, what: str):
    if features.ndim != 2:
        raise TriageError("inference", f"CLIP {what} features have shape {tuple(features.shape)}; expected 2-D.")
    if not bool(torch.isfinite(features).all()):
        raise TriageError("inference", f"CLIP produced NaN/Inf {what} features.",
                          "Try again; if it persists reinstall torch/transformers: " + INSTALL_HINT)
    norms = features.norm(dim=-1, keepdim=True)
    if bool((norms <= 1e-8).any()):
        raise TriageError("inference", f"CLIP produced a zero-length {what} feature vector.")
    return features / norms


@lru_cache(maxsize=1)
def _load_clip():
    """Load CLIP once and pre-compute one unit-length text embedding per category.

    Failures raise TriageError (and are not cached, so fixing the problem and retrying works
    without restarting Python).
    """
    torch, transformers = _import_runtime()
    source = os.environ.get(LOCAL_MODEL_ENV) or MODEL_ID
    try:
        processor = transformers.CLIPProcessor.from_pretrained(source)
        model = transformers.CLIPModel.from_pretrained(source)
        model.eval()
        model.to("cpu")
    except Exception as exc:
        raise TriageError("model_load", f"Could not load the CLIP model from '{source}'.", _model_load_hint(exc, source), exc)

    labels, flat_prompts = flatten_prompts()
    encoded = encode_prompts(processor.tokenizer, flat_prompts)
    try:
        with torch.inference_mode():
            raw = model.get_text_features(input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"])
            text_features = _unit_rows(torch, _as_tensor(torch, raw, "text"), "text")
    except TriageError:
        raise
    except Exception as exc:
        raise TriageError("text_encoding", "CLIP failed while encoding the screening prompts.",
                          "Run 'python triage_filter.py --check' for diagnostics.", exc)

    grouped = {}
    offset = 0
    for label in labels:
        count = len(PROMPTS[label])
        mean_vec = text_features[offset:offset + count].mean(dim=0)
        grouped[label] = mean_vec / mean_vec.norm()
        offset += count
    return torch, processor, model, grouped


def _image_scores(torch: Any, model: Any, pixel_values: Any, text_features: Dict[str, Any]) -> Dict[str, float]:
    try:
        with torch.inference_mode():
            raw = model.get_image_features(pixel_values=pixel_values)
            image_features = _unit_rows(torch, _as_tensor(torch, raw, "image"), "image")
            return {label: float((image_features @ vec.unsqueeze(-1)).squeeze().item())
                    for label, vec in text_features.items()}
    except TriageError:
        raise
    except Exception as exc:
        raise TriageError("inference", "CLIP failed while scoring the image.",
                          "Run 'python triage_filter.py --check' for diagnostics.", exc)


def classify_uploaded_image(image) -> Dict[str, Any]:
    """Return ACCEPT_DFU, REJECT, or REVIEW plus raw cosine similarities.

    Never raises. On any failure the result is REVIEW with `error_stage`, `error_hint`
    and `technical_error` filled in, so severity prediction stays blocked.
    """
    try:
        torch, processor, model, text_features = _load_clip()
        rgb = prepare_image(image)
        pixel_values = preprocess_for_clip(rgb, processor.image_processor)
        scores = _image_scores(torch, model, pixel_values, text_features)
        return build_result(scores)
    except TriageError as err:
        return build_error_result(err)
    except Exception as exc:  # last-resort guard: still fail closed
        return build_error_result(TriageError("inference", "Unexpected screening failure.",
                                              "Run 'python triage_filter.py --check' for diagnostics.", exc))


# ─────────────────────────────────────────────────────────────
# Command-line diagnostics
# ─────────────────────────────────────────────────────────────
def _run_check(image_path: Optional[str]) -> int:
    from PIL import Image

    print(f"Python        : {sys.version.split()[0]}")
    ok = True
    try:
        torch, transformers = _import_runtime()
        import numpy
        print(f"torch         : {torch.__version__}")
        print(f"transformers  : {transformers.__version__}")
        print(f"numpy         : {numpy.__version__}")
    except TriageError as err:
        print(f"FAIL [{err.stage}] {err.message}\n  {err.original}\n  Fix: {err.hint}")
        return 1
    source = os.environ.get(LOCAL_MODEL_ENV) or MODEL_ID
    print(f"CLIP source   : {source}")
    try:
        _load_clip()
        print("CLIP load     : OK (tokenisation and text embeddings computed)")
    except TriageError as err:
        print(f"FAIL [{err.stage}] {err.message}\n  {_exception_chain_text(err.original)}\n  Fix: {err.hint}")
        return 1

    image = Image.open(image_path) if image_path else Image.effect_noise((256, 256), 64).convert("RGB")
    result = classify_uploaded_image(image)
    if result.get("technical_error"):
        ok = False
        print(f"FAIL inference: {result['technical_error']}\n  Fix: {result.get('error_hint', '')}")
    else:
        print(f"Inference     : OK  decision={result['decision']} reason={result['reason']}")
        for label, score in result["scores"].items():
            print(f"  {label:14} {score:.4f}")
    return 0 if ok else 1


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Cura Vision CLIP screening diagnostics")
    parser.add_argument("--check", action="store_true", help="load CLIP and run one test image")
    parser.add_argument("--image", help="optional image to score during --check")
    args = parser.parse_args()
    if args.check:
        raise SystemExit(_run_check(args.image))
    parser.print_help()
