"""Unit tests for the Stage 1 screening gate (accept / reject / review).

These tests need only Pillow: tokenisation, image preprocessing and error handling are
checked with small fakes, so they run without PyTorch, Transformers or an internet connection.
Run: python -m unittest test_triage_gate.py -v
"""
import math
import unittest
from unittest import mock

from PIL import Image

import triage_filter as tf
from triage_filter import (
    CLIP_CONTEXT_LENGTH, TriageError, build_error_result, build_result, classify_uploaded_image,
    decide_from_scores, decide_with_reason, encode_prompts, flatten_prompts, prepare_image,
    preprocess_for_clip,
)


def scores(dfu, healthy, other):
    return {"dfu_suspected": dfu, "healthy_foot": healthy, "not_foot": other}


class TriageGateTests(unittest.TestCase):
    # ---- original behaviour must be unchanged -------------------------------------------------
    def test_clear_dfu_is_accepted(self):
        self.assertEqual(decide_from_scores(scores(0.34, 0.25, 0.18)), "ACCEPT_DFU")

    def test_clear_healthy_foot_is_rejected(self):
        self.assertEqual(decide_from_scores(scores(0.20, 0.33, 0.17)), "REJECT")

    def test_clear_random_image_is_rejected(self):
        self.assertEqual(decide_from_scores(scores(0.14, 0.17, 0.36)), "REJECT")

    def test_close_scores_are_deferred(self):
        self.assertEqual(decide_from_scores(scores(0.31, 0.30, 0.20)), "REVIEW")

    def test_low_similarity_is_deferred(self):
        self.assertEqual(decide_from_scores(scores(0.22, 0.15, 0.12)), "REVIEW")

    # ---- reasons ------------------------------------------------------------------------------
    def test_reasons(self):
        self.assertEqual(decide_with_reason(scores(0.34, 0.25, 0.18)), ("ACCEPT_DFU", "CLEAR_DFU"))
        self.assertEqual(decide_with_reason(scores(0.20, 0.33, 0.17)), ("REJECT", "CLEAR_HEALTHY"))
        self.assertEqual(decide_with_reason(scores(0.14, 0.17, 0.36)), ("REJECT", "CLEAR_NOT_FOOT"))
        self.assertEqual(decide_with_reason(scores(0.31, 0.30, 0.20)), ("REVIEW", "LOW_MARGIN"))
        self.assertEqual(decide_with_reason(scores(0.22, 0.15, 0.12)), ("REVIEW", "LOW_SIMILARITY"))

    # ---- thresholds are inclusive and immune to float noise ----------------------------------
    def test_exact_similarity_threshold_passes(self):
        self.assertEqual(decide_from_scores(scores(0.25, 0.10, 0.10)), "ACCEPT_DFU")

    def test_just_below_similarity_threshold_is_review(self):
        self.assertEqual(decide_from_scores(scores(0.2499, 0.10, 0.10)), "REVIEW")

    def test_exact_margin_threshold_passes_despite_float_noise(self):
        # 0.325 - 0.30 is 0.02500000000000002 in binary floating point; 0.30 - 0.275 is 0.02499999...
        self.assertEqual(decide_from_scores(scores(0.30, 0.275, 0.10)), "ACCEPT_DFU")

    def test_margin_just_below_threshold_is_review(self):
        self.assertEqual(decide_from_scores(scores(0.30, 0.2751, 0.10)), "REVIEW")

    def test_tie_is_review(self):
        self.assertEqual(decide_with_reason(scores(0.30, 0.30, 0.10)), ("REVIEW", "LOW_MARGIN"))

    def test_custom_thresholds(self):
        self.assertEqual(decide_from_scores(scores(0.30, 0.28, 0.1), min_margin=0.01), "ACCEPT_DFU")
        self.assertEqual(decide_from_scores(scores(0.30, 0.10, 0.1), min_similarity=0.40), "REVIEW")

    def test_negative_similarities_are_review(self):
        self.assertEqual(decide_from_scores(scores(-0.1, -0.3, -0.4)), "REVIEW")

    # ---- invalid input must fail closed ------------------------------------------------------
    def test_nan_and_inf_are_review(self):
        for bad in (math.nan, math.inf, -math.inf):
            self.assertEqual(decide_with_reason(scores(bad, 0.1, 0.1)), ("REVIEW", "INVALID_SCORES"))

    def test_missing_label_is_review(self):
        self.assertEqual(decide_from_scores({"dfu_suspected": 0.5, "healthy_foot": 0.1}), "REVIEW")

    def test_wrong_labels_are_review_not_reject(self):
        self.assertEqual(decide_from_scores({"a": 0.5, "b": 0.1, "c": 0.0}), "REVIEW")

    def test_non_numeric_and_empty_are_review(self):
        self.assertEqual(decide_from_scores(scores("high", 0.1, 0.1)), "REVIEW")
        self.assertEqual(decide_from_scores(scores(True, 0.1, 0.1)), "REVIEW")
        self.assertEqual(decide_from_scores({}), "REVIEW")
        self.assertEqual(decide_from_scores(None), "REVIEW")

    def test_bad_thresholds_raise(self):
        with self.assertRaises(ValueError):
            decide_from_scores(scores(0.3, 0.1, 0.1), min_similarity=math.nan)
        with self.assertRaises(ValueError):
            decide_from_scores(scores(0.3, 0.1, 0.1), min_margin=-1)

    def test_only_a_clear_dfu_can_ever_continue(self):
        accepted = [
            (a, b, c)
            for a in (0.10, 0.20, 0.30, 0.40)
            for b in (0.10, 0.20, 0.30, 0.40)
            for c in (0.10, 0.20, 0.30, 0.40)
            if decide_from_scores(scores(a, b, c)) == "ACCEPT_DFU"
        ]
        for a, b, c in accepted:
            self.assertGreaterEqual(a, tf.MIN_SIMILARITY)
            self.assertGreaterEqual(round(a - max(b, c), 6), tf.MIN_MARGIN)


class ResultBuilderTests(unittest.TestCase):
    def test_build_result_accept(self):
        r = build_result(scores(0.34, 0.25, 0.18))
        self.assertEqual((r["decision"], r["reason"], r["top_class"]), ("ACCEPT_DFU", "CLEAR_DFU", "dfu_suspected"))
        self.assertAlmostEqual(r["margin"], 0.09, places=6)
        self.assertNotIn("technical_error", r)

    def test_build_result_review_message_explains_why(self):
        self.assertIn("Stage 2 blocked", build_result(scores(0.31, 0.30, 0.20))["message"])
        self.assertIn("Stage 2 blocked", build_result(scores(0.22, 0.15, 0.12))["message"])

    def test_build_result_with_invalid_scores_does_not_crash(self):
        r = build_result({"dfu_suspected": math.nan})
        self.assertEqual(r["decision"], "REVIEW")
        self.assertEqual(r["top_class"], "unavailable")

    def test_error_result_is_fail_closed_and_informative(self):
        err = TriageError("model_load", "Could not load the CLIP model", "Connect to the internet", OSError("offline"))
        r = build_error_result(err)
        self.assertEqual(r["decision"], "REVIEW")
        self.assertEqual(r["error_stage"], "model_load")
        self.assertEqual(r["error_hint"], "Connect to the internet")
        self.assertIn("OSError: offline", r["technical_error"])
        self.assertEqual(r["scores"], {})


class FakeBatch(dict):
    pass


class FakeTensor:
    def __init__(self, shape):
        self.shape = shape


class FakeTokenizer:
    """Mimics a Hugging Face tokenizer closely enough to check how we call it."""

    def __init__(self, words_per_prompt=10):
        self.calls = []
        self.words = words_per_prompt

    def __call__(self, texts, **kwargs):
        self.calls.append(kwargs)
        if kwargs.get("return_tensors") == "pt":
            n = len(texts)
            length = kwargs["max_length"] if kwargs.get("padding") == "max_length" else self.words
            return FakeBatch(input_ids=FakeTensor((n, length)), attention_mask=FakeTensor((n, length)))
        return {"input_ids": [[0] * (self.words + 2) for _ in texts]}


class TokenizationTests(unittest.TestCase):
    def test_prompts_are_padded_to_the_full_clip_context(self):
        tok = FakeTokenizer()
        _, flat = flatten_prompts()
        out = encode_prompts(tok, flat)
        final = tok.calls[-1]
        self.assertEqual(final["padding"], "max_length")
        self.assertEqual(final["max_length"], CLIP_CONTEXT_LENGTH)
        self.assertTrue(final["truncation"])
        self.assertEqual(tuple(out["input_ids"].shape), (len(flat), CLIP_CONTEXT_LENGTH))
        self.assertEqual(tuple(out["attention_mask"].shape), (len(flat), CLIP_CONTEXT_LENGTH))

    def test_over_long_prompt_is_rejected_instead_of_silently_truncated(self):
        with self.assertRaises(TriageError) as ctx:
            encode_prompts(FakeTokenizer(words_per_prompt=CLIP_CONTEXT_LENGTH), ["x"])
        self.assertEqual(ctx.exception.stage, "text_encoding")

    def test_every_real_prompt_fits_the_context(self):
        # Rough upper bound: CLIP's BPE rarely produces more than ~2 tokens per word.
        for label, prompts in tf.PROMPTS.items():
            for prompt in prompts:
                self.assertLess(len(prompt.split()) * 2 + 2, CLIP_CONTEXT_LENGTH, (label, prompt))

    def test_each_category_has_prompts(self):
        self.assertEqual(set(tf.PROMPTS), set(tf.LABELS))
        self.assertTrue(all(tf.PROMPTS[k] for k in tf.LABELS))

    def test_empty_prompt_list_is_an_error(self):
        with self.assertRaises(TriageError):
            encode_prompts(FakeTokenizer(), [])

    def test_tokenizer_crash_becomes_a_staged_error(self):
        def boom(*a, **k):
            raise RuntimeError("tokenizer exploded")
        with self.assertRaises(TriageError) as ctx:
            encode_prompts(boom, ["a prompt"])
        self.assertEqual(ctx.exception.stage, "text_encoding")


class ImagePreprocessingTests(unittest.TestCase):
    def test_rgb_output_and_square_padding(self):
        out = prepare_image(Image.new("RGB", (300, 100), (200, 10, 10)))
        self.assertEqual(out.mode, "RGB")
        self.assertEqual(out.size, (300, 300))
        self.assertEqual(out.getpixel((150, 150)), (200, 10, 10))   # photo kept
        self.assertEqual(out.getpixel((150, 5)), tf.PAD_COLOUR)      # neutral padding, nothing cropped

    def test_transparent_png_is_flattened_on_white_not_black(self):
        rgba = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        self.assertEqual(prepare_image(rgba).getpixel((10, 10)), (255, 255, 255))

    def test_palette_and_greyscale_images_work(self):
        self.assertEqual(prepare_image(Image.new("L", (64, 64), 128)).mode, "RGB")
        self.assertEqual(prepare_image(Image.new("P", (64, 64))).mode, "RGB")

    def test_exif_rotation_is_applied(self):
        img = Image.new("RGB", (80, 40), (255, 0, 0))
        exif = img.getexif()
        exif[0x0112] = 6  # rotate 90° clockwise to display
        buf = __import__("io").BytesIO()
        img.save(buf, format="JPEG", exif=exif)
        buf.seek(0)
        out = prepare_image(Image.open(buf))
        self.assertEqual(out.size, (80, 80))  # was landscape 80x40, now portrait 40x80 -> padded square

    def test_tiny_image_is_rejected_with_a_clear_message(self):
        with self.assertRaises(TriageError) as ctx:
            prepare_image(Image.new("RGB", (10, 10)))
        self.assertEqual(ctx.exception.stage, "image_preprocessing")
        self.assertIn("too small", ctx.exception.message)

    def test_huge_image_is_downscaled(self):
        out = prepare_image(Image.new("RGB", (4000, 4000)))
        self.assertLessEqual(max(out.size), tf.MAX_IMAGE_SIDE)

    def test_non_image_is_rejected(self):
        for bad in (None, "photo.jpg", 42):
            with self.assertRaises(TriageError):
                prepare_image(bad)

    def test_processor_output_shape_is_validated(self):
        good = lambda images, return_tensors: {"pixel_values": FakeTensor((1, 3, 224, 224))}
        bad = lambda images, return_tensors: {"pixel_values": FakeTensor((1, 3, 200, 200))}
        self.assertEqual(tuple(preprocess_for_clip(Image.new("RGB", (64, 64)), good).shape), (1, 3, 224, 224))
        with self.assertRaises(TriageError):
            preprocess_for_clip(Image.new("RGB", (64, 64)), bad)

    def test_processor_crash_becomes_a_staged_error(self):
        def boom(images, return_tensors):
            raise ValueError("bad pixels")
        with self.assertRaises(TriageError) as ctx:
            preprocess_for_clip(Image.new("RGB", (64, 64)), boom)
        self.assertEqual(ctx.exception.stage, "image_preprocessing")


class FailClosedTests(unittest.TestCase):
    def test_model_load_failure_blocks_severity_prediction_and_reports_cause(self):
        failure = TriageError("model_load", "Could not load the CLIP model", "Check internet", ConnectionError("no route"))
        with mock.patch.object(tf, "_load_clip", side_effect=failure):
            r = classify_uploaded_image(Image.new("RGB", (64, 64)))
        self.assertEqual(r["decision"], "REVIEW")
        self.assertNotEqual(r["decision"], "ACCEPT_DFU")
        self.assertEqual(r["error_stage"], "model_load")
        self.assertEqual(r["error_hint"], "Check internet")
        self.assertIn("ConnectionError", r["technical_error"])

    def test_unexpected_exception_still_fails_closed(self):
        with mock.patch.object(tf, "_load_clip", side_effect=RuntimeError("surprise")):
            r = classify_uploaded_image(Image.new("RGB", (64, 64)))
        self.assertEqual(r["decision"], "REVIEW")
        self.assertIn("surprise", r["technical_error"])

    def test_bad_image_fails_closed_before_model_use(self):
        fake_loaded = (mock.Mock(), mock.Mock(), mock.Mock(), {})
        with mock.patch.object(tf, "_load_clip", return_value=fake_loaded):
            r = classify_uploaded_image(Image.new("RGB", (5, 5)))
        self.assertEqual(r["decision"], "REVIEW")
        self.assertEqual(r["error_stage"], "image_preprocessing")

    def test_missing_packages_produce_install_hint(self):
        with mock.patch.dict("sys.modules", {"torch": None}):
            tf._load_clip.cache_clear()
            r = classify_uploaded_image(Image.new("RGB", (64, 64)))
        self.assertEqual(r["decision"], "REVIEW")
        self.assertEqual(r["error_stage"], "dependencies")
        self.assertIn("requirements.txt", r["error_hint"])

    def test_network_failure_hint(self):
        hint = tf._model_load_hint(OSError("We couldn't connect to 'https://huggingface.co'"), tf.MODEL_ID)
        self.assertIn("internet", hint)
        self.assertIn("CURA_CLIP_PATH", hint)

    def test_corrupt_cache_hint(self):
        hint = tf._model_load_hint(OSError("Unable to load weights: safetensors header corrupt"), tf.MODEL_ID)
        self.assertIn("Delete the folder", hint)

    def test_bad_local_path_hint(self):
        hint = tf._model_load_hint(OSError("nope"), "/definitely/not/a/folder")
        self.assertIn("not a folder", hint)


class EvaluatorTests(unittest.TestCase):
    """evaluate_triage_images.py must summarise results and stop early when CLIP itself is unavailable."""

    def _make_root(self):
        import tempfile
        from pathlib import Path
        root = Path(tempfile.mkdtemp())
        for folder in ("dfu", "healthy", "non_foot"):
            (root / folder).mkdir()
            Image.new("RGB", (64, 64), (200, 50, 50)).save(root / folder / "a.png")
        return root

    def _run(self, root, fake):
        import contextlib
        import io
        import sys
        import evaluate_triage_images as ev
        out = io.StringIO()
        with mock.patch.object(ev, "classify_uploaded_image", fake), mock.patch.object(sys, "argv", ["x", str(root)]):
            with contextlib.redirect_stdout(out):
                ev.main()
        return out.getvalue()

    def test_summary_and_csv(self):
        root = self._make_root()
        text = self._run(root, lambda im: build_result(scores(0.34, 0.25, 0.18)))
        self.assertIn("DFU acceptance rate: 100.0%", text)
        self.assertIn("HEALTHY false-accept rate: 100.0%", text)   # the fake accepts everything
        csv_text = (root / "triage_evaluation.csv").read_text(encoding="utf-8-sig")
        self.assertIn("reason_code", csv_text.splitlines()[0])
        self.assertIn("CLEAR_DFU", csv_text)

    def test_stops_with_fix_instructions_when_clip_is_unavailable(self):
        root = self._make_root()
        down = lambda im: build_error_result(TriageError("model_load", "offline", "Connect to the internet"))
        with self.assertRaises(SystemExit) as ctx:
            self._run(root, down)
        self.assertIn("Connect to the internet", str(ctx.exception))

    def test_empty_folders_give_a_clear_message(self):
        import tempfile
        from pathlib import Path
        root = Path(tempfile.mkdtemp())
        for folder in ("dfu", "healthy", "non_foot"):
            (root / folder).mkdir()
        with self.assertRaises(SystemExit) as ctx:
            self._run(root, lambda im: build_result(scores(0.34, 0.25, 0.18)))
        self.assertIn("No images found", str(ctx.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)
