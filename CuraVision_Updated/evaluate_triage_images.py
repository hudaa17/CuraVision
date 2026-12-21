"""Evaluate the experimental CLIP screening filter on YOUR labelled images.

Expected folder layout:
  validation_images/
    dfu/       (ulcer-foot images)
    healthy/   (healthy-foot images)
    non_foot/  (unrelated images: cars, animals, scenery, etc.)

Run: python evaluate_triage_images.py validation_images
This writes triage_evaluation.csv and prints accept/reject/review rates.
"""
import argparse
import csv
from pathlib import Path
from PIL import Image
from triage_filter import classify_uploaded_image

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
FOLDERS = {"dfu": "DFU", "healthy": "HEALTHY", "non_foot": "NON_FOOT"}
SETUP_STAGES = {"dependencies", "model_load", "text_encoding"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image_root", help="Folder containing dfu, healthy and non_foot subfolders")
    args = parser.parse_args()
    root = Path(args.image_root)
    rows = []
    totals = {"DFU": 0, "HEALTHY": 0, "NON_FOOT": 0}
    counts = {key: {"ACCEPT_DFU": 0, "REJECT": 0, "REVIEW": 0, "ERROR": 0} for key in totals}

    for folder, expected in FOLDERS.items():
        folder_path = root / folder
        if not folder_path.exists():
            raise SystemExit(f"Missing required folder: {folder_path}")
        for path in sorted(folder_path.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
                continue
            totals[expected] += 1
            try:
                with Image.open(path) as im:
                    im.load()
                    result = classify_uploaded_image(im.copy())  # classify_uploaded_image fixes EXIF rotation/alpha itself
                decision = result.get("decision", "REVIEW")
                if result.get("error_stage") in SETUP_STAGES:
                    # CLIP itself is unavailable: every image would fail the same way, so stop now.
                    raise SystemExit(
                        f"\nStage 1 screening model is unavailable (problem found at: {result['error_stage']}).\n"
                        f"{result.get('technical_error', '')}\nHow to fix: {result.get('error_hint', '')}\n"
                        "Run 'python triage_filter.py --check' for step-by-step diagnostics."
                    )
                if result.get("technical_error"):
                    counts[expected]["ERROR"] += 1
                else:
                    counts[expected][decision] += 1
                scores = result.get("scores", {})
                rows.append({
                    "file": str(path.relative_to(root)),
                    "expected": expected,
                    "decision": decision,
                    "top_class": result.get("top_class", ""),
                    "dfu_similarity": scores.get("dfu_suspected", ""),
                    "healthy_similarity": scores.get("healthy_foot", ""),
                    "non_foot_similarity": scores.get("not_foot", ""),
                    "reason_code": result.get("reason", ""),
                    "reason": result.get("message", ""),
                    "error_stage": result.get("error_stage", ""),
                    "error": result.get("technical_error", ""),
                })
            except Exception as exc:
                counts[expected]["ERROR"] += 1
                rows.append({"file": str(path.relative_to(root)), "expected": expected,
                             "decision": "REVIEW", "top_class": "", "dfu_similarity": "",
                             "healthy_similarity": "", "non_foot_similarity": "",
                             "reason_code": "UNREADABLE_IMAGE", "reason": "Image could not be processed",
                             "error_stage": "image_file", "error": str(exc)})

    if not rows:
        raise SystemExit(f"No images found in {root}/dfu, healthy or non_foot (accepted: {', '.join(sorted(EXTENSIONS))}).")
    out = root / "triage_evaluation.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\nEXPERIMENTAL TRIAGE EVALUATION")
    print("Expected class | Images | DFU accepted | Rejected | Clinician review | Errors")
    for expected in ("DFU", "HEALTHY", "NON_FOOT"):
        c = counts[expected]
        print(f"{expected:13} | {totals[expected]:6} | {c['ACCEPT_DFU']:12} | {c['REJECT']:8} | {c['REVIEW']:16} | {c['ERROR']:6}")
    if totals["DFU"]:
        print(f"\nDFU acceptance rate: {counts['DFU']['ACCEPT_DFU'] / totals['DFU']:.1%}")
    for expected in ("HEALTHY", "NON_FOOT"):
        if totals[expected]:
            print(f"{expected} false-accept rate: {counts[expected]['ACCEPT_DFU'] / totals[expected]:.1%}")
    total = sum(totals.values())
    if total:
        reviews = sum(counts[k]["REVIEW"] + counts[k]["ERROR"] for k in totals)
        print(f"Overall clinician-review/error rate: {reviews / total:.1%}")
    print(f"\nDetailed per-image results: {out}")
    print("Do not trust or deploy this experimental filter until a clinician reviews the false accepts and false rejects on representative images.")


if __name__ == "__main__":
    main()
