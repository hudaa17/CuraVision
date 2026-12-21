"""One-command health check for Cura Vision.

Run: python check_environment.py            (Python, packages, model file, severity model, Grad-CAM)
     python check_environment.py --clip     (also loads the CLIP screening model; downloads ~600 MB on first run)
"""
import importlib
import sys
from pathlib import Path

SUPPORTED = ((3, 10), (3, 11), (3, 12))
PACKAGES = [  # (import name, pip name, expectation)
    ("streamlit", "streamlit", ">=1.32,<2"), ("plotly", "plotly", ">=5.18"), ("PIL", "pillow", ">=10"),
    ("pandas", "pandas", ">=2"), ("numpy", "numpy", ">=1.26,<2"), ("reportlab", "reportlab", ">=4"),
    ("matplotlib", "matplotlib", ">=3.7"), ("tensorflow", "tensorflow", "==2.20.0"),
    ("keras", "keras", ">=3.15.1,<4"), ("torch", "torch", "==2.2.2"), ("transformers", "transformers", "==4.44.2"),
]


def main() -> int:
    problems = 0
    v = sys.version_info
    status = "OK" if (v.major, v.minor) in SUPPORTED else "WARNING (use Python 3.11)"
    print(f"Python {v.major}.{v.minor}.{v.micro}: {status}")
    problems += status != "OK"

    for module, pip_name, expect in PACKAGES:
        try:
            mod = importlib.import_module(module)
            print(f"  {pip_name:13} {getattr(mod, '__version__', '?'):14} (wanted {expect})")
        except Exception as exc:
            problems += 1
            print(f"  {pip_name:13} MISSING/BROKEN -> {type(exc).__name__}: {exc}")

    here = Path(__file__).resolve().parent
    import model_loader
    print("\nSeverity model (final_model.keras):")
    code = model_loader._run_check(here / "final_model.keras")
    problems += code != 0

    if "--clip" in sys.argv:
        print("\nCLIP screening model:")
        import triage_filter
        problems += triage_filter._run_check(None) != 0
    else:
        print("\n(CLIP check skipped. Run with --clip to test Stage 1; the first run downloads the model.)")

    print("\nAll checks passed." if not problems else f"\n{problems} problem(s) found. Fix the lines marked FAIL/MISSING/WARNING above.")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
