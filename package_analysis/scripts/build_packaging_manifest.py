"""Run with python -m package_analysis.scripts.build_packaging_manifest."""
if __package__ in (None, ""):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from package_analysis.cli import manifest as main
from package_analysis.dataset import build_manifest  # Preserve the original import path.

if __name__ == "__main__":
    main()
