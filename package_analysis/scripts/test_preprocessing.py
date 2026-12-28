"""Run with python -m package_analysis.scripts.test_preprocessing."""
if __package__ in (None, ""):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from package_analysis.cli import preprocess as main

if __name__ == "__main__":
    main()
