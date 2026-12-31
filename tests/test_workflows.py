"""Allow the original unittest discovery command to run all model suites."""
import unittest
from pathlib import Path


def load_tests(loader, tests, pattern):
    repo = Path(__file__).resolve().parents[1]
    for name in ("pill_recognition", "package_analysis", "spectral_analysis", "screening"):
        tests.addTests(loader.discover(str(repo / name / "tests"),
                                       pattern=pattern or "test*.py", top_level_dir=str(repo)))
    return tests
