"""Comprehensive test runner for VisionExtract test suite."""

import os
import sys
import time
from pathlib import Path
import pytest

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main():
    print("=" * 70)
    print(" VISIONEXTRACT - COMPREHENSIVE TEST SUITE RUNNER")
    print("=" * 70)
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Python interpreter: {sys.executable}")
    print("=" * 70)

    # Arguments for pytest
    pytest_args = [
        str(PROJECT_ROOT / "tests"),
        "-v",
        "--tb=short",
        "-s",
    ]

    start_time = time.time()
    exit_code = pytest.main(pytest_args)
    duration = time.time() - start_time

    print("=" * 70)
    if exit_code == 0:
        print(f"✅ ALL TESTS PASSED SUCCESSFULLY! (Elapsed: {duration:.2f}s)")
    else:
        print(f"❌ TEST SUITE FAILED WITH EXIT CODE: {exit_code} (Elapsed: {duration:.2f}s)")
    print("=" * 70)

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
