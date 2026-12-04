"""Shared pytest configuration for the AegeanTools test suite."""

import shutil
from pathlib import Path

import pytest

TEST_FILES = Path(__file__).parent / "test_files"


@pytest.fixture(autouse=True)
def isolated_workdir(tmp_path, monkeypatch):
    """Run every test in its own temporary directory with a fresh copy of the
    test data.

    The tests refer to their data with paths relative to the repository root
    (``tests/test_files/...``, ``tests/temp/...``), and many of them write
    output files: into the current directory, into ``tests/temp``, or next to
    their input image (BANE, and aegean's ``--blank``). BANE's outputs have the
    same names as committed fixtures, so running the suite in the repository
    used to overwrite them, and later tests then read the regenerated files.

    Recreating that layout under ``tmp_path`` and running the test from there
    keeps all outputs out of the repository, and means no test can see another
    test's outputs, whatever order they run in.
    """
    data = tmp_path / "tests" / "test_files"
    shutil.copytree(TEST_FILES, data)  # copies modification times as well
    (tmp_path / "tests" / "temp").mkdir()
    monkeypatch.chdir(tmp_path)

    yield

    # pytest keeps the temporary directories of its last few runs, and a copy
    # of the test data for every test adds up to over a gigabyte per run.
    # Delete the copies the test left untouched; anything it wrote or changed
    # is kept for inspection.
    for copy in data.iterdir():
        original = TEST_FILES / copy.name
        if original.is_file():
            o, c = original.stat(), copy.stat()
            if (c.st_size, c.st_mtime_ns) == (o.st_size, o.st_mtime_ns):
                copy.unlink()
