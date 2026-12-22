# Copyright Celeritas contributors: see top-level COPYRIGHT file for details
# SPDX-License-Identifier: (Apache-2.0 OR MIT)
"""Tests for scripts/dev/cloc-to-numbers.py."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "cloc-to-numbers.py"


@pytest.mark.parametrize("explicit_path", [False, True])
def test_missing_cloc(tmp_path, explicit_path):
    pytest.importorskip("pandas")
    command = [
        sys.executable,
        "-X",
        "utf8",
        str(_SCRIPT),
        "--source_dir",
        str(tmp_path),
    ]
    cloc_path = "cloc"
    if explicit_path:
        cloc_path = str(tmp_path / "missing-cloc")
        command.extend(["--cloc_path", cloc_path])

    result = subprocess.run(
        command,
        cwd=tmp_path,
        env={**os.environ, "PATH": str(tmp_path)},
        capture_output=True,
        encoding="utf-8",
    )

    assert result.returncode == 1
    assert not result.stdout
    assert "Traceback" not in result.stderr
    assert "This script requires https://github.com/AlDanial/cloc" in result.stderr
    assert f"Cloc executable not found at: {cloc_path}" in result.stderr
