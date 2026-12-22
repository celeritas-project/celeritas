import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).parents[1] / "ctest-debug-launch.py"
_SPEC = importlib.util.spec_from_file_location("ctest_debug_launch", _SCRIPT)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)


@pytest.mark.parametrize(
    ("selector", "names", "expected"),
    [
        ("demo[0]", ["demo0", "demo[0]"], "demo[0]"),
        ("demo", ["demo-long", "demo"], "demo"),
        ("open[", ["open["], "open["),
        ("^demo[0-9]$", ["demo[0]", "demo0"], "demo0"),
    ],
)
def test_find_test(monkeypatch, tmp_path, selector, names, expected):
    def list_tests(command, *, capture_output, text):
        assert command == ["ctest", "--show-only=json-v1", "--test-dir", str(tmp_path)]
        assert capture_output and text
        tests = [{"name": name} for name in names]
        return subprocess.CompletedProcess(command, 0, json.dumps({"tests": tests}))

    monkeypatch.setattr(_MODULE.subprocess, "run", list_tests)
    assert _MODULE.find_test(tmp_path, selector)["name"] == expected
