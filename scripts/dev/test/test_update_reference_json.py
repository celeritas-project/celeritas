import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "update-reference-json.py"
SPEC = importlib.util.spec_from_file_location("update_reference_json", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


@pytest.mark.parametrize(
    "first_failure",
    [
        "Expected equality of these values:\n",
        "/*** ACTUAL ***/\n/******/\n",
        '/*** ACTUAL ***/\nR"json({"truncated": true})json"\n',
        '/*** ACTUAL ***/\nR"json(not JSON)json"\n/******/\n',
        '/*** ACTUAL ***/\nR"json({"invalid":NaN})json"\n/******/\n',
    ],
)
def test_parse_skips_invalid_failure_and_keeps_next(first_failure):
    actual = 'R"json({"valid":true})json"'
    output = (
        "unrelated.cc:2: Failure\n"
        f"{first_failure}"
        "C:/fixtures with spaces/target.test.cc:7: Failure\n"
        '/*** ACTUAL ***/\nR"json({\n"valid":true\n})json"\n/******/\n'
    )

    assert MODULE.parse_gtest_output(output) == [
        {
            "file_path": "C:/fixtures with spaces/target.test.cc",
            "line_number": 7,
            "actual_json": actual,
        }
    ]


def test_parse_skips_unclosed_and_markerless_failures_at_eof():
    assert MODULE.parse_gtest_output("target.cc:2: Failure\nordinary text") == []
    assert (
        MODULE.parse_gtest_output(
            'target.cc:3: Failure\n/*** ACTUAL ***/\nR"json({})json"\n'
        )
        == []
    )


@pytest.mark.parametrize(
    "heading",
    ["helper.hh:9: Failure", "unknown file: Failure", "fixture-b.cc(20): Failure"],
)
def test_cli_updates_two_matches_and_preserves_unrelated_file(tmp_path, heading):
    unrelated = tmp_path / "unrelated.cc"
    target = tmp_path / "target.cc"
    unchanged = b'\r\nEXPECT_JSON_EQ(R"json({"keep":0})json", actual);\r\n'
    unrelated.write_bytes(unchanged)
    original = (
        '\n\nEXPECT_JSON_EQ(R"json({"first":0})json", actual);\n'
        '\n\n\n\nEXPECT_JSON_EQ(R"json({"second":0})json", actual);\n'
    )
    target.write_text(original, encoding="utf-8")
    output = (
        "unrelated.cc:2: Failure\nordinary failure\n"
        f"{heading}\n"
        '/*** ACTUAL ***/\nR"json({"header":true})json"\n/******/\n'
        'target.cc:3: Failure\n/*** ACTUAL ***/\nR"json({"first":1})json"\n/******/\n'
        'target.cc:8: Failure\n/*** ACTUAL ***/\nR"json({"second":2})json"\n/******/\n'
    )

    result = subprocess.run(
        [sys.executable, "-B", str(SCRIPT)],
        input=output,
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=True,
    )

    assert "Successfully updated 2 out of 2 failures across 1 files" in result.stdout
    assert target.read_text(encoding="utf-8") == original.replace(
        '{"first":0}', '{"first":1}'
    ).replace('{"second":0}', '{"second":2}')
    assert unrelated.read_bytes() == unchanged


@pytest.mark.parametrize("newline,payload_suffix", [("\n", ""), ("\r\n", "\r")])
def test_parse_keeps_failure_like_json_content(newline, payload_suffix):
    actual = 'R"json({"message":"other.cc:7: Failure"})json"'
    output = f"target.cc:5: Failure  \n/*** ACTUAL ***/\n{actual}\n/******/\n"

    output = output.replace("\n", newline)

    assert MODULE.parse_gtest_output(output) == [
        {
            "file_path": "target.cc",
            "line_number": 5,
            "actual_json": actual + payload_suffix,
        }
    ]


@pytest.mark.parametrize(
    "heading",
    [
        "helper.hh:9: Failure",
        "helper.cpp:9: Failure",
        "unknown file: Failure",
        "fixture-b.cc(20): Failure",
    ],
)
def test_parse_skips_unsupported_failure_and_keeps_next(heading):
    actual = 'R"json({"valid":true})json"'
    output = (
        "untouched.cc:4: Failure\n"
        f"{heading}\n"
        '/*** ACTUAL ***/\nR"json({"header":true})json"\n/******/\n'
        f"target.cc:7: Failure\n/*** ACTUAL ***/\n{actual}\n/******/\n"
    )

    assert MODULE.parse_gtest_output(output) == [
        {"file_path": "target.cc", "line_number": 7, "actual_json": actual}
    ]
