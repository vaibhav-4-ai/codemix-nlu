"""Compare this run's numbers with expected_results.json, and fail if one has moved too far.

Why: on 2026-12-01 a CI run published a LightGBM baseline that had collapsed to 2%, and every job was
green. Nothing compared the new numbers with the ones in the README. Now this does, before any upload.

    python scripts/check_expected.py evaluate     reads artifacts/evaluate/results.json

Each expected number has a tolerance: about 0 for numbers computed from saved predictions, larger for
models that are trained or run again (they differ a little between CPU types).
"""

import json
import sys
from pathlib import Path

EXPECTED = Path("expected_results.json")


def look_up(data, path):
    """look_up({"a": {"b": 3}}, ["a", "b"]) -> 3"""
    for key in path:
        data = data[key]
    return data


def compare(expected, results):
    """One line per number, and how many are outside their tolerance."""
    lines = []
    failed = 0
    for row in expected:
        value = look_up(results, row["path"])
        gap = abs(value - row["value"])
        # 0.000001: two equal decimals can differ by a hair when a computer subtracts them
        if gap <= row["tolerance"] + 0.000001:
            verdict = "ok"
        else:
            verdict = "MOVED"
            failed += 1
        lines.append(f"{verdict:6} {row['name']}: expected {row['value']} (+/- {row['tolerance']}), got {value:.4f}")
    return lines, failed


def main():
    stage = sys.argv[1]
    expected = json.loads(EXPECTED.read_text(encoding="utf-8"))[stage]
    results = json.loads((Path("artifacts") / stage / "results.json").read_text(encoding="utf-8"))
    lines, failed = compare(expected, results)
    for line in lines:
        print(line)
    if failed:
        raise SystemExit(f"{stage}: {failed} of {len(lines)} numbers moved - not publishing them")
    print(f"{stage}: all {len(lines)} numbers match")


if __name__ == "__main__":
    main()
