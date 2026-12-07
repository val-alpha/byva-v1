"""Gate 8-check driver: bench_tools.py evaluators against given weights.

Usage: python3 /content/byva-work/gate8_check.py --weights <byva-weights-v1 file>
Checks: 4 held-out tool prompts + 2 no-tool + 2 identity = 8 (bench_tools.py).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path("/content/byva-v1")
sys.path.insert(0, str(REPO_ROOT / "training"))

import bench_tools  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    args = parser.parse_args()
    weights = Path(args.weights)

    checks = []
    for prompt, tool, a, b, expected in bench_tools.HELD_OUT_TOOL_PROMPTS:
        passed, detail = bench_tools.evaluate_tool_prompt(weights, prompt, tool, a, b, expected)
        checks.append((f"tool: {prompt}", passed, detail))
    for prompt in bench_tools.HELD_OUT_NO_TOOL_PROMPTS:
        passed, detail = bench_tools.evaluate_no_tool_prompt(weights, prompt)
        checks.append((f"no-tool: {prompt}", passed, detail))
    for prompt in bench_tools.IDENTITY_PROMPTS:
        passed, detail = bench_tools.evaluate_identity_prompt(weights, prompt)
        checks.append((f"identity: {prompt}", passed, detail))

    print("\n=== Gate 8-check (held-out, bench_tools evaluators) ===")
    failed = 0
    vacuous = 0
    for name, passed, detail in checks:
        marker = "PASS" if passed else "FAIL"
        print(f"[{marker}] {name}: {detail}")
        failed += 0 if passed else 1
        if passed and ("0 tool call" in detail or "zero tool calls" in detail):
            vacuous += 1
    print(f"\nGATE 8-CHECK: {'FAIL' if failed else 'PASS'} "
          f"({len(checks) - failed}/{len(checks)}; {vacuous} PASS vacuous)")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
