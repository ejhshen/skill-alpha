#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/src:${PYTHONPATH:-}"

python3 - "${PROJECT_ROOT}" <<'PY'
import importlib
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
expected = {
    "verl": root / "verl",
    "skill_alpha_rl": root / "src" / "skill_alpha_rl",
    "skill_alpha_env": root / "src" / "skill_alpha_env",
}

failed = False
for module_name, expected_root in expected.items():
    module = importlib.import_module(module_name)
    source = Path(module.__file__).resolve()
    ok = source.is_relative_to(expected_root.resolve())
    print(f"{module_name}: {source} [{'OK' if ok else 'WRONG SOURCE'}]")
    failed = failed or not ok

if failed:
    raise SystemExit("Import source check failed")
PY
