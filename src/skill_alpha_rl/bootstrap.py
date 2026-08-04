from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path


SKILL_ALPHA_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = SKILL_ALPHA_ROOT / "src"
VENDORED_VERL = SKILL_ALPHA_ROOT / "verl"
_tau2_src = os.environ.get("TAU2_SRC", "").strip()
TAU2_SRC = Path(_tau2_src).expanduser().resolve() if _tau2_src else None


def _dedupe(paths: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for path in paths:
        if not path:
            continue
        normalized = os.path.abspath(path)
        if normalized in seen:
            continue
        seen.add(normalized)
        ordered.append(normalized)
    return ordered


def configure_imports() -> str:
    """Prioritize the Skill-Alpha vendored packages before Ray workers start."""
    prioritized = [str(SKILL_ALPHA_ROOT), str(SRC_ROOT)]
    if TAU2_SRC is not None and TAU2_SRC.is_dir():
        prioritized.append(str(TAU2_SRC))

    retained: list[str] = []
    blocked = {
        str(SKILL_ALPHA_ROOT.resolve()),
        str(SRC_ROOT.resolve()),
        str(TAU2_SRC) if TAU2_SRC is not None and TAU2_SRC.exists() else "",
    }
    for path in sys.path:
        if not path:
            continue
        abspath = os.path.abspath(path)
        if abspath in blocked:
            continue
        retained.append(path)

    sys.path[:] = _dedupe([*prioritized, *retained])

    pythonpath_entries = [*prioritized]
    existing_pythonpath = os.environ.get("PYTHONPATH", "")
    if existing_pythonpath:
        pythonpath_entries.extend(existing_pythonpath.split(os.pathsep))
    os.environ["PYTHONPATH"] = os.pathsep.join(_dedupe(pythonpath_entries))
    os.environ.setdefault("SKILL_ALPHA_ROOT", str(SKILL_ALPHA_ROOT))
    return str(SKILL_ALPHA_ROOT)


def _module_path(module_name: str) -> Path | None:
    module = importlib.import_module(module_name)
    module_file = getattr(module, "__file__", None)
    return Path(module_file).resolve() if module_file else None


def report_import_sources(prefix: str = "[SkillAlphaImport]") -> None:
    for module_name in ("verl", "skill_alpha_env", "skill_alpha_rl"):
        try:
            path = _module_path(module_name)
            print(f"{prefix} {module_name}={path}")
        except Exception as exc:
            print(f"{prefix} {module_name}=IMPORT_ERROR {exc}")


def assert_import_sources() -> None:
    if not VENDORED_VERL.is_dir():
        raise RuntimeError(f"vendored verl directory missing: {VENDORED_VERL}")

    verl_path = _module_path("verl")
    if verl_path is None or not str(verl_path).startswith(str(VENDORED_VERL.resolve())):
        raise RuntimeError(f"wrong verl import source: {verl_path}; expected under {VENDORED_VERL}")

    env_path = _module_path("skill_alpha_env")
    if env_path is None or not str(env_path).startswith(str(SRC_ROOT.resolve())):
        raise RuntimeError(f"wrong skill_alpha_env import source: {env_path}; expected under {SRC_ROOT}")

    rl_path = _module_path("skill_alpha_rl")
    rl_root = SRC_ROOT / "skill_alpha_rl"
    if rl_path is None or not str(rl_path).startswith(str(rl_root.resolve())):
        raise RuntimeError(f"wrong skill_alpha_rl import source: {rl_path}; expected under {rl_root}")

    required_files = [
        VENDORED_VERL / "trainer" / "main_ppo.py",
        VENDORED_VERL / "trainer" / "fsdp_sft_trainer.py",
        VENDORED_VERL / "trainer" / "config" / "ppo_trainer.yaml",
        VENDORED_VERL / "trainer" / "config" / "sft_trainer.yaml",
    ]
    missing = [str(path) for path in required_files if not path.exists()]
    if missing:
        raise RuntimeError("required vendored verl files missing: " + ", ".join(missing))


def main() -> None:
    configure_imports()
    report_import_sources()
    assert_import_sources()
    print("[SkillAlphaImport] CHECK_OK")


if __name__ == "__main__":
    main()
