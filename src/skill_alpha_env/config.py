from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def load_dotenv(path: str | Path = ".env", override: bool = False) -> None:
    """Load a minimal KEY=VALUE .env file without adding a dependency."""
    env_path = Path(path)
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if override or key not in os.environ:
            os.environ[key] = value


@dataclass(frozen=True)
class Settings:
    openai_base_url: str
    openai_api_key: str
    skill_update_model: str
    transition_verifier_model: str
    cl_bench_path: str
    spreadsheet_bench_tar: str
    tau2_domains_dir: str
    smoke_artifact_dir: str


def get_settings(env_path: str | Path = ".env") -> Settings:
    load_dotenv(env_path)
    return Settings(
        openai_base_url=os.environ.get("OPENAI_BASE_URL", "").rstrip("/"),
        openai_api_key=os.environ.get("OPENAI_API_KEY", ""),
        skill_update_model=os.environ.get("SKILL_UPDATE_MODEL", ""),
        transition_verifier_model=os.environ.get("TRANSITION_VERIFIER_MODEL", ""),
        cl_bench_path=os.environ.get(
            "CL_BENCH_PATH",
            "/datasets/cl_bench/CL-bench.jsonl",
        ),
        spreadsheet_bench_tar=os.environ.get(
            "SPREADSHEET_BENCH_TAR",
            "/datasets/spreadsheetbench/data/spreadsheetbench_verified_400.tar.gz",
        ),
        tau2_domains_dir=os.environ.get(
            "TAU2_DOMAINS_DIR",
            "/datasets/tau2-bench/data/tau2/domains",
        ),
        smoke_artifact_dir=os.environ.get(
            "SMOKE_ARTIFACT_DIR",
            "/outputs/skill-alpha/smoke",
        ),
    )
