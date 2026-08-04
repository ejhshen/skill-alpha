from __future__ import annotations

import os
from pathlib import Path

import hydra
import ray
from omegaconf import OmegaConf

from skill_alpha_rl.bootstrap import configure_imports, report_import_sources

configure_imports()

from verl.trainer.constants_ppo import get_ppo_ray_runtime_env
from verl.trainer.main_ppo import TaskRunner as VerlTaskRunner
from verl.utils.device import auto_set_device

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VERL_CONFIG_DIR = str(PROJECT_ROOT / "verl" / "trainer" / "config")


@hydra.main(
    config_path=VERL_CONFIG_DIR,
    config_name="ppo_trainer",
    version_base=None,
)
def main(config):
    """Skill-Alpha GRPO entrypoint using the project-local vendored verl."""
    configure_imports()
    auto_set_device(config)
    print(f"[SkillAlphaRL] Loading PPO config from {VERL_CONFIG_DIR}/ppo_trainer.yaml")
    run_ppo(config)


def _runtime_env_with_project_path(config):
    default_runtime_env = get_ppo_ray_runtime_env()
    ray_kwargs = config.ray_kwargs.get("ray_init", {})
    runtime_env_kwargs = ray_kwargs.get("runtime_env", {})
    runtime_env = OmegaConf.merge(default_runtime_env, runtime_env_kwargs)

    env_vars = dict(runtime_env.get("env_vars", {}))
    project_pythonpath = os.environ.get("PYTHONPATH", "")
    env_vars["PYTHONPATH"] = project_pythonpath
    env_vars["SKILL_ALPHA_ROOT"] = os.environ.get("SKILL_ALPHA_ROOT", str(PROJECT_ROOT))
    for key in (
        "OPENAI_BASE_URL",
        "OPENAI_API_KEY",
        "SKILL_ALPHA_RL_WORKER_BASE_URL",
        "SKILL_ALPHA_RL_WORKER_API_KEY",
        "SKILL_ALPHA_RL_CACHE_ROOT",
        "SKILL_ALPHA_RL_REWARD_MODE",
        "SKILL_ALPHA_RL_WORKER_MODEL",
        "TRANSITION_VERIFIER_MODEL",
        "CL_BENCH_JUDGE_MODEL",
        "CL_BENCH_FALLBACK_JUDGE_MODELS",
        "TAU2_NL_ASSERTION_MODEL",
        "TAU2_USER_MODEL",
        "CL_BENCH_PATH",
        "SPREADSHEET_BENCH_TAR",
        "SPREADSHEET_ROOT",
        "SPREADSHEET_ACTION_TIMEOUT_SEC",
        "SPREADSHEET_MAX_TURNS",
        "TAU2_REPO_ROOT",
        "TAU2_SRC",
        "TAU2_DOMAINS_DIR",
        "TAU2_MAX_STEPS",
        "SKILL_ALPHA_RL_EXPERIENCE_EVAL_WORKERS",
        "SKILL_ALPHA_RL_EVAL_TASK_TIMEOUT_SEC",
        "SKILL_ALPHA_MAX_SKILL_CHARS",
        "OPENAI_MAX_RETRIES",
        "OPENAI_MAX_RETRY_SLEEP_SEC",
    ):
        if os.environ.get(key):
            env_vars[key] = os.environ[key]
    runtime_env["env_vars"] = env_vars
    return OmegaConf.create({**ray_kwargs, "runtime_env": runtime_env})


def run_ppo(config) -> None:
    configure_imports()
    report_import_sources("[SkillAlphaRLImport]")
    if not ray.is_initialized():
        ray_init_kwargs = _runtime_env_with_project_path(config)
        runtime_env_keys = sorted(dict(ray_init_kwargs.get("runtime_env", {})).keys())
        env_var_keys = sorted(dict(ray_init_kwargs.get("runtime_env", {}).get("env_vars", {})).keys())
        print(
            "[SkillAlphaRL] ray init configured "
            f"runtime_env_keys={runtime_env_keys} env_var_keys={env_var_keys}"
        )
        ray.init(**OmegaConf.to_container(ray_init_kwargs))

    runner = ray.remote(num_cpus=1)(SkillAlphaTaskRunner).remote()
    ray.get(runner.run.remote(config))


class SkillAlphaTaskRunner(VerlTaskRunner):
    def run(self, config):
        configure_imports()
        report_import_sources("[SkillAlphaRLTaskRunnerImport]")
        return super().run(config)


if __name__ == "__main__":
    main()
