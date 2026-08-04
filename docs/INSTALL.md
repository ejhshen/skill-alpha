# Installation

## Container

Skill-Alpha uses a project-owned copy of verl and the SGLang verl application
image.

```bash
docker pull verlai/verl:sgl055.latest
docker create --runtime=nvidia --gpus all --net=host --shm-size=10g \
  --cap-add=SYS_ADMIN \
  -v /path/to/skill-alpha:/workspace/skill-alpha \
  -v /path/to/models:/models \
  -v /path/to/datasets:/datasets \
  -v /path/to/outputs:/outputs \
  --name skill-alpha verlai/verl:sgl055.latest sleep infinity
docker start skill-alpha
```

The repository, models, datasets, and outputs use separate mounts.

## Editable install

```bash
docker exec -it skill-alpha bash
cd /workspace/skill-alpha
pip3 install --no-deps -e .
bash training/check_imports.sh
```

`training/check_imports.sh` must report that `verl`, `skill_alpha_rl`, and
`skill_alpha_env` all resolve under `/workspace/skill-alpha`. If it reports an
installed system verl, stop before training.

## Benchmark packages

Install CL-Bench, SpreadsheetBench, and tau2-bench, then configure their source
and data paths through `.env`.
