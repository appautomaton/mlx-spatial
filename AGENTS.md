# AGENTS.md

`mlx-spatial` is our inference-only, Torch-free MLX library for 3D and spatial
models on Apple Silicon, bundled with our native C++/Metal `SpatialKit`
exporter. Before changing pipeline contracts or packaging rules, read
`docs/architecture.md` and `docs/development.md`. Keep agent guidance in this
file rather than creating a `CLAUDE.md`.

## Zero Torch and clean public metadata

We never add `torch`, `torchvision`, CUDA, or PyTorch parity harnesses to
`pyproject.toml`, `uv.lock`, runtime modules, or tests. When an upstream model
ships a `.pt` checkpoint, we read it straight from disk through our restricted
Torch-free ZIP loader in `src/mlx_spatial/torch_checkpoint.py`.

We also keep root `pyproject.toml` and `uv.lock` pointing exclusively at public
PyPI packages. Putting a local filesystem path under `[tool.uv.sources]` in the
root `pyproject.toml` breaks `uv run` and `uv sync` on GitHub Actions and on
any external contributor's machine whenever `uv` verifies lockfile metadata.

## Local M5 Max development via `.local-dev/`

Public releases pin PyPI `mlx` (`mlx>=0.32.5,<0.34`). On this Apple M5 Max
machine, we run our locally compiled MLX checkout
(`../../../ai-frameworks/mlx-local/mlx`, which tracks `0.33.0.dev0` and
includes upstream's INT8 NAX `quantized_matmul`) through a gitignored overlay
project at `.local-dev/pyproject.toml`:

```bash
uv run --project .local-dev pytest -q
# Or keep it active for the current shell:
export UV_PROJECT=.local-dev
uv run pytest -q
```

`.local-dev/` installs both `mlx-spatial` and `mlx-local/mlx` in editable mode
with its own isolated lockfile and virtual environment. We exclude `.local-dev/`
in `.gitignore`, in `pyproject.toml`'s sdist rules, and in
`scripts/packaging/check_release_artifacts.py` so it never leaks into Git or a
release archive.

Write model code against standard MLX ops (`mx.quantize`, `mx.quantized_matmul`,
`mx.fast.scaled_dot_product_attention`) so the same implementation runs on PyPI
`mlx` and picks up M5 Max INT8 NAX automatically on our local build. Do not add
dependencies on the stale `mlx-nax-int` extension.

## Model weights and symlinks

We store durable local checkpoints outside Git under
`/Users/ac/dev/ai/models/spatial/<family_snake_case>/<variant>` and catalog
them in `/Users/ac/dev/ai/models/spatial/README.md`. Inside this repository,
`weights/` stays a real ignored directory containing per-model symlinks. Do not
replace `weights/` itself with a single symlink, because `weights/` with a
trailing slash in `.gitignore` ignores directories only.

To avoid redundant SSD wear and duplicate multi-gigabyte copies, we stream
official checkpoints at load time and cast or quantize layer by layer in memory
whenever the model allows it.

## Active and legacy pipelines

We actively develop `TRELLIS.2` + `SpatialKit`, `Pixal3D`, `SAM3D` (keeping the
8-bit local bundle for occluded real-world scenes), and our incoming `VGGT-Ω`
pipeline (`facebook/VGGT-Omega`) for multi-view and dynamic scene geometry.

`LiTo`, `MapAnything`, and `HY-WorldMirror 2.0` are legacy pipelines. We keep
their inference code and synthetic contract tests passing, and we do not add
new features or store their weights locally.

## Scratch files and release checks

Put temporary test caches and scratch files under a task-specific temp folder
using `MLX_SPATIAL_TEST_SCRATCH`, `PYTHONPYCACHEPREFIX`, and `pytest --basetemp`,
leaving `outputs/` for user-requested inference runs. Before committing or
cutting a release, run `scripts/packaging/check_release_artifacts.py --git-hygiene`
(and check the built wheel and sdist with the same script). When porting a new
spatial model, read `.agents/skills/port-spatial-model-to-mlx/SKILL.md` first.
