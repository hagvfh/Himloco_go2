# Repository Guidelines

## Project Structure & Module Organization
The repo centers on `legged_gym/`, which contains the simulator/training package (`envs`, `scripts`, `utils`) and the hardware deployment utilities under `deploy/deploy_real`. Policy checkpoints and videos should live in `legged_gym/logs/` rather than polluting source directories. Reinforcement-learning algorithms are packaged independently in `rsl_rl/`; install or edit them there so they remain reusable across robots. Visual references sit in `assets/`. Keep new configs next to their runtime consumers (e.g., additional Go2 YAML files under `legged_gym/deploy/deploy_real/configs`).

## Build, Test, and Development Commands
- `cd rsl_rl && pip install -e .` — register the PPO/A2C components for local editing.
- `cd legged_gym && pip install -e .` — install the gym package, env configs, and CLI scripts.
- `python legged_gym/legged_gym/scripts/train.py --task go2` — launch training with Isaac Gym.
- `python legged_gym/legged_gym/scripts/play.py --task go2 --resume` — roll out the latest checkpoint headlessly.
- `python legged_gym/deploy/deploy_real/deploy_real_go2.py <iface> configs/go2.yaml` — stream policies to a Unitree Go2.

## Coding Style & Naming Conventions
Write Python with 4-space indentation, 120-character lines, and module-level docstrings mirroring the upstream `legged_gym` style. Prefer `snake_case` for functions/variables, `CamelCase` for classes, and descriptive script names like `deploy_real_go2.py`. Keep configuration files in lowercase hyphenated names. Run `python -m black .` and `python -m isort .` before submitting when touching shared modules to keep imports and formatting consistent.

## Testing Guidelines
There is no standalone test harness, so treat training rollouts as integration tests. Always run a short `train.py` session to verify convergence trends, record stats in `legged_gym/logs`, and replay with `play.py` to confirm determinism. For deployment changes, dry-run `deploy_real_go2.py` against a simulator interface before connecting to hardware. Capture terminal output or reward plots in PRs for traceability.

## Commit & Pull Request Guidelines
Recent commits (`Update README.md`, `Remove A1/Go1/AlienGo`) show a concise, imperative mood—follow that pattern and keep the first line under 72 characters. Each PR should describe the motivation, list the commands used for validation, reference related GitHub issues, and attach screenshots or short clips when modifying policies or deployment behavior. Request review from both simulation and deployment owners whenever changes span packages.

## Deployment & Configuration Tips
Network adapters are passed to `deploy_real_go2.py` verbatim; verify interface names via `ip addr`. Machine-specific gains live in `config.py` and per-robot YAML files—copy `configs/go2.yaml` when introducing variants rather than editing it in place. Store sensitive credentials outside the repo and load them via environment variables consumed inside deployment scripts.
