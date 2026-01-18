#!/usr/bin/env python3
import argparse
import copy
import importlib.util
import sys
import types
from pathlib import Path
from typing import Tuple

import numpy as np
import onnx
import onnxruntime as ort


def _ensure_repo_on_path() -> Path:
    """Walk parents to locate the repo root and push it to sys.path."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        legged_gym_dir = parent / "legged_gym"
        rsl_rl_dir = parent / "rsl_rl"
        if legged_gym_dir.is_dir() and rsl_rl_dir.is_dir():
            repo_root = parent
            rsl_rl_pkg_dir = parent / "rsl_rl"
            for candidate in (repo_root, legged_gym_dir, rsl_rl_pkg_dir):
                if candidate.is_dir() and str(candidate) not in sys.path:
                    sys.path.insert(0, str(candidate))
            return repo_root
    raise RuntimeError("Failed to locate project root containing 'legged_gym' and 'rsl_rl'.")


REPO_ROOT = _ensure_repo_on_path()
ENVS_DIR = (REPO_ROOT / "legged_gym" / "legged_gym" / "envs").resolve()

try:  # noqa: E402
    from legged_gym.envs import task_registry  # type: ignore
except ModuleNotFoundError as exc:  # noqa: E402
    if exc.name == "isaacgym":
        task_registry = None
    else:
        raise

import torch  # noqa: E402
try:  # noqa: E402
    from torch.onnx import _constants as torch_onnx_constants
except Exception:  # noqa: E402
    torch_onnx_constants = None
from rsl_rl.modules import (  # noqa: E402
    ActorCritic,
    ActorCriticRecurrent,
    HIMActorCritic,
)

POLICY_CLASS_MAP = {
    "ActorCritic": ActorCritic,
    "ActorCriticRecurrent": ActorCriticRecurrent,
    "HIMActorCritic": HIMActorCritic,
}

TASK_CONFIG_MAP = {
    "go2": ("legged_gym/legged_gym/envs/go2/go2_config.py", "GO2RoughCfg", "GO2RoughCfgPPO"),
    "lite3": ("legged_gym/legged_gym/envs/lite3/lite3_config.py", "LITE3RoughCfg", "LITE3RoughCfgPPO"),
}


class ActorPolicyModule(torch.nn.Module):
    """Wraps a deterministic actor for export."""

    def __init__(self, actor: torch.nn.Module):
        super().__init__()
        self.actor = copy.deepcopy(actor)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(obs)


class HIMPolicyModule(torch.nn.Module):
    """Wraps HIM estimator + actor into a single module."""

    def __init__(self, actor_critic: HIMActorCritic):
        super().__init__()
        self.num_one_step_obs = actor_critic.num_one_step_obs
        self.estimator = copy.deepcopy(actor_critic.estimator)
        self.actor = copy.deepcopy(actor_critic.actor)

    def forward(self, obs_history: torch.Tensor) -> torch.Tensor:
        vel, latent = self.estimator(obs_history)
        obs_curr = obs_history[:, : self.num_one_step_obs]
        return self.actor(torch.cat((obs_curr, vel, latent), dim=-1))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert PPO checkpoint to ONNX.")
    parser.add_argument("--checkpoint", type=str, default="model_1900.pt", help="Path to PPO checkpoint.")
    parser.add_argument("--output", type=str, default="policy.onnx", help="Output ONNX file path.")
    parser.add_argument("--task", type=str, default="go2", help="Registered task name (e.g. go2, lite3).")
    parser.add_argument("--device", type=str, default="cpu", help="Torch device used for export.")
    parser.add_argument("--batch", type=int, default=1, help="Dummy batch size for export.")
    parser.add_argument(
        "--opset",
        type=int,
        default=18,
        help="ONNX opset version (clamped to the range supported by the current torch build).",
    )
    return parser.parse_args()


def _install_env_namespace():
    if "legged_gym.envs" not in sys.modules:
        envs_pkg = types.ModuleType("legged_gym.envs")
        envs_pkg.__path__ = [str(ENVS_DIR)]
        sys.modules["legged_gym.envs"] = envs_pkg


def _load_cfgs(task: str):
    if task_registry is not None:
        return task_registry.get_cfgs(task)
    rel_path, env_cls_name, train_cls_name = TASK_CONFIG_MAP.get(task, (None, None, None))
    if rel_path is None:
        raise ValueError(f"Task '{task}' is not in TASK_CONFIG_MAP.")
    cfg_path = (REPO_ROOT / rel_path).resolve()
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    _install_env_namespace()
    spec = importlib.util.spec_from_file_location(f"{task}_config_module", cfg_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load config spec from {cfg_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    env_cfg = getattr(module, env_cls_name)()
    train_cfg = getattr(module, train_cls_name)()
    env_cfg.seed = train_cfg.seed
    return env_cfg, train_cfg


def _object_to_dict(obj) -> dict:
    data = {}
    for key in dir(obj):
        if key.startswith("_"):
            continue
        value = getattr(obj, key)
        if callable(value):
            continue
        data[key] = value
    return data


def _build_actor_critic(task: str) -> Tuple[torch.nn.Module, int]:
    env_cfg, train_cfg = _load_cfgs(task)
    policy_cfg = _object_to_dict(train_cfg.policy)
    policy_name = train_cfg.runner.policy_class_name
    policy_class = POLICY_CLASS_MAP.get(policy_name)
    if policy_class is None:
        raise ValueError(f"Unsupported policy class: {policy_name}")

    num_actor_obs = env_cfg.env.num_observations
    num_one_step_obs = getattr(env_cfg.env, "num_one_step_observations", num_actor_obs)
    num_critic_obs = env_cfg.env.num_privileged_obs or num_actor_obs
    num_actions = env_cfg.env.num_actions

    if policy_name == "HIMActorCritic":
        actor_critic = policy_class(
            num_actor_obs,
            num_critic_obs,
            num_one_step_obs,
            num_actions,
            **policy_cfg,
        )
        actor_critic.num_one_step_obs = num_one_step_obs
    else:
        actor_critic = policy_class(
            num_actor_obs,
            num_critic_obs,
            num_actions,
            **policy_cfg,
        )
        actor_critic.num_one_step_obs = num_one_step_obs
    return actor_critic, num_actor_obs


def _load_checkpoint(path: Path, task: str, device: torch.device) -> Tuple[torch.nn.Module, int]:
    actor_critic, num_actor_obs = _build_actor_critic(task)
    checkpoint = torch.load(path, map_location=device)
    state_dict = checkpoint["model_state_dict"]
    actor_critic.load_state_dict(state_dict)
    actor_critic.to(device)
    actor_critic.eval()
    return actor_critic, num_actor_obs


def _prepare_export_module(actor_critic: torch.nn.Module) -> torch.nn.Module:
    if isinstance(actor_critic, HIMActorCritic):
        module = HIMPolicyModule(actor_critic)
    else:
        module = ActorPolicyModule(actor_critic.actor)
    module.eval()
    return module


def _resolve_opset_version(requested: int) -> int:
    """Clamp requested opset to PyTorch's supported range if available."""
    if torch_onnx_constants is None:
        return requested
    min_supported = getattr(torch_onnx_constants, "ONNX_MIN_OPSET", requested)
    max_supported = getattr(torch_onnx_constants, "ONNX_MAX_OPSET", requested)
    if requested < min_supported:
        print(
            f"Requested opset {requested} is below the minimum supported ({min_supported}); "
            f"using {min_supported} instead."
        )
        return min_supported
    if requested > max_supported:
        print(
            f"Requested opset {requested} exceeds the maximum supported ({max_supported}) "
            f"for torch {torch.__version__}; using {max_supported} instead."
        )
        return max_supported
    return requested


def _export_and_validate(module: torch.nn.Module, dummy_input: torch.Tensor, output_path: Path, opset: int) -> Tuple[float, float]:
    torch.onnx.export(
        module,
        dummy_input,
        output_path,
        input_names=["obs_history"],
        output_names=["actions"],
        opset_version=opset,
        dynamic_axes={"obs_history": {0: "batch"}, "actions": {0: "batch"}},
    )
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)

    ort_sess = ort.InferenceSession(str(output_path))
    ort_inputs = {ort_sess.get_inputs()[0].name: dummy_input.detach().cpu().numpy()}
    ort_output = ort_sess.run(None, ort_inputs)[0]
    torch_output = module(dummy_input).detach().cpu().numpy()

    abs_diff = np.abs(torch_output - ort_output)
    return float(np.max(abs_diff)), float(np.mean(abs_diff))


def main():
    args = parse_args()
    device = torch.device(args.device)
    opset_version = _resolve_opset_version(args.opset)

    ckpt_path = Path(args.checkpoint).expanduser()
    if not ckpt_path.is_absolute():
        ckpt_path = Path.cwd() / ckpt_path
    ckpt_path = ckpt_path.resolve()
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    output_path = Path(args.output).expanduser()
    if not output_path.is_absolute():
        output_path = Path.cwd() / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Loading checkpoint from {ckpt_path}")
    actor_critic, num_obs = _load_checkpoint(ckpt_path, args.task, device)

    print(f"[2/4] Building exportable module for {actor_critic.__class__.__name__}")
    export_module = _prepare_export_module(actor_critic).to(device)

    dummy_input = torch.randn(args.batch, num_obs, dtype=torch.float32, device=device)
    print(
        f"[3/4] Exporting to ONNX ({output_path}) with dummy input shape {tuple(dummy_input.shape)} "
        f"and opset {opset_version}"
    )
    max_diff, mean_diff = _export_and_validate(export_module, dummy_input, output_path, opset_version)

    print("[4/4] ONNX export complete and verified.")
    print(f"Max abs diff:  {max_diff:.3e}")
    print(f"Mean abs diff: {mean_diff:.3e}")


if __name__ == "__main__":
    main()
