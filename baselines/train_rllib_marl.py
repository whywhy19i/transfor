"""
Utility script to launch RLlib-based MARL baselines (MAPPO/HAPPO/PP0/QMIX/VDN).

Example:
    python baselines/train_rllib_marl.py --algo mappo --data-source SD2 --data-names 10x5+mix \
        --num-workers 1 --train-iters 5

This script only sets up the training loop; heavy dependencies such as `ray[rllib]`
are imported lazily so the repository remains usable without them.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np

# Ensure project-wide params parser does not consume our CLI arguments.
import sys

_RAW_ARGV = sys.argv[:]
sys.argv = [sys.argv[0]]

from baselines.rllib_multi_agent_env import RESOURCE_ID, SCHEDULER_ID, SchedulerResourceEnv

sys.argv = _RAW_ARGV

import yaml


def _load_yaml_with_includes(path: str | Path) -> Dict:
    path = Path(path)
    visited = set()

    def _load(p: Path) -> Dict:
        if p in visited:
            return {}
        visited.add(p)
        with p.open() as fh:
            data = yaml.safe_load(fh) or {}
        includes = data.pop("include", []) or []
        merged: Dict = {}
        for inc in includes:
            inc_path = (p.parent / inc).resolve()
            merged.update(_load(inc_path))
        merged.update(data)
        return merged

    return _load(path.resolve())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train RLlib MARL baselines on FJSP-DR.")
    parser.add_argument("--config-path", type=str, default="config/train/sd2_mix_hierarchical.yaml",
                        help="YAML config used to mirror environment metadata (supports include).")
    parser.add_argument("--algo", type=str, default="mappo",
                        choices=["mappo", "happo", "ppo", "qmix", "vdn"],
                        help="RLlib algorithm to launch.")
    parser.add_argument("--data-source", type=str, default="SD2",
                        help="Dataset source folder under data/.")
    parser.add_argument("--data-names", type=str, nargs="+", default=["10x5+mix"],
                        help="Dataset names (relative to data/<source>/).")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--num-workers", type=int, default=0,
                        help="Number of rollout workers.")
    parser.add_argument("--train-iters", type=int, default=10,
                        help="Number of RLlib training iterations to run.")
    parser.add_argument("--num-envs-per-worker", type=int, default=1,
                        help="Vector envs per worker.")
    parser.add_argument("--framework", type=str, default="torch",
                        choices=["torch", "tf2"], help="RLlib deep learning backend.")
    parser.add_argument("--stop-timesteps", type=int, default=0,
                        help="Optional additional stop criterion.")
    parser.add_argument("--env-shuffle", action="store_true",
                        help="Shuffle dataset instances each episode.")
    parser.add_argument("--cpu", type=int, default=None,
                        help="Optional total CPUs to reserve when calling ray.init.")
    parser.add_argument("--gpu", type=float, default=None,
                        help="Optional number of GPUs to reserve.")
    return parser.parse_args()


def build_policy_specs(env: SchedulerResourceEnv):
    from ray.rllib.policy.policy import PolicySpec

    policies: Dict[str, PolicySpec] = {
        SCHEDULER_ID: PolicySpec(
            observation_space=env.observation_space_dict[SCHEDULER_ID],
            action_space=env.action_space_dict[SCHEDULER_ID],
            config={},
        ),
        RESOURCE_ID: PolicySpec(
            observation_space=env.observation_space_dict[RESOURCE_ID],
            action_space=env.action_space_dict[RESOURCE_ID],
            config={},
        ),
    }

    def policy_mapping_fn(agent_id: str, *args, **kwargs) -> str:
        return agent_id if agent_id in policies else SCHEDULER_ID

    return policies, policy_mapping_fn


def build_algorithm_config(algo: str, env_config: Dict, policies, mapping_fn, framework: str,
                           num_workers: int, num_envs_per_worker: int):
    from ray.rllib.algorithms.ppo import PPOConfig

    algo_lower = algo.lower()
    if algo_lower == "mappo":
        try:
            from ray.rllib.algorithms.mappo import MAPPOConfig
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("MAPPO unavailable in current RLlib version.") from exc
        config = MAPPOConfig()
    elif algo_lower == "happo":
        try:
            from ray.rllib.algorithms.happo import HAPPOConfig
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("HAPPO unavailable in current RLlib version.") from exc
        config = HAPPOConfig()
    elif algo_lower == "ppo":
        config = PPOConfig()
    elif algo_lower == "qmix":
        from ray.rllib.algorithms.qmix import QMixConfig
        config = QMixConfig()
    elif algo_lower == "vdn":
        from ray.rllib.algorithms.vdn import VDNConfig
        config = VDNConfig()
    else:  # pragma: no cover
        raise ValueError(f"Unsupported algorithm: {algo}")

    config = (
        config
        .environment(env=SchedulerResourceEnv, env_config=env_config)
        .framework(framework)
        .rollouts(num_rollout_workers=num_workers, num_envs_per_worker=num_envs_per_worker)
    )

    # Multi-agent configuration
    config = config.multi_agent(
        policies=policies,
        policy_mapping_fn=mapping_fn,
        policies_to_train=list(policies.keys()),
    )

    if algo_lower in {"qmix", "vdn"}:
        # Warn users about heterogeneous spaces.
        obs_dims = {pid: policies[pid].observation_space.shape for pid in policies}
        act_dims = {pid: policies[pid].action_space.n for pid in policies}
        if len(set(obs_dims.values())) > 1 or len(set(act_dims.values())) > 1:
            raise RuntimeError(
                "QMIX/VDN require homogeneous agent spaces. "
                "The scheduler-resource wrapper exposes heterogeneous action spaces; "
                "please supply a compatible environment or modify the policy mapping."
            )

    return config


def main():
    args = parse_args()
    import ray
    from ray.tune.registry import register_env

    config_yaml = _load_yaml_with_includes(args.config_path)

    data_source = args.data_source or config_yaml.get("data_source", "SD2")
    data_names = args.data_names
    if data_names == ["10x5+mix"] and config_yaml.get("test_data"):
        data_names = config_yaml["test_data"]
    env_config = {
        "data_source": data_source,
        "data_names": data_names,
        "seed": args.seed,
        "shuffle_instances": bool(args.env_shuffle),
        "action_mode": config_yaml.get("action_mode", "jm_auto_res"),
        "enable_dynamic_resource": bool(config_yaml.get("enable_dynamic_resource", True)),
        "enable_job_movement": bool(config_yaml.get("enable_job_movement", True)),
        "num_dynamic_resources": int(config_yaml.get("num_dynamic_resources", 3)),
        "resource_init_positions": list(config_yaml.get("resource_init_positions", [1, 3, 5])),
        "resource_move_base": float(config_yaml.get("resource_move_base", 5.0)),
        "resource_move_linear": float(config_yaml.get("resource_move_linear", 2.0)),
        "hierarchical_mode": bool(config_yaml.get("hierarchical_mode", True)),
        "enable_resource_decision": bool(config_yaml.get("enable_resource_decision", True)),
        "resource_reward_coef": float(config_yaml.get("resource_reward_coef", 0.0)),
        "resource_adv_mix_coef": float(config_yaml.get("resource_adv_mix_coef", 0.0)),
        "resource_action_penalty": float(config_yaml.get("resource_action_penalty", 0.0)),
        "resource_extra_global_feats": int(config_yaml.get("resource_extra_global_feats", 0)),
        "resource_curriculum": bool(config_yaml.get("resource_curriculum", False)),
        "resource_curriculum_warmup": int(config_yaml.get("resource_curriculum_warmup", 0)),
        "disable_res_min_arrival_in_pairs": bool(config_yaml.get("disable_res_min_arrival_in_pairs", False)),
    }

    # Build a temporary environment to obtain spaces for policy specs.
    temp_env = SchedulerResourceEnv(env_config)
    policies, mapping_fn = build_policy_specs(temp_env)
    temp_env.reset()
    temp_env = None  # release resources

    register_env("FJSP-SR", lambda cfg: SchedulerResourceEnv(cfg))

    ray_init_kwargs = {}
    if args.cpu is not None:
        ray_init_kwargs["num_cpus"] = args.cpu
    if args.gpu is not None:
        ray_init_kwargs["num_gpus"] = args.gpu
    ray.init(**ray_init_kwargs)

    config = build_algorithm_config(
        args.algo,
        env_config,
        policies,
        mapping_fn,
        args.framework,
        args.num_workers,
        args.num_envs_per_worker,
    )

    algo = config.build()

    stop_iters = int(args.train_iters)
    stop_timesteps = int(args.stop_timesteps)

    timesteps = 0
    for i in range(stop_iters):
        result = algo.train()
        timesteps = result.get("timesteps_total", timesteps)
        print(f"[Iter {i+1}] episode_reward_mean={result.get('episode_reward_mean'):.3f}, "
              f"timesteps_total={timesteps}")
        if stop_timesteps and timesteps >= stop_timesteps:
            break

    algo.save("rllib_marl_checkpoint")
    ray.shutdown()


if __name__ == "__main__":
    main()
