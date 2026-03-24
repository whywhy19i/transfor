"""
RLlib multi-agent wrapper for the FJSP dynamic-resource environment.

This wrapper exposes two cooperative agents:
  - ``scheduler`` selects the (job, machine) pair via a flattened discrete action.
  - ``resource`` optionally selects the dynamic resource when required.

The environment follows a turn-based interaction pattern:
 1. ``scheduler`` receives the global flattened observation (same as DANIEL PPO).
 2. If the chosen operation requires a resource and the environment allows
    external assignments, the wrapper requests an action from ``resource`` using
    a dedicated observation vector (mirrors the evaluation helper used in
    ``test_trained_model.py``).
 3. Once both decisions are available, the underlying environment advances one
    step and the next observation for ``scheduler`` is produced.

The implementation only relies on RLlib at runtime; importing this module does
not require ``ray`` to be installed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from baselines.rl_env import FJSPDataset, flatten_state, _tensor_to_numpy
from baselines.priority_utils import _build_same_op_env, _set_env_initial_data
from common_utils import setup_seed
from data_utils import assemble_metadata, build_dynamic_resource_payload, load_data_from_files

try:  # RLlib is optional at import time
    from ray.rllib.env.multi_agent_env import MultiAgentEnv
except ImportError:  # pragma: no cover - allow optional dependency
    class MultiAgentEnv:  # type: ignore
        """Fallback stub so the module can be imported without RLlib installed."""
        pass

try:  # Prefer gymnasium if available
    import gymnasium as gym
except ImportError:  # pragma: no cover
    import gym


SCHEDULER_ID = "scheduler"
RESOURCE_ID = "resource"


def _load_dataset(data_source: str, data_names: Sequence[str]) -> FJSPDataset:
    job_lengths: List[np.ndarray] = []
    op_pts: List[np.ndarray] = []
    meta_info: List[Optional[Dict[str, np.ndarray]]] = []

    for name in data_names:
        directory = f"./data/{data_source}/{name}"
        jl, opt, meta = load_data_from_files(directory)
        if not jl:
            raise FileNotFoundError(f"No instances found under {directory}")
        job_lengths.extend(jl)
        op_pts.extend(opt)
        meta_info.extend(meta)

    dataset_name = "+".join(data_names)
    return FJSPDataset(job_lengths, op_pts, meta_info, dataset_name)


def _mask_or_default(mask: Optional[np.ndarray], size: int) -> np.ndarray:
    if mask is None:
        return np.ones(size, dtype=np.float32)
    if mask.ndim == 2:
        mask = mask.reshape(mask.shape[0], -1)
    flat = mask.reshape(-1).astype(np.float32)
    if flat.size != size:
        return np.ones(size, dtype=np.float32)
    if np.sum(flat) <= 0:
        return np.ones(size, dtype=np.float32)
    return flat


@dataclass
class SchedulerStep:
    job_idx: int
    machine_idx: int
    op_idx: int
    requires_resource: bool


class SchedulerResourceEnv(MultiAgentEnv):
    """Two-agent cooperative environment for RLlib/MARLlib style algorithms."""

    def __init__(self, env_config: Dict):
        self.env_config = dict(env_config)
        data_source: str = self.env_config.get("data_source", "SD2")
        data_names: Sequence[str] = self.env_config.get("data_names", ["10x5+mix"])
        self.dataset = _load_dataset(data_source, data_names)

        self.seed: int = int(self.env_config.get("seed", 0))
        self.shuffle_instances: bool = bool(self.env_config.get("shuffle_instances", True))
        self.rng = np.random.default_rng(self.seed)
        setup_seed(self.seed)

        self.instance_order = list(range(self.dataset.num_instances))
        self.instance_cursor = 0

        # Runtime variables
        self.current_env = None
        self.current_state = None
        self.current_instance_index: Optional[int] = None
        self.pending_step: Optional[SchedulerStep] = None
        self.awaiting_resource: bool = False

        # Derive static dimensions
        self.n_jobs = self.dataset.n_jobs
        self.n_machines = self.dataset.n_machines

        # Observation/action spaces
        scheduler_obs_dim = None
        resource_obs_dim = 0

        # Build a dummy instance to infer observation sizes
        env, state = self._build_instance(0)
        scheduler_obs = self._build_scheduler_obs(state)
        scheduler_obs_dim = scheduler_obs["obs"].shape[0]
        resource_obs = self._build_resource_obs(env, state, job_idx=0, mch_idx=0)
        resource_obs_dim = resource_obs.shape[0] if resource_obs is not None else 1

        scheduler_action_dim = self.n_jobs * self.n_machines
        num_resources = max(int(getattr(env, "num_resources", 0)), 1)

        self.observation_space: Dict[str, gym.Space] = {
            SCHEDULER_ID: gym.spaces.Dict(
                {
                    "obs": gym.spaces.Box(-np.inf, np.inf, shape=(scheduler_obs_dim,), dtype=np.float32),
                    "action_mask": gym.spaces.Box(0.0, 1.0, shape=(scheduler_action_dim,), dtype=np.float32),
                }
            )
        }
        self.action_space: Dict[str, gym.Space] = {
            SCHEDULER_ID: gym.spaces.Discrete(scheduler_action_dim)
        }

        if getattr(env, "num_resources", 0) > 0:
            self.observation_space[RESOURCE_ID] = gym.spaces.Dict(
                {
                    "obs": gym.spaces.Box(-np.inf, np.inf, shape=(resource_obs_dim,), dtype=np.float32),
                    "action_mask": gym.spaces.Box(0.0, 1.0, shape=(num_resources,), dtype=np.float32),
                }
            )
            self.action_space[RESOURCE_ID] = gym.spaces.Discrete(num_resources)
        else:
            self.observation_space[RESOURCE_ID] = gym.spaces.Dict(
                {
                    "obs": gym.spaces.Box(-np.inf, np.inf, shape=(1,), dtype=np.float32),
                    "action_mask": gym.spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32),
                }
            )
            self.action_space[RESOURCE_ID] = gym.spaces.Discrete(1)

        # Clean up dummy env/state
        self.current_env = None
        self.current_state = None

    # ------------------------------------------------------------------ #
    # RLlib API                                                           #
    # ------------------------------------------------------------------ #
    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict] = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if self.shuffle_instances:
            self.current_instance_index = int(self.rng.integers(self.dataset.num_instances))
        else:
            self.current_instance_index = self.instance_order[self.instance_cursor % len(self.instance_order)]
            self.instance_cursor += 1

        self.current_env, self.current_state = self._build_instance(self.current_instance_index)
        # Ensure we can control resource assignment
        if hasattr(self.current_env, "use_external_resource_decision"):
            self.current_env.use_external_resource_decision = True

        self.pending_step = None
        self.awaiting_resource = False

        scheduler_obs = self._build_scheduler_obs(self.current_state)
        return {SCHEDULER_ID: scheduler_obs}

    def step(self, action_dict: Dict[str, int]):
        rewards: Dict[str, float] = {SCHEDULER_ID: 0.0, RESOURCE_ID: 0.0}
        infos: Dict[str, Dict] = {SCHEDULER_ID: {}, RESOURCE_ID: {}}

        if self.awaiting_resource:
            resource_action = int(action_dict.get(RESOURCE_ID, 0))
            obs, rew, done, info = self._finalise_step(resource_action)
            rewards.update(rew)
            infos.update(info)
            return obs, rewards, done, infos

        scheduler_action = int(action_dict.get(SCHEDULER_ID, 0))
        step = self._decode_scheduler_action(scheduler_action)
        self.pending_step = step

        if step.requires_resource and getattr(self.current_env, "num_resources", 0) > 0:
            self.awaiting_resource = True
            resource_obs = self._build_resource_phase_obs(step)
            obs = {RESOURCE_ID: resource_obs}
            dones = {SCHEDULER_ID: False, RESOURCE_ID: False, "__all__": False}
            return obs, rewards, dones, infos

        obs, rew, done, info = self._finalise_step(resource_choice=-1)
        rewards.update(rew)
        infos.update(info)
        return obs, rewards, done, infos

    # ------------------------------------------------------------------ #
    # Internal helpers                                                   #
    # ------------------------------------------------------------------ #
    def _build_instance(self, index: int):
        job_length = self.dataset.job_lengths[index]
        op_pt = self.dataset.op_pts[index]
        meta_entry = None
        if self.dataset.meta_info:
            meta_entry = self.dataset.meta_info[index]

        env = _build_same_op_env(job_length.shape[0], op_pt.shape[1], self.env_config)
        env.use_external_resource_decision = True

        job_list = [job_length]
        op_list = [op_pt]

        res_info = job_move_info = None
        if meta_entry and (meta_entry.get("resource_info") or meta_entry.get("job_move_info")):
            res_info, job_move_info = assemble_metadata([meta_entry])

        if res_info is None and job_move_info is None:
            res_info, job_move_info = build_dynamic_resource_payload(
                job_list, op_list, self.env_config, seed=self.seed + index
            )

        state = _set_env_initial_data(env, job_list, op_list, res_info, job_move_info)
        return env, state

    def _build_scheduler_obs(self, state) -> Dict[str, np.ndarray]:
        flat = flatten_state(state)
        mask_tensor = getattr(state, "action_mask_tensor", None)
        if mask_tensor is not None:
            mask_np = _tensor_to_numpy(mask_tensor).reshape(-1).astype(np.float32)
        else:
            mask_np = np.ones(self.n_jobs * self.n_machines, dtype=np.float32)
        return {"obs": flat.astype(np.float32), "action_mask": mask_np}

    def _decode_scheduler_action(self, action: int) -> SchedulerStep:
        num_slots = self.n_jobs * self.n_machines
        safe_action = int(action) % max(num_slots, 1)
        job_idx = safe_action // self.n_machines
        mch_idx = safe_action % self.n_machines

        # Project to feasible job/machine using mask if necessary
        mask_tensor = getattr(self.current_state, "action_mask_tensor", None)
        if mask_tensor is not None:
            mask_np = _tensor_to_numpy(mask_tensor).reshape(-1)
            if mask_np[safe_action] <= 0.0:
                feasible_indices = np.where(mask_np > 0.0)[0]
                if feasible_indices.size > 0:
                    safe_action = int(feasible_indices[0])
                    job_idx = safe_action // self.n_machines
                    mch_idx = safe_action % self.n_machines

        candidate = _tensor_to_numpy(self.current_state.candidate_tensor)[0]
        if candidate[job_idx] < 0:
            feasible_jobs = np.where(candidate >= 0)[0]
            if feasible_jobs.size > 0:
                job_idx = int(feasible_jobs[0])
                safe_action = job_idx * self.n_machines + mch_idx

        op_idx = int(candidate[job_idx]) if candidate[job_idx] >= 0 else 0
        requires_resource = False
        requires = getattr(self.current_env, "task_requires_resource", None)
        if requires is not None and op_idx < requires.shape[1]:
            requires_resource = bool(requires[0, op_idx])

        return SchedulerStep(
            job_idx=job_idx,
            machine_idx=mch_idx,
            op_idx=op_idx,
            requires_resource=requires_resource,
        )

    def _build_resource_obs(self, env, state, job_idx: int, mch_idx: int) -> Optional[np.ndarray]:
        num_resources = getattr(env, "num_resources", 0)
        if num_resources <= 0:
            return None

        env_idx = 0
        job_ready = float(env.true_candidate_free_time[env_idx, job_idx])
        machine_ready = float(env.true_mch_free_time[env_idx, mch_idx])
        base_ready = max(job_ready, machine_ready)

        move_base = float(getattr(env, "resource_move_base_true", 0.0))
        move_linear = float(getattr(env, "resource_move_linear_true", 0.0))

        feats: List[float] = []
        for res_id in range(num_resources):
            res_free = float(env.true_resource_free_time[env_idx, res_id])
            res_pos = int(env.resource_positions[env_idx, res_id])
            move = move_base + move_linear * abs(res_pos - mch_idx)
            arrival = res_free + move
            wait = max(0.0, arrival - base_ready)
            feats.extend([res_free, move, arrival, wait])

        feats.extend(
            [
                job_ready,
                machine_ready,
                float(env.current_makespan[env_idx]),
            ]
        )
        return np.asarray(feats, dtype=np.float32)

    def _build_resource_phase_obs(self, step: SchedulerStep) -> Dict[str, np.ndarray]:
        res_obs = self._build_resource_obs(self.current_env, self.current_state, step.job_idx, step.machine_idx)
        if res_obs is None:
            res_obs = np.zeros(1, dtype=np.float32)

        domains = getattr(self.current_env, "resource_domains", None)
        mask = None
        if domains is not None and domains.size > 0:
            mask = domains[0, step.op_idx].astype(np.float32)
        mask = _mask_or_default(mask, getattr(self.current_env, "num_resources", 0) or 1)
        return {"obs": res_obs, "action_mask": mask}

    def _finalise_step(self, resource_choice: int):
        if self.pending_step is None:
            raise RuntimeError("Scheduler action missing before resource phase.")

        step = self.pending_step
        env = self.current_env

        resource_idx = int(resource_choice)
        if not step.requires_resource or getattr(env, "num_resources", 0) <= 0:
            resource_idx = -1
        else:
            mask = self._build_resource_phase_obs(step)["action_mask"]
            if resource_idx < 0 or resource_idx >= mask.size or mask[resource_idx] <= 0.0:
                feasible = np.where(mask > 0.0)[0]
                resource_idx = int(feasible[0]) if feasible.size > 0 else 0

        if resource_idx >= 0 and getattr(env, "use_external_resource_decision", False):
            env.set_external_resource_assignment(np.array([resource_idx], dtype=int))
        else:
            env.set_external_resource_assignment(np.array([-1], dtype=int))

        action_int = step.job_idx * self.n_machines + step.machine_idx
        next_state, reward_arr, done_arr = env.step(np.array([action_int], dtype=int))
        self.current_state = next_state

        reward = float(np.asarray(reward_arr).reshape(-1)[0])
        done = bool(np.asarray(done_arr).reshape(-1)[0])

        obs = {}
        dones = {
            SCHEDULER_ID: done,
            RESOURCE_ID: done,
            "__all__": done,
        }
        infos = {
            SCHEDULER_ID: {"makespan": float(env.current_makespan[0])},
            RESOURCE_ID: {"resource": resource_idx, "requires_resource": step.requires_resource},
        }

        if not done:
            self.pending_step = None
            self.awaiting_resource = False
            obs = {SCHEDULER_ID: self._build_scheduler_obs(self.current_state)}
        else:
            self.pending_step = None
            self.awaiting_resource = False

        rewards = {
            SCHEDULER_ID: reward,
            RESOURCE_ID: reward if step.requires_resource else 0.0,
        }

        return obs, rewards, dones, infos

    # Utility helpers --------------------------------------------------- #
    @property
    def observation_space_dict(self) -> Dict[str, gym.Space]:
        return self.observation_space

    @property
    def action_space_dict(self) -> Dict[str, gym.Space]:
        return self.action_space
