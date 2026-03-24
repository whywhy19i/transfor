"""Utility wrappers for converting FJSP environments into flat-vector RL interfaces."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from common_utils import setup_seed
from data_utils import assemble_metadata, build_dynamic_resource_payload
from params import configs

from baselines.priority_utils import (
    _build_same_op_env,
    _set_env_initial_data,
)

TensorLike = torch.Tensor | np.ndarray


def _tensor_to_numpy(value: TensorLike) -> np.ndarray:
    """Convert torch/numpy tensors to numpy arrays on CPU."""
    if value is None:
        raise ValueError("Encountered None tensor when flattening state")
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        return value
    raise TypeError(f"Unsupported tensor type: {type(value)}")


def flatten_state(state) -> np.ndarray:
    """Flatten the rich ``EnvState`` object into a single float vector."""
    parts: List[np.ndarray] = []
    attributes = [
        "fea_j_tensor",
        "op_mask_tensor",
        "fea_m_tensor",
        "mch_mask_tensor",
        "dynamic_pair_mask_tensor",
        "comp_idx_tensor",
        "candidate_tensor",
        "fea_pairs_tensor",
    ]
    for attr in attributes:
        value = getattr(state, attr, None)
        if value is None:
            continue
        array = _tensor_to_numpy(value)
        array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
        parts.append(array.astype(np.float32).reshape(-1))
    if not parts:
        raise ValueError("State flattening produced empty feature vector")
    return np.concatenate(parts).astype(np.float32)


@dataclass
class FJSPDataset:
    job_lengths: Sequence[np.ndarray]
    op_pts: Sequence[np.ndarray]
    meta_info: Optional[Sequence[Optional[Dict[str, Any]]]]
    name: str

    @property
    def num_instances(self) -> int:
        return len(self.job_lengths)

    @property
    def n_jobs(self) -> int:
        return int(self.job_lengths[0].shape[0]) if self.job_lengths else 0

    @property
    def n_machines(self) -> int:
        return int(self.op_pts[0].shape[1]) if self.op_pts else 0


class FJSPVectorEnv:
    """Light-weight vectorised environment for RL baselines (single-instance episodes)."""

    def __init__(
        self,
        dataset: FJSPDataset,
        seed: int = 0,
        shuffle_instances: bool = True,
    ) -> None:
        if dataset.num_instances == 0:
            raise ValueError("Empty dataset provided to FJSPVectorEnv")

        self.dataset = dataset
        self.seed = seed
        self.shuffle_instances = shuffle_instances
        self.rng = np.random.default_rng(seed)
        setup_seed(seed)

        self.n_jobs = dataset.n_jobs
        self.n_machines = dataset.n_machines
        self.action_dim = self.n_jobs * self.n_machines

        self.current_env = None
        self.current_state = None
        self.current_action_mask: Optional[np.ndarray] = None
        self.current_instance_index: Optional[int] = None
        self.episode_steps = 0

        # Observation space dimension is determined lazily on first reset
        self.obs_dim: Optional[int] = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _build_instance(self, index: int) -> Tuple[Any, Any]:
        job_length = self.dataset.job_lengths[index]
        op_pt = self.dataset.op_pts[index]
        meta_entry = None
        if self.dataset.meta_info:
            meta_entry = self.dataset.meta_info[index]

        n_j = int(job_length.shape[0])
        _, n_m = op_pt.shape
        env = _build_same_op_env(n_j, n_m, configs)

        job_list = [job_length]
        op_list = [op_pt]

        res_info = job_move_info = None
        if meta_entry and (meta_entry.get("resource_info") or meta_entry.get("job_move_info")):
            res_info, job_move_info = assemble_metadata([meta_entry])

        if res_info is None and job_move_info is None:
            res_info, job_move_info = build_dynamic_resource_payload(
                job_list,
                op_list,
                configs,
                seed=self.seed + index,
            )

        state = _set_env_initial_data(env, job_list, op_list, res_info, job_move_info)
        return env, state

    def _update_action_mask(self, state) -> None:
        mask = getattr(state, "action_mask_tensor", None)
        if mask is None:
            self.current_action_mask = None
            return
        mask_np = _tensor_to_numpy(mask).astype(np.float32)
        mask_np = mask_np.reshape(-1)
        self.current_action_mask = mask_np

    def _select_feasible_action(self, action: int) -> int:
        if self.current_action_mask is None:
            return int(action)
        mask = self.current_action_mask
        if 0 <= action < mask.size and mask[action] > 0.0:
            return int(action)
        feasible = np.where(mask > 0.0)[0]
        if feasible.size == 0:
            # fallback to zero action (environment会自行判错)
            return int(action)
        return int(self.rng.choice(feasible))

    # ------------------------------------------------------------------
    # Public API (gym-like)
    # ------------------------------------------------------------------
    def reset(self, *, instance_index: Optional[int] = None) -> np.ndarray:
        if instance_index is not None:
            idx = int(instance_index)
        elif self.shuffle_instances:
            idx = int(self.rng.integers(self.dataset.num_instances))
        else:
            idx = (0 if self.current_instance_index is None else (self.current_instance_index + 1) % self.dataset.num_instances)

        self.current_instance_index = idx
        self.current_env, state = self._build_instance(idx)
        self.current_state = state
        self.episode_steps = 0
        self._update_action_mask(state)
        obs = flatten_state(state)
        if self.obs_dim is None:
            self.obs_dim = int(obs.shape[0])
        return obs

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        if self.current_env is None or self.current_state is None:
            raise RuntimeError("Environment step called before reset")

        safe_action = self._select_feasible_action(int(action))
        next_state, reward_arr, done_arr = self.current_env.step(np.array([safe_action]))

        self.current_state = next_state
        self.episode_steps += 1

        reward = float(np.asarray(reward_arr).reshape(-1)[0])
        done = bool(np.asarray(done_arr).reshape(-1)[0])

        self._update_action_mask(next_state)
        obs = flatten_state(next_state)

        info = {
            "instance_index": self.current_instance_index,
            "feasible_action": safe_action,
            "raw_action": int(action),
            "action_mask": None if self.current_action_mask is None else self.current_action_mask.copy(),
            "makespan": float(self.current_env.current_makespan[0]),
        }
        return obs, reward, done, info

    def get_action_mask(self) -> Optional[np.ndarray]:
        if self.current_action_mask is None:
            return None
        return self.current_action_mask.copy()

    def get_makespan(self) -> float:
        if self.current_env is None:
            return 0.0
        return float(self.current_env.current_makespan[0])

    def clone_for_evaluation(self, seed_offset: int = 0) -> "FJSPVectorEnv":
        return FJSPVectorEnv(
            dataset=self.dataset,
            seed=self.seed + seed_offset,
            shuffle_instances=False,
        )

    @property
    def action_space_n(self) -> int:
        return self.action_dim

    @property
    def observation_space_shape(self) -> Tuple[int, ...]:
        if self.obs_dim is None:
            raise RuntimeError("Observation dimension undefined before first reset")
        return (self.obs_dim,)
