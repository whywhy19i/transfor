"""Advantage Actor-Critic (A2C) baseline for dynamic-resource FJSP."""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

# ---------------------------------------------------------------------------
# Script-specific arguments (parsed before importing global configs)
# ---------------------------------------------------------------------------
_RAW_ARGS = sys.argv[1:]
_A2C_PARSER = argparse.ArgumentParser(add_help=False)
_A2C_PARSER.add_argument("--episodes", type=int, default=2000)
_A2C_PARSER.add_argument("--gamma", type=float, default=0.99)
_A2C_PARSER.add_argument("--lr", type=float, default=3e-4)
_A2C_PARSER.add_argument("--hidden_dim", type=int, default=256)
_A2C_PARSER.add_argument("--value_coef", type=float, default=0.5)
_A2C_PARSER.add_argument("--entropy_coef", type=float, default=0.01)
_A2C_PARSER.add_argument("--max_grad_norm", type=float, default=5.0)
_A2C_PARSER.add_argument("--log_interval", type=int, default=100)
_A2C_PARSER.add_argument("--seed", type=int, default=0)
_A2C_PARSER.add_argument("--eval_deterministic", action="store_true")
_A2C_PARSER.add_argument("--config_overrides", nargs="*", default=[])
_A2C_ARGS, _REMAINING = _A2C_PARSER.parse_known_args(_RAW_ARGS)
sys.argv = [sys.argv[0]] + _REMAINING

from pathlib import Path

# Ensure project root on sys.path for module imports
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_utils import pack_data_from_config
from params import configs

from baselines.rl_env import FJSPDataset, FJSPVectorEnv

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available() and str(configs.device).startswith("cuda")
    else "cpu"
)


class ActorCritic(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, action_dim: int) -> None:
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.policy_head = nn.Linear(hidden_dim, action_dim)
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.shared(obs)
        logits = self.policy_head(features)
        values = self.value_head(features)
        return logits, values.squeeze(-1)


def masked_logits(logits: torch.Tensor, mask: np.ndarray | None) -> torch.Tensor:
    if mask is None:
        return logits
    mask_tensor = torch.from_numpy(mask).to(logits.device, dtype=logits.dtype)
    large_neg = torch.finfo(logits.dtype).min / 2
    logits = torch.where(mask_tensor > 0.0, logits, torch.full_like(logits, large_neg))
    return logits


def select_action(
    model: ActorCritic,
    obs: np.ndarray,
    mask: np.ndarray | None,
    deterministic: bool = False,
) -> Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]:
    obs_tensor = torch.from_numpy(obs).to(DEVICE, dtype=torch.float32).unsqueeze(0)
    logits, value = model(obs_tensor)
    logits = masked_logits(logits, mask)
    dist = Categorical(logits=logits)
    if deterministic:
        action = torch.argmax(dist.probs, dim=-1)
    else:
        action = dist.sample()
    log_prob = dist.log_prob(action)
    entropy = dist.entropy()
    return int(action.item()), log_prob.squeeze(0), entropy.squeeze(0), value.squeeze(0)


def compute_discounted_returns(rewards: List[float], gamma: float) -> torch.Tensor:
    returns: List[float] = []
    g = 0.0
    for r in reversed(rewards):
        g = float(r) + gamma * g
        returns.append(g)
    returns.reverse()
    returns_tensor = torch.tensor(returns, dtype=torch.float32, device=DEVICE)
    return returns_tensor


def train_a2c(
    env: FJSPVectorEnv,
    model: ActorCritic,
    episodes: int,
    gamma: float,
    lr: float,
    value_coef: float,
    entropy_coef: float,
    max_grad_norm: float,
    log_interval: int,
) -> None:
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for episode in range(episodes):
        obs = env.reset()
        done = False
        episode_reward = 0.0

        log_probs: List[torch.Tensor] = []
        entropies: List[torch.Tensor] = []
        values: List[torch.Tensor] = []
        rewards: List[float] = []

        while not done:
            mask = env.get_action_mask()
            action, log_prob, entropy, value = select_action(
                model,
                obs,
                mask,
                deterministic=False,
            )
            next_obs, reward, done, _ = env.step(action)

            log_probs.append(log_prob)
            entropies.append(entropy)
            values.append(value)
            rewards.append(reward)
            episode_reward += reward
            obs = next_obs

        returns_raw = compute_discounted_returns(rewards, gamma)
        values_tensor = torch.stack(values)
        log_probs_tensor = torch.stack(log_probs)
        entropy_tensor = torch.stack(entropies)

        advantages = returns_raw - values_tensor
        if advantages.numel() > 1:
            advantages_norm = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        else:
            advantages_norm = advantages
        delta_clamped = torch.clamp(advantages, -10.0, 10.0)

        actor_loss = -(log_probs_tensor * advantages_norm.detach()).mean()
        critic_loss = 0.5 * delta_clamped.pow(2).mean()
        entropy_loss = -entropy_coef * entropy_tensor.mean()

        loss = actor_loss + value_coef * critic_loss + entropy_loss

        optimizer.zero_grad()
        loss.backward()
        if max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

        if (episode + 1) % max(1, log_interval) == 0:
            print(
                f"[A2C] Episode {episode + 1}/{episodes} | "
                f"Return: {episode_reward:.2f} | Loss: {loss.item():.4f}",
                flush=True,
            )


@torch.no_grad()
def evaluate_policy(
    model: ActorCritic,
    eval_env: FJSPVectorEnv,
    dataset: FJSPDataset,
    deterministic: bool = True,
) -> Tuple[np.ndarray, List[float]]:
    makespans: List[float] = []
    elapsed: List[float] = []
    for idx in range(dataset.num_instances):
        obs = eval_env.reset(instance_index=idx)
        done = False
        start = time.time()
        while not done:
            mask = eval_env.get_action_mask()
            action, _, _, _ = select_action(
                model,
                obs,
                mask,
                deterministic=deterministic,
            )
            obs, _, done, _ = eval_env.step(action)
        elapsed.append(time.time() - start)
        makespans.append(eval_env.get_makespan())
    return np.array(makespans, dtype=np.float32), elapsed


def build_datasets() -> List[FJSPDataset]:
    raw_data = pack_data_from_config(configs.data_source, configs.test_data)
    datasets: List[FJSPDataset] = []
    for data_entry, name in raw_data:
        job_lengths, op_pts, meta_info = data_entry
        if len(job_lengths) == 0:
            print(f"Dataset {name} is empty, skip.")
            continue
        datasets.append(FJSPDataset(job_lengths, op_pts, meta_info, name))
    return datasets


def save_results(dataset_name: str, algorithm: str, makespans: np.ndarray) -> None:
    save_dir = Path("test_results") / configs.data_source / dataset_name
    save_dir.mkdir(parents=True, exist_ok=True)
    out_path = save_dir / f"Result_{algorithm}.npy"
    np.save(out_path, makespans)


def main() -> None:
    args = _A2C_ARGS

    datasets = build_datasets()
    if not datasets:
        print("No datasets available for A2C baseline.")
        return

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)

    for dataset in datasets:
        print("-" * 25 + f" A2C Baseline ({dataset.name}) " + "-" * 25)
        train_env = FJSPVectorEnv(dataset, seed=args.seed, shuffle_instances=True)
        obs = train_env.reset()
        obs_dim = obs.shape[0]
        action_dim = train_env.action_space_n

        model = ActorCritic(obs_dim, args.hidden_dim, action_dim).to(DEVICE)
        train_a2c(
            train_env,
            model,
            episodes=args.episodes,
            gamma=args.gamma,
            lr=args.lr,
            value_coef=args.value_coef,
            entropy_coef=args.entropy_coef,
            max_grad_norm=args.max_grad_norm,
            log_interval=args.log_interval,
        )

        eval_env = train_env.clone_for_evaluation(seed_offset=321)
        makespans, elapsed = evaluate_policy(
            model,
            eval_env,
            dataset,
            deterministic=args.eval_deterministic,
        )

        mean_ms = float(makespans.mean())
        std_ms = float(makespans.std(ddof=1)) if makespans.size > 1 else 0.0
        print(f"Evaluation on {dataset.name}: makespan(mean±std) = {mean_ms:.2f} ± {std_ms:.2f}")
        print(f"Avg inference time: {np.mean(elapsed):.4f}s", flush=True)

        save_results(dataset.name, "A2C", makespans)


if __name__ == "__main__":
    main()
