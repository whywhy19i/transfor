"""Deep Q-Network (DQN) baseline for dynamic-resource FJSP."""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Parse script-specific arguments before importing configs
# ---------------------------------------------------------------------------
_RAW_ARGS = sys.argv[1:]
_DQN_PARSER = argparse.ArgumentParser(add_help=False)
_DQN_PARSER.add_argument("--episodes", type=int, default=3000)
_DQN_PARSER.add_argument("--gamma", type=float, default=0.99)
_DQN_PARSER.add_argument("--lr", type=float, default=1e-3)
_DQN_PARSER.add_argument("--hidden_dim", type=int, default=256)
_DQN_PARSER.add_argument("--batch_size", type=int, default=128)
_DQN_PARSER.add_argument("--buffer_size", type=int, default=50000)
_DQN_PARSER.add_argument("--start_learning", type=int, default=1000)
_DQN_PARSER.add_argument("--target_update", type=int, default=500)
_DQN_PARSER.add_argument("--update_frequency", type=int, default=4)
_DQN_PARSER.add_argument("--epsilon_start", type=float, default=1.0)
_DQN_PARSER.add_argument("--epsilon_end", type=float, default=0.05)
_DQN_PARSER.add_argument("--epsilon_decay_steps", type=int, default=20000)
_DQN_PARSER.add_argument("--max_grad_norm", type=float, default=5.0)
_DQN_PARSER.add_argument("--log_interval", type=int, default=100)
_DQN_PARSER.add_argument("--seed", type=int, default=0)
_DQN_PARSER.add_argument("--eval_deterministic", action="store_true")
_DQN_PARSER.add_argument("--config_overrides", nargs="*", default=[])
_DQN_ARGS, _REMAINING = _DQN_PARSER.parse_known_args(_RAW_ARGS)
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


def apply_action_mask(values: torch.Tensor, mask: Optional[np.ndarray]) -> torch.Tensor:
    if mask is None:
        return values
    mask_tensor = torch.from_numpy(mask).to(values.device, dtype=values.dtype)
    large_neg = torch.finfo(values.dtype).min / 2
    return torch.where(mask_tensor > 0.0, values, torch.full_like(values, large_neg))


class QNetwork(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, action_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


@dataclass
class Transition:
    obs: np.ndarray
    mask: Optional[np.ndarray]
    action: int
    reward: float
    next_obs: np.ndarray
    next_mask: Optional[np.ndarray]
    done: bool


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, action_dim: int) -> None:
        self.capacity = capacity
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.storage: List[Transition] = []
        self.position = 0

    def add(self, transition: Transition) -> None:
        if len(self.storage) < self.capacity:
            self.storage.append(transition)
        else:
            self.storage[self.position] = transition
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size: int) -> List[Transition]:
        indices = np.random.choice(len(self.storage), size=batch_size, replace=False)
        return [self.storage[idx] for idx in indices]

    def __len__(self) -> int:
        return len(self.storage)


def epsilon_greedy_action(
    q_network: QNetwork,
    obs: np.ndarray,
    mask: Optional[np.ndarray],
    epsilon: float,
    action_dim: int,
) -> int:
    if np.random.rand() < epsilon:
        if mask is None or mask.sum() == 0:
            return int(np.random.randint(action_dim))
        feasible = np.where(mask > 0.0)[0]
        return int(np.random.choice(feasible))

    obs_tensor = torch.from_numpy(obs).to(DEVICE, dtype=torch.float32).unsqueeze(0)
    q_values = q_network(obs_tensor)
    q_values = apply_action_mask(q_values, None if mask is None else mask[np.newaxis, :])
    action = torch.argmax(q_values, dim=-1)
    return int(action.item())


def linear_epsilon(step: int, args) -> float:
    slope = (args.epsilon_start - args.epsilon_end) / max(1, args.epsilon_decay_steps)
    epsilon = max(args.epsilon_end, args.epsilon_start - slope * step)
    return float(epsilon)


def compute_td_loss(
    batch: List[Transition],
    q_network: QNetwork,
    target_network: QNetwork,
    args,
) -> torch.Tensor:
    obs_batch = torch.from_numpy(np.stack([t.obs for t in batch])).to(DEVICE, dtype=torch.float32)
    actions = torch.tensor([t.action for t in batch], dtype=torch.int64, device=DEVICE)
    rewards = torch.tensor([t.reward for t in batch], dtype=torch.float32, device=DEVICE)
    next_obs_batch = torch.from_numpy(np.stack([t.next_obs for t in batch])).to(DEVICE, dtype=torch.float32)
    dones = torch.tensor([t.done for t in batch], dtype=torch.float32, device=DEVICE)

    masks = [t.mask for t in batch]
    next_masks = [t.next_mask for t in batch]

    q_values = q_network(obs_batch)
    q_values = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

    with torch.no_grad():
        next_q_values = target_network(next_obs_batch)
        if any(mask is not None for mask in next_masks):
            stacked = np.stack([m if m is not None else np.ones(q_network.net[-1].out_features, dtype=np.float32)
                                for m in next_masks])
            next_q_values = apply_action_mask(next_q_values, stacked)
        max_next_q = torch.max(next_q_values, dim=1)[0]
        target = rewards + args.gamma * max_next_q * (1.0 - dones)

    loss = F.smooth_l1_loss(q_values, target)
    return loss


def train_dqn(
    env: FJSPVectorEnv,
    q_network: QNetwork,
    target_network: QNetwork,
    args,
) -> None:
    obs = env.reset()
    mask = env.get_action_mask()
    buffer = ReplayBuffer(args.buffer_size, obs.shape[0], env.action_space_n)
    optimizer = torch.optim.Adam(q_network.parameters(), lr=args.lr)

    total_steps = 0
    episode_reward = 0.0
    episode = 0

    while episode < args.episodes:
        epsilon = linear_epsilon(total_steps, args)
        action = epsilon_greedy_action(q_network, obs, mask, epsilon, env.action_space_n)
        next_obs, reward, done, _ = env.step(action)
        next_mask = env.get_action_mask()

        transition = Transition(
            obs=obs,
            mask=None if mask is None else mask.copy(),
            action=action,
            reward=reward,
            next_obs=next_obs,
            next_mask=None if next_mask is None else next_mask.copy(),
            done=done,
        )
        buffer.add(transition)

        obs = next_obs
        mask = next_mask
        episode_reward += reward
        total_steps += 1

        if len(buffer) >= max(args.batch_size, args.start_learning) and total_steps % args.update_frequency == 0:
            batch = buffer.sample(args.batch_size)
            loss = compute_td_loss(batch, q_network, target_network, args)
            optimizer.zero_grad()
            loss.backward()
            if args.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(q_network.parameters(), args.max_grad_norm)
            optimizer.step()

        if total_steps % args.target_update == 0:
            target_network.load_state_dict(q_network.state_dict())

        if done:
            episode += 1
            if episode % max(1, args.log_interval) == 0:
                print(
                    f"[DQN] Episode {episode}/{args.episodes} | "
                    f"Return: {episode_reward:.2f} | epsilon: {epsilon:.3f}",
                    flush=True,
                )
            obs = env.reset()
            mask = env.get_action_mask()
            episode_reward = 0.0


@torch.no_grad()
def evaluate_policy(
    q_network: QNetwork,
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
            action = epsilon_greedy_action(
                q_network,
                obs,
                mask,
                epsilon=0.0 if deterministic else 0.05,
                action_dim=eval_env.action_space_n,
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
    args = _DQN_ARGS

    datasets = build_datasets()
    if not datasets:
        print("No datasets available for DQN baseline.")
        return

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)

    for dataset in datasets:
        print("-" * 25 + f" DQN Baseline ({dataset.name}) " + "-" * 25)
        train_env = FJSPVectorEnv(dataset, seed=args.seed, shuffle_instances=True)
        obs = train_env.reset()
        obs_dim = obs.shape[0]
        action_dim = train_env.action_space_n

        q_network = QNetwork(obs_dim, args.hidden_dim, action_dim).to(DEVICE)
        target_network = QNetwork(obs_dim, args.hidden_dim, action_dim).to(DEVICE)
        target_network.load_state_dict(q_network.state_dict())

        train_dqn(train_env, q_network, target_network, args)

        eval_env = train_env.clone_for_evaluation(seed_offset=456)
        makespans, elapsed = evaluate_policy(
            q_network,
            eval_env,
            dataset,
            deterministic=args.eval_deterministic,
        )

        mean_ms = float(makespans.mean())
        std_ms = float(makespans.std(ddof=1)) if makespans.size > 1 else 0.0
        print(f"Evaluation on {dataset.name}: makespan(mean±std) = {mean_ms:.2f} ± {std_ms:.2f}")
        print(f"Avg inference time: {np.mean(elapsed):.4f}s", flush=True)

        save_results(dataset.name, "DQN", makespans)


if __name__ == "__main__":
    main()
