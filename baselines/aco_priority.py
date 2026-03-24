"""Ant Colony Optimisation baseline for dual-resource FJSP using random-key priorities."""
from __future__ import annotations

import argparse
import os
import random
import sys
import time
from pathlib import Path
from typing import List, Sequence

# ---------------------------------------------------------------------------
# Parse ACO-specific arguments before importing project modules (which parse args too)
# ---------------------------------------------------------------------------
_RAW_ARGS = sys.argv[1:]
_ACO_PARSER = argparse.ArgumentParser(add_help=False)
_ACO_PARSER.add_argument("--num_ants", type=int, default=20, help="Number of ants per iteration")
_ACO_PARSER.add_argument("--iterations", type=int, default=50, help="Number of ACO iterations")
_ACO_PARSER.add_argument("--evaporation", type=float, default=0.5, help="Pheromone evaporation rate")
_ACO_PARSER.add_argument("--elite_weight", type=float, default=0.1, help="Elite reinforcement weight")
_ACO_PARSER.add_argument("--sample_sigma", type=float, default=0.1, help="Std dev of Gaussian sampling noise")
_ACO_PARSER.add_argument("--max_instances", type=int, default=None, help="Limit number of test instances")
_ACO_PARSER.add_argument(
    "--aco_seed",
    type=int,
    default=None,
    help="Random seed for ACO (defaults to global test seed if omitted)",
)
_ACO_ARGS, _REMAINING = _ACO_PARSER.parse_known_args(_RAW_ARGS)
sys.argv = [sys.argv[0]] + _REMAINING

# ensure project root is on the import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from tqdm import tqdm

from common_utils import setup_seed
from data_utils import pack_data_from_config
from params import configs

from baselines.priority_utils import clone_priority, evaluate_priority_solution

if _ACO_ARGS.aco_seed is None:
    _ACO_ARGS.aco_seed = configs.seed_test

os.environ["CUDA_VISIBLE_DEVICES"] = configs.device_id


def _initialise_pheromones(job_lengths: Sequence[int]) -> List[np.ndarray]:
    return [np.full(length, 0.5, dtype=np.float32) for length in job_lengths]


def _sample_priorities(
    pheromones: Sequence[np.ndarray],
    sigma: float,
) -> List[np.ndarray]:
    priorities: List[np.ndarray] = []
    for tau in pheromones:
        noise = np.random.normal(loc=0.0, scale=sigma, size=tau.shape)
        sample = np.clip(tau + noise, 0.0, 1.0).astype(np.float32)
        priorities.append(sample)
    return priorities


def _update_pheromones(
    pheromones: List[np.ndarray],
    iteration_best: Sequence[np.ndarray],
    global_best: Sequence[np.ndarray] | None,
    evaporation: float,
    elite_weight: float,
) -> None:
    for idx in range(len(pheromones)):
        tau = pheromones[idx]
        best_iter_gene = iteration_best[idx]
        tau = (1.0 - evaporation) * tau + evaporation * best_iter_gene
        if global_best is not None and elite_weight > 0.0:
            tau = (1.0 - elite_weight) * tau + elite_weight * global_best[idx]
        pheromones[idx] = np.clip(tau, 0.0, 1.0)


def run_aco_for_instance(
    job_lengths: np.ndarray,
    op_pts: np.ndarray,
    meta_entry: dict | None,
    args: argparse.Namespace,
    base_seed: int,
) -> tuple[float, dict]:
    random.seed(base_seed)
    np.random.seed(base_seed)

    job_lengths = job_lengths.astype(int)

    pheromones = _initialise_pheromones(job_lengths)

    global_best_fitness = float("inf")
    global_best_priorities: List[np.ndarray] | None = None
    last_colony_fitnesses = np.zeros(args.num_ants, dtype=np.float32)

    for iteration in range(args.iterations):
        colony: List[tuple[float, List[np.ndarray]]] = []
        for ant_idx in range(args.num_ants):
            priorities = _sample_priorities(pheromones, args.sample_sigma)
            seed = base_seed + iteration * args.num_ants + ant_idx
            fitness = evaluate_priority_solution(
                priorities,
                job_lengths,
                op_pts,
                meta_entry,
                seed,
            )
            colony.append((fitness, priorities))
            if fitness < global_best_fitness:
                global_best_fitness = fitness
                global_best_priorities = clone_priority(priorities)

        colony.sort(key=lambda item: item[0])
        best_fitness, best_priorities = colony[0]
        _update_pheromones(
            pheromones,
            best_priorities,
            global_best_priorities,
            args.evaporation,
            args.elite_weight,
        )
        last_colony_fitnesses = np.array([fit for fit, _ in colony], dtype=np.float32)

    stats = {
        "best": float(global_best_fitness),
        "avg": float(np.mean(last_colony_fitnesses)),
        "std": float(np.std(last_colony_fitnesses)) if last_colony_fitnesses.size > 1 else 0.0,
    }
    return float(global_best_fitness), stats


def parse_args() -> argparse.Namespace:
    return _ACO_ARGS


def main():
    args = parse_args()
    setup_seed(args.aco_seed)

    test_data = pack_data_from_config(configs.data_source, configs.test_data)
    if not test_data:
        print("No test dataset found; please check --data_source / --test_data settings.")
        return

    for data in test_data:
        print("-" * 25 + "ACO Baseline" + "-" * 25)
        print(f"Dataset: {configs.data_source}/{data[1]}")
        job_lengths, op_pts, meta_info = data[0]

        if len(job_lengths) == 0:
            print("Dataset is empty, skip.")
            continue

        total_instances = len(job_lengths)
        limit = total_instances
        if args.max_instances is not None and args.max_instances > 0:
            limit = min(total_instances, args.max_instances)

        results = []
        t_start = time.time()

        for idx in tqdm(range(limit), desc="instances", file=sys.stdout, colour="magenta"):
            fitness, stats = run_aco_for_instance(
                job_lengths[idx],
                op_pts[idx],
                (meta_info[idx] if meta_info else None),
                args,
                base_seed=args.aco_seed + idx,
            )
            results.append((fitness, stats))

        t_end = time.time()
        makespans = np.array([fit for fit, _ in results])
        mean_makespan = makespans.mean()
        if len(makespans) > 1:
            std_makespan = makespans.std(ddof=1)
            var_makespan = makespans.var(ddof=1)
        else:
            std_makespan = 0.0
            var_makespan = 0.0
        print(f"Average makespan: {mean_makespan:.2f}")
        print(f"Std makespan: {std_makespan:.2f}")
        print(f"Variance makespan: {var_makespan:.2f}")
        print(f"Elapsed: {t_end - t_start:.2f}s")

        save_dir = os.path.join("test_results", configs.data_source, data[1])
        os.makedirs(save_dir, exist_ok=True)
        np.save(os.path.join(save_dir, "Result_ACO_priority.npy"), makespans)


if __name__ == "__main__":
    main()
