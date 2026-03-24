"""Particle Swarm Optimisation baseline for dual-resource FJSP with random-key priorities."""
from __future__ import annotations

import argparse
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

# ---------------------------------------------------------------------------
# Parse PSO-specific arguments before importing project modules (which parse args too)
# ---------------------------------------------------------------------------
_RAW_ARGS = sys.argv[1:]
_PSO_PARSER = argparse.ArgumentParser(add_help=False)
_PSO_PARSER.add_argument("--population", type=int, default=30, help="Number of particles")
_PSO_PARSER.add_argument("--iterations", type=int, default=100, help="Number of PSO iterations")
_PSO_PARSER.add_argument("--inertia", type=float, default=0.7, help="Inertia weight (w)")
_PSO_PARSER.add_argument("--c1", type=float, default=1.4, help="Cognitive coefficient")
_PSO_PARSER.add_argument("--c2", type=float, default=1.4, help="Social coefficient")
_PSO_PARSER.add_argument("--vel_clip", type=float, default=0.25, help="Velocity clipping threshold (<=0 disables)")
_PSO_PARSER.add_argument("--max_instances", type=int, default=None, help="Limit number of test instances")
_PSO_PARSER.add_argument(
    "--pso_seed",
    type=int,
    default=None,
    help="Random seed for PSO (defaults to global test seed if omitted)",
)
_PSO_ARGS, _REMAINING = _PSO_PARSER.parse_known_args(_RAW_ARGS)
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

from baselines.priority_utils import (
    clone_priority,
    create_random_priority,
    evaluate_priority_solution,
)

if _PSO_ARGS.pso_seed is None:
    _PSO_ARGS.pso_seed = configs.seed_test

os.environ["CUDA_VISIBLE_DEVICES"] = configs.device_id


@dataclass
class Particle:
    position: List[np.ndarray]
    velocity: List[np.ndarray]
    best_position: List[np.ndarray]
    fitness: float
    best_fitness: float


def _initialise_particle(job_lengths: Sequence[int]) -> Particle:
    position = create_random_priority(job_lengths)
    velocity = [np.zeros_like(gene) for gene in position]
    best_position = clone_priority(position)
    return Particle(position, velocity, best_position, float("inf"), float("inf"))


def _evaluate_particle(
    particle: Particle,
    job_lengths: np.ndarray,
    op_pts: np.ndarray,
    meta_entry,
    seed: int,
) -> float:
    fitness = evaluate_priority_solution(
        particle.position,
        job_lengths,
        op_pts,
        meta_entry,
        seed,
    )
    particle.fitness = fitness
    if fitness < particle.best_fitness:
        particle.best_fitness = fitness
        particle.best_position = clone_priority(particle.position)
    return fitness


def _update_particle(
    particle: Particle,
    global_best: Sequence[np.ndarray],
    inertia: float,
    c1: float,
    c2: float,
    vel_clip: float,
) -> None:
    for idx in range(len(particle.position)):
        pos = particle.position[idx]
        vel = particle.velocity[idx]
        pbest = particle.best_position[idx]
        gbest = global_best[idx]

        r1 = np.random.rand(*pos.shape)
        r2 = np.random.rand(*pos.shape)
        vel = inertia * vel + c1 * r1 * (pbest - pos) + c2 * r2 * (gbest - pos)
        if vel_clip > 0:
            vel = np.clip(vel, -vel_clip, vel_clip)
        pos = np.clip(pos + vel, 0.0, 1.0)

        particle.velocity[idx] = vel
        particle.position[idx] = pos


def run_pso_for_instance(
    job_lengths: np.ndarray,
    op_pts: np.ndarray,
    meta_entry: dict | None,
    args: argparse.Namespace,
    base_seed: int,
) -> tuple[float, dict]:
    random.seed(base_seed)
    np.random.seed(base_seed)

    job_lengths = job_lengths.astype(int)

    particles: List[Particle] = [
        _initialise_particle(job_lengths) for _ in range(args.population)
    ]

    global_best_position = None
    global_best_fitness = float("inf")

    for particle in particles:
        fitness = _evaluate_particle(particle, job_lengths, op_pts, meta_entry, base_seed)
        if fitness < global_best_fitness:
            global_best_fitness = fitness
            global_best_position = clone_priority(particle.position)

    if global_best_position is None:
        raise RuntimeError("PSO failed to evaluate initial population")

    for iteration in range(1, args.iterations + 1):
        for particle in particles:
            _update_particle(
                particle,
                global_best_position,
                args.inertia,
                args.c1,
                args.c2,
                args.vel_clip,
            )
            fitness = _evaluate_particle(
                particle,
                job_lengths,
                op_pts,
                meta_entry,
                base_seed + iteration,
            )
            if fitness < global_best_fitness:
                global_best_fitness = fitness
                global_best_position = clone_priority(particle.position)

    fitnesses = np.array([p.fitness for p in particles], dtype=np.float32)
    stats = {
        "best": float(global_best_fitness),
        "avg": float(np.mean(fitnesses)),
        "std": float(np.std(fitnesses)),
    }
    return float(global_best_fitness), stats


def parse_args() -> argparse.Namespace:
    return _PSO_ARGS


def main():
    args = parse_args()
    setup_seed(args.pso_seed)

    test_data = pack_data_from_config(configs.data_source, configs.test_data)
    if not test_data:
        print("No test dataset found; please check --data_source / --test_data settings.")
        return

    for data in test_data:
        print("-" * 25 + "PSO Baseline" + "-" * 25)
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

        for idx in tqdm(range(limit), desc="instances", file=sys.stdout, colour="cyan"):
            fitness, stats = run_pso_for_instance(
                job_lengths[idx],
                op_pts[idx],
                (meta_info[idx] if meta_info else None),
                args,
                base_seed=args.pso_seed + idx,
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
        np.save(os.path.join(save_dir, "Result_PSO_priority.npy"), makespans)


if __name__ == "__main__":
    main()
