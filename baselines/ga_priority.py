"""Simple genetic algorithm baseline for dual-resource FJSP.

This baseline searches over job execution priorities using a random-key representation.
For each test instance the GA evolves a population of priority vectors.  Decoding follows
these steps:
    1. Among all ready jobs, pick the one with the smallest priority value for its next
       operation.
    2. Select a feasible machine with the earliest ready time (ties broken randomly).
    3. Submit the job-machine action to the environment; the environment still handles
       resource assignment internally (same as heuristic baselines).

This script mirrors the evaluation flow of ``test_heuristic.py`` so results can be saved
under ``./test_results``.
"""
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
# Parse GA-specific arguments before importing project modules (which parse args too)
# ---------------------------------------------------------------------------
_RAW_ARGS = sys.argv[1:]
_GA_PARSER = argparse.ArgumentParser(add_help=False)
_GA_PARSER.add_argument("--population", type=int, default=30, help="GA population size")
_GA_PARSER.add_argument("--generations", type=int, default=50, help="Number of generations")
_GA_PARSER.add_argument("--cx_prob", type=float, default=0.7, help="Crossover probability")
_GA_PARSER.add_argument("--mut_prob", type=float, default=0.1, help="Mutation probability per gene")
_GA_PARSER.add_argument("--mut_sigma", type=float, default=0.1, help="Gaussian noise std for mutation")
_GA_PARSER.add_argument(
    "--ga_seed",
    type=int,
    default=None,
    help="Random seed for GA (defaults to global test seed if omitted)",
)
_GA_ARGS, _REMAINING = _GA_PARSER.parse_known_args(_RAW_ARGS)
sys.argv = [sys.argv[0]] + _REMAINING

# ensure project root is on the import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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
if _GA_ARGS.ga_seed is None:
    _GA_ARGS.ga_seed = configs.seed_test

os.environ["CUDA_VISIBLE_DEVICES"] = configs.device_id


# ---------------------------------------------------------------------------
# GA components
# ---------------------------------------------------------------------------

@dataclass
class Individual:
    priorities: List[np.ndarray]  # per-job priority random keys
    fitness: float | None = None

    def clone(self) -> "Individual":
        return Individual(clone_priority(self.priorities), self.fitness)


def create_random_individual(job_lengths: Sequence[int]) -> Individual:
    priorities = create_random_priority(job_lengths)
    return Individual(priorities)


def tournament_select(population: List[Individual], k: int = 3) -> Individual:
    competitors = random.sample(population, k)
    return min(competitors, key=lambda ind: ind.fitness)


def crossover(parent_a: Individual, parent_b: Individual, cx_prob: float) -> Individual:
    child_genes = []
    for gene_a, gene_b in zip(parent_a.priorities, parent_b.priorities):
        if random.random() < cx_prob:
            mask = np.random.rand(*gene_a.shape) < 0.5
            child_gene = np.where(mask, gene_a, gene_b)
        else:
            child_gene = gene_a.copy()
        child_genes.append(child_gene)
    return Individual(child_genes)


def mutate(individual: Individual, mutation_prob: float, sigma: float) -> None:
    for gene in individual.priorities:
        mask = np.random.rand(*gene.shape) < mutation_prob
        noise = np.random.normal(loc=0.0, scale=sigma, size=gene.shape)
        gene[mask] = np.clip(gene[mask] + noise[mask], 0.0, 1.0)


def evaluate_individual(
    individual: Individual,
    job_lengths: np.ndarray,
    op_pts: np.ndarray,
    meta_entry: dict | None,
    seed: int,
) -> float:
    """Decode priorities by simulating the environment (single instance)."""
    return evaluate_priority_solution(
        individual.priorities,
        job_lengths,
        op_pts,
        meta_entry,
        seed,
    )


def run_ga_for_instance(
    job_lengths: np.ndarray,
    op_pts: np.ndarray,
    meta_entry: dict | None,
    args: argparse.Namespace,
    base_seed: int,
) -> tuple[float, dict]:
    random.seed(base_seed)
    np.random.seed(base_seed)

    job_lengths = job_lengths.astype(int)

    population: List[Individual] = [
        create_random_individual(job_lengths) for _ in range(args.population)
    ]

    for ind in population:
        ind.fitness = evaluate_individual(ind, job_lengths, op_pts, meta_entry, base_seed)

    best = min(population, key=lambda ind: ind.fitness).clone()

    for generation in range(args.generations):
        new_population: List[Individual] = [best.clone()]
        while len(new_population) < args.population:
            parent_a = tournament_select(population, k=3)
            parent_b = tournament_select(population, k=3)
            child = crossover(parent_a, parent_b, args.cx_prob)
            mutate(child, args.mut_prob, args.mut_sigma)
            child.fitness = evaluate_individual(
                child, job_lengths, op_pts, meta_entry, base_seed + generation + 1
            )
            new_population.append(child)

        population = new_population
        current_best = min(population, key=lambda ind: ind.fitness)
        if current_best.fitness < best.fitness:
            best = current_best.clone()

    stats = {
        "best": best.fitness,
        "avg": float(np.mean([ind.fitness for ind in population])),
        "worst": float(np.max([ind.fitness for ind in population])),
    }
    return best.fitness, stats


# ---------------------------------------------------------------------------
# CLI entry
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    return _GA_ARGS


def main():
    args = parse_args()
    setup_seed(args.ga_seed)

    test_data = pack_data_from_config(configs.data_source, configs.test_data)
    if not test_data:
        print("No test dataset found; please check --data_source / --test_data settings.")
        return

    for data in test_data:
        print("-" * 25 + "GA Baseline" + "-" * 25)
        print(f"Dataset: {configs.data_source}/{data[1]}")
        job_lengths, op_pts, meta_info = data[0]

        if len(job_lengths) == 0:
            print("Dataset is empty, skip.")
            continue

        results = []
        t_start = time.time()

        for idx in tqdm(range(len(job_lengths)), desc="instances", file=sys.stdout, colour="green"):
            fitness, stats = run_ga_for_instance(
                job_lengths[idx],
                op_pts[idx],
                (meta_info[idx] if meta_info else None),
                args,
                base_seed=args.ga_seed + idx,
            )
            results.append((fitness, stats))

        t_end = time.time()
        makespans = np.array([fit for fit, _ in results])
        mean_makespan = makespans.mean()
        # Use sample statistics to summarise GA performance across the dataset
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
        np.save(os.path.join(save_dir, "Result_GA_priority.npy"), makespans)


if __name__ == "__main__":
    main()
