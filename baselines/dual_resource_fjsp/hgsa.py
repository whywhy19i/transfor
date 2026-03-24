from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np

from .decoder import ScheduleDecoder
from .domains import InstanceDomains


@dataclass(slots=True)
class HGSAConfig:
    population: int = 50
    generations: int = 80
    crossover_rate: float = 0.9
    mutation_rate_os: float = 0.2
    mutation_rate_machine: float = 0.15
    mutation_rate_resource: float = 0.1
    mutation_rate_worker: float = 0.15
    tournament_size: int = 3
    sa_iterations: int = 40
    sa_initial_temp: float = 100.0
    sa_cooling: float = 0.92
    seed: int | None = None
    save_results: bool = False
    objective_alpha: float = 1.0
    objective_gamma: float = 0.0


@dataclass(slots=True)
class Chromosome:
    operation_sequence: np.ndarray
    machine_sequence: np.ndarray
    resource_sequence: np.ndarray
    worker_sequence: np.ndarray
    fitness: float | None = None

    def clone(self) -> "Chromosome":
        return Chromosome(
            self.operation_sequence.copy(),
            self.machine_sequence.copy(),
            self.resource_sequence.copy(),
            self.worker_sequence.copy(),
            None if self.fitness is None else float(self.fitness),
        )


class HybridGASA:
    """Hybrid GA + simulated annealing tailored to homogeneous dynamic resources."""

    def __init__(self, domains: InstanceDomains, decoder: ScheduleDecoder, config: HGSAConfig):
        self.domains = domains
        self.decoder = decoder
        self.config = config
        self.population: list[Chromosome] = []
        self.random = random.Random(config.seed)
        if config.seed is not None:
            np.random.seed(config.seed)

    # ------------------------------------------------------------------
    # Population initialisation with heuristic diversity
    # ------------------------------------------------------------------

    def initialise_population(self) -> None:
        num_ops = self.domains.operation_ids.shape[0]
        os_baselines = self._seed_os_population(num_ops)

        population: list[Chromosome] = []
        while len(population) < self.config.population:
            os_seq = os_baselines[len(population) % len(os_baselines)].copy()
            if len(population) >= len(os_baselines):
                self.random.shuffle(os_seq)
            ms_seq, rs_seq, ws_seq = self._initialise_machines_resources(os_seq)
            population.append(Chromosome(os_seq.copy(), ms_seq, rs_seq, ws_seq))
        self.population = population

    def _seed_os_population(self, num_ops: int) -> list[np.ndarray]:
        op_indices = np.arange(num_ops, dtype=np.int32)

        heuristics: list[np.ndarray] = []
        heuristics.append(op_indices.copy())  # identity baseline

        # Shortest processing time first (increasing minimum processing time)
        min_pt = np.min(
            np.where(self.domains.op_pt > 0, self.domains.op_pt, np.inf),
            axis=1,
        )
        heuristics.append(np.argsort(min_pt).astype(np.int32))

        # Machine load balancing: sort by number of feasible machines (ascending)
        machine_freedom = np.array([dom.size for dom in self.domains.machine_domains], dtype=np.int32)
        heuristics.append(np.argsort(machine_freedom).astype(np.int32))

        # Random variant for diversity
        shuffled = op_indices.copy()
        np.random.shuffle(shuffled)
        heuristics.append(shuffled)

        return heuristics

    def _initialise_machines_resources(self, os_seq: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ms = np.empty_like(os_seq)
        rs = np.zeros_like(os_seq)
        ws = np.zeros_like(os_seq)
        for gene_idx, op_idx in enumerate(os_seq):
            machine_domain = self.domains.machine_domains[op_idx]
            # choose machine with minimal processing time as a sensible default
            pt_candidates = self.domains.op_pt[self.domains.operation_ids[op_idx, 2], machine_domain]
            best_machine = int(machine_domain[int(np.argmin(pt_candidates))])
            ms[gene_idx] = best_machine

            if self.domains.requires_resource[self.domains.operation_ids[op_idx, 2]]:
                resource_domain = self.domains.resource_domains[self.domains.operation_ids[op_idx, 2]]
                rs[gene_idx] = int(self.random.choice(list(resource_domain)))
            else:
                rs[gene_idx] = 0

            if self.domains.num_workers > 0:
                worker_domain = self.domains.worker_domains[op_idx]
                if worker_domain.size > 0:
                    worker_idx = int(self.random.choice(list(worker_domain)))
                else:
                    feasible = np.where(self.domains.worker_capability[:, best_machine])[0]
                    if feasible.size == 0:
                        feasible = np.arange(self.domains.num_workers)
                    worker_idx = int(self.random.choice(list(feasible)))
                if not self.domains.worker_capability[worker_idx, best_machine]:
                    feasible = np.where(self.domains.worker_capability[:, best_machine])[0]
                    if feasible.size == 0:
                        feasible = np.arange(self.domains.num_workers)
                    worker_idx = int(self.random.choice(list(feasible)))
                ws[gene_idx] = worker_idx
            else:
                ws[gene_idx] = 0
        return ms.astype(np.int32), rs.astype(np.int32), ws.astype(np.int32)

    # ------------------------------------------------------------------
    # Core GA loop
    # ------------------------------------------------------------------

    def run(self) -> Chromosome:
        if not self.population:
            raise RuntimeError("Population not initialised.")

        best = self._evaluate_population()
        temperature = float(self.config.sa_initial_temp)

        for _ in range(self.config.generations):
            next_population: list[Chromosome] = [best.clone()]
            while len(next_population) < self.config.population:
                parent_a = self._tournament_select()
                parent_b = self._tournament_select()
                child = self._crossover(parent_a, parent_b)
                self._mutate(child)
                next_population.append(child)

            self.population = next_population
            current_best = self._evaluate_population()
            improved = self._simulated_annealing(current_best, temperature)
            best = improved if improved.fitness < best.fitness else best
            temperature *= self.config.sa_cooling

        return best.clone()

    def _evaluate_population(self) -> Chromosome:
        best: Chromosome | None = None
        for chrom in self.population:
            if chrom.fitness is None:
                result = self.decoder.decode(
                    chrom.operation_sequence,
                    chrom.machine_sequence,
                    chrom.resource_sequence,
                    chrom.worker_sequence,
                )
                worker_balance = 0.0
                if self.config.objective_gamma > 0.0 and result.worker_loads is not None and result.worker_loads.size > 0:
                    worker_balance = float(np.std(result.worker_loads))
                chrom.fitness = float(
                    self.config.objective_alpha * result.makespan
                    + self.config.objective_gamma * worker_balance
                )
            if best is None or chrom.fitness < best.fitness:
                best = chrom
        assert best is not None
        return best

    # ------------------------------------------------------------------
    # Selection / crossover / mutation
    # ------------------------------------------------------------------

    def _tournament_select(self) -> Chromosome:
        size = min(self.config.tournament_size if hasattr(self.config, "tournament_size") else 3,
                   len(self.population))
        competitors = self.random.sample(self.population, size)
        return min(competitors, key=lambda c: c.fitness if c.fitness is not None else math.inf)

    def _crossover(self, parent_a: Chromosome, parent_b: Chromosome) -> Chromosome:
        if self.random.random() > self.config.crossover_rate:
            return parent_a.clone()
        child = parent_a.clone()
        self._order_crossover(child.operation_sequence, parent_b.operation_sequence)
        self._uniform_crossover(child.machine_sequence, parent_b.machine_sequence)
        self._uniform_crossover(child.resource_sequence, parent_b.resource_sequence)
        if self.domains.num_workers > 0:
            self._uniform_crossover(child.worker_sequence, parent_b.worker_sequence)
        child.fitness = None
        return child

    def _mutate(self, chromosome: Chromosome) -> None:
        if self.random.random() < self.config.mutation_rate_os:
            idx_a, idx_b = self.random.sample(range(chromosome.operation_sequence.size), 2)
            chromosome.operation_sequence[idx_a], chromosome.operation_sequence[idx_b] = (
                chromosome.operation_sequence[idx_b],
                chromosome.operation_sequence[idx_a],
            )
            chromosome.fitness = None

        # machine mutation referencing domains
        for gene_idx, op_idx in enumerate(chromosome.operation_sequence):
            if self.random.random() < self.config.mutation_rate_machine:
                domain = self.domains.machine_domains[op_idx]
                chromosome.machine_sequence[gene_idx] = int(self.random.choice(list(domain)))
                chromosome.fitness = None

        if self.domains.num_resources > 0:
            for gene_idx, op_idx in enumerate(chromosome.operation_sequence):
                flat_idx = self.domains.operation_ids[op_idx, 2]
                if not self.domains.requires_resource[flat_idx]:
                    continue
                if self.random.random() < self.config.mutation_rate_resource:
                    domain = self.domains.resource_domains[flat_idx]
                    chromosome.resource_sequence[gene_idx] = int(self.random.choice(list(domain)))
                    chromosome.fitness = None

        if self.domains.num_workers > 0:
            for gene_idx, op_idx in enumerate(chromosome.operation_sequence):
                machine_idx = chromosome.machine_sequence[gene_idx]
                if self.random.random() < self.config.mutation_rate_worker:
                    domain = self.domains.worker_domains[op_idx]
                    if domain.size > 0:
                        chromosome.worker_sequence[gene_idx] = int(self.random.choice(list(domain)))
                    else:
                        feasible = np.where(self.domains.worker_capability[:, machine_idx])[0]
                        if feasible.size == 0:
                            feasible = np.arange(self.domains.num_workers)
                        chromosome.worker_sequence[gene_idx] = int(self.random.choice(list(feasible)))
                    chromosome.fitness = None

                worker_idx = int(chromosome.worker_sequence[gene_idx])
                if (
                    worker_idx < 0
                    or worker_idx >= self.domains.num_workers
                    or not self.domains.worker_capability[worker_idx, machine_idx]
                ):
                    feasible = np.where(self.domains.worker_capability[:, machine_idx])[0]
                    if feasible.size == 0:
                        feasible = np.arange(self.domains.num_workers)
                    chromosome.worker_sequence[gene_idx] = int(self.random.choice(list(feasible)))
                    chromosome.fitness = None

    # ------------------------------------------------------------------
    # Simulated annealing neighbourhood
    # ------------------------------------------------------------------

    def _simulated_annealing(self, base: Chromosome, temperature: float) -> Chromosome:
        current = base.clone()
        if current.fitness is None:
            result = self.decoder.decode(
                current.operation_sequence,
                current.machine_sequence,
                current.resource_sequence,
                current.worker_sequence,
            )
            worker_balance = 0.0
            if self.config.objective_gamma > 0.0 and result.worker_loads is not None and result.worker_loads.size > 0:
                worker_balance = float(np.std(result.worker_loads))
            current.fitness = float(
                self.config.objective_alpha * result.makespan
                + self.config.objective_gamma * worker_balance
            )

        best = current.clone()
        temp = max(temperature, 1e-3)

        for _ in range(self.config.sa_iterations):
            neighbour = self._perturb(current)
            if neighbour.fitness is None:
                result = self.decoder.decode(
                    neighbour.operation_sequence,
                    neighbour.machine_sequence,
                    neighbour.resource_sequence,
                    neighbour.worker_sequence,
                )
                worker_balance = 0.0
                if self.config.objective_gamma > 0.0 and result.worker_loads is not None and result.worker_loads.size > 0:
                    worker_balance = float(np.std(result.worker_loads))
                neighbour.fitness = float(
                    self.config.objective_alpha * result.makespan
                    + self.config.objective_gamma * worker_balance
                )
            delta = neighbour.fitness - current.fitness
            if delta < 0 or self.random.random() < math.exp(-delta / temp):
                current = neighbour
                if current.fitness < best.fitness:
                    best = current.clone()
            temp *= self.config.sa_cooling
            if temp < 1e-3:
                temp = 1e-3

        return best

    def _perturb(self, chromosome: Chromosome) -> Chromosome:
        neighbour = chromosome.clone()
        move_candidates = ["swap", "reassign_machine", "reassign_resource"]
        if self.domains.num_workers > 0:
            move_candidates.append("reassign_worker")
        move_type = self.random.choice(move_candidates)
        if move_type == "swap":
            idx_a, idx_b = self.random.sample(range(neighbour.operation_sequence.size), 2)
            neighbour.operation_sequence[idx_a], neighbour.operation_sequence[idx_b] = (
                neighbour.operation_sequence[idx_b],
                neighbour.operation_sequence[idx_a],
            )
        elif move_type == "reassign_machine":
            gene_idx = self.random.randrange(neighbour.operation_sequence.size)
            op_idx = neighbour.operation_sequence[gene_idx]
            domain = self.domains.machine_domains[op_idx]
            neighbour.machine_sequence[gene_idx] = int(self.random.choice(list(domain)))
            if self.domains.num_workers > 0:
                machine_idx = neighbour.machine_sequence[gene_idx]
                worker_domain = self.domains.worker_domains[op_idx]
                if worker_domain.size > 0:
                    worker_idx = int(self.random.choice(list(worker_domain)))
                else:
                    feasible = np.where(self.domains.worker_capability[:, machine_idx])[0]
                    if feasible.size == 0:
                        feasible = np.arange(self.domains.num_workers)
                    worker_idx = int(self.random.choice(list(feasible)))
                neighbour.worker_sequence[gene_idx] = worker_idx
        elif move_type == "reassign_resource" and self.domains.num_resources > 0:
            gene_idx = self.random.randrange(neighbour.operation_sequence.size)
            op_idx = neighbour.operation_sequence[gene_idx]
            flat_idx = self.domains.operation_ids[op_idx, 2]
            if self.domains.requires_resource[flat_idx]:
                domain = self.domains.resource_domains[flat_idx]
                neighbour.resource_sequence[gene_idx] = int(self.random.choice(list(domain)))
        elif move_type == "reassign_worker" and self.domains.num_workers > 0:
            gene_idx = self.random.randrange(neighbour.operation_sequence.size)
            op_idx = neighbour.operation_sequence[gene_idx]
            machine_idx = neighbour.machine_sequence[gene_idx]
            domain = self.domains.worker_domains[op_idx]
            if domain.size > 0:
                neighbour.worker_sequence[gene_idx] = int(self.random.choice(list(domain)))
            else:
                feasible = np.where(self.domains.worker_capability[:, machine_idx])[0]
                if feasible.size == 0:
                    feasible = np.arange(self.domains.num_workers)
                neighbour.worker_sequence[gene_idx] = int(self.random.choice(list(feasible)))
        neighbour.fitness = None
        return neighbour

    # ------------------------------------------------------------------
    # Genetic operator primitives
    # ------------------------------------------------------------------

    def _order_crossover(self, target: np.ndarray, donor: np.ndarray) -> None:
        size = target.shape[0]
        cut_a, cut_b = sorted(self.random.sample(range(size), 2))
        donor_slice = donor[cut_a:cut_b]
        mask = ~np.isin(target, donor_slice)
        remainder = target[mask]
        target[:] = np.concatenate([donor_slice, remainder])

    def _uniform_crossover(self, target: np.ndarray, donor: np.ndarray) -> None:
        mask = np.random.rand(*target.shape) < 0.5
        target[mask] = donor[mask]


__all__ = ["HGSAConfig", "Chromosome", "HybridGASA"]
