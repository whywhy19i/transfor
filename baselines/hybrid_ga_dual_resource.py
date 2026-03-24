"""Hybrid genetic algorithm baseline for explicit dual-resource scheduling."""
from __future__ import annotations

import argparse
import dataclasses
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np

from common_utils import setup_seed
from data_utils import pack_data_from_config, assemble_metadata
from params import configs

# Project root injection keeps relative imports consistent with other baselines.
PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(slots=True)
class DualResourceChromosome:
    """Full encoding for dual-resource FJSP.

    Attributes:
        operation_sequence: job order section (length equals number of operations).
        machine_sequence: chosen machine per operation (same length as above).
        resource_sequence: chosen auxiliary resource per operation (same length).
        fitness: cached objective; lower is better.
    """

    operation_sequence: np.ndarray
    machine_sequence: np.ndarray
    resource_sequence: np.ndarray
    fitness: float | None = None

    def clone(self) -> "DualResourceChromosome":
        return DualResourceChromosome(
            self.operation_sequence.copy(),
            self.machine_sequence.copy(),
            self.resource_sequence.copy(),
            self.fitness,
        )


@dataclass(slots=True)
class DualResourceGAConfig:
    population: int = 40
    generations: int = 100
    crossover_rate: float = 0.9
    mutation_rate: float = 0.2
    mutation_rate_machine: float = 0.2
    mutation_rate_resource: float = 0.2
    tournament_size: int = 3
    seed: int | None = None
    dry_run: bool = False

    def resolve_seed(self) -> int:
        return configs.seed_test if self.seed is None else self.seed


class DualResourceDecoder:
    """Decode chromosomes by simulating the dual-resource environment.

    The concrete implementation should:
      * reconstruct per-operation metadata (compatible machines/resources, setup times);
      * iterate over the OS/MS/RS triplet to schedule operations;
      * track machine/resource availability, including travel or load/unload times;
      * return makespan (or other scalar objective) as fitness.

    Placeholders raise ``NotImplementedError`` to highlight gaps while keeping the
    surrounding GA structure testable.
    """

    def __init__(self, meta_entry: dict | None):
        self.meta_entry = meta_entry or {}

    def decode(self, chromosome: DualResourceChromosome) -> float:
        raise NotImplementedError("Dual-resource decoding must be implemented before execution")


class DualResourceHybridGA:
    """Hybrid GA shell with extension points for local search and decode logic."""

    def __init__(self, config: DualResourceGAConfig, decoder: DualResourceDecoder):
        self.config = config
        self.decoder = decoder
        self.population: list[DualResourceChromosome] = []

    # ------------------------------------------------------------------
    # Population management
    # ------------------------------------------------------------------

    def initialise_population(
        self,
        operation_domains: Sequence[int],
        machine_domains: Sequence[Sequence[int]],
        resource_domains: Sequence[Sequence[int]],
    ) -> None:
        """Create a population of feasible chromosomes.

        Args:
            operation_domains: flattened job identifiers for OS section.
            machine_domains: feasible machine ids per operation index.
            resource_domains: feasible resource ids per operation index.
        """

        self.population = [
            self._random_chromosome(operation_domains, machine_domains, resource_domains)
            for _ in range(self.config.population)
        ]

    def _random_chromosome(
        self,
        operation_domains: Sequence[int],
        machine_domains: Sequence[Sequence[int]],
        resource_domains: Sequence[Sequence[int]],
    ) -> DualResourceChromosome:
        os_section = np.array(operation_domains, dtype=np.int32)
        np.random.shuffle(os_section)

        ms_section = np.empty_like(os_section)
        rs_section = np.empty_like(os_section)
        for idx, machines in enumerate(machine_domains):
            ms_section[idx] = random.choice(list(machines))
        for idx, resources in enumerate(resource_domains):
            rs_section[idx] = random.choice(list(resources))
        return DualResourceChromosome(os_section, ms_section, rs_section)

    # ------------------------------------------------------------------
    # GA operators (placeholders where algorithm-specific logic belongs)
    # ------------------------------------------------------------------

    def evaluate(self, chromosome: DualResourceChromosome) -> float:
        if chromosome.fitness is None:
            chromosome.fitness = self.decoder.decode(chromosome)
        return chromosome.fitness

    def tournament_select(self) -> DualResourceChromosome:
        competitors = random.sample(self.population, self.config.tournament_size)
        return min(competitors, key=self.evaluate)

    def crossover(
        self, parent_a: DualResourceChromosome, parent_b: DualResourceChromosome
    ) -> DualResourceChromosome:
        if random.random() > self.config.crossover_rate:
            return parent_a.clone()
        child = parent_a.clone()
        self._order_crossover(child.operation_sequence, parent_b.operation_sequence)
        self._uniform_crossover(child.machine_sequence, parent_b.machine_sequence)
        self._uniform_crossover(child.resource_sequence, parent_b.resource_sequence)
        child.fitness = None
        return child

    def mutate(self, chromosome: DualResourceChromosome) -> None:
        if random.random() < self.config.mutation_rate:
            self._swap_mutation(chromosome.operation_sequence)
            chromosome.fitness = None
        self._gene_reassignment(
            chromosome.machine_sequence,
            self.config.mutation_rate_machine,
        )
        self._gene_reassignment(
            chromosome.resource_sequence,
            self.config.mutation_rate_resource,
        )

    def hybrid_local_search(self, chromosome: DualResourceChromosome) -> None:
        raise NotImplementedError("Attach tabu/ILS neighbourhoods here")

    # ------------------------------------------------------------------
    # Operator primitives
    # ------------------------------------------------------------------

    @staticmethod
    def _order_crossover(target: np.ndarray, donor: np.ndarray) -> None:
        size = target.shape[0]
        cut_a, cut_b = sorted(random.sample(range(size), 2))
        donor_slice = donor[cut_a:cut_b]
        mask = np.isin(target, donor_slice, invert=True)
        target[:] = np.concatenate([donor_slice, target[mask]])

    @staticmethod
    def _uniform_crossover(target: np.ndarray, donor: np.ndarray) -> None:
        mask = np.random.rand(*target.shape) < 0.5
        target[mask] = donor[mask]

    @staticmethod
    def _swap_mutation(values: np.ndarray) -> None:
        idx_a, idx_b = random.sample(range(values.shape[0]), 2)
        values[idx_a], values[idx_b] = values[idx_b], values[idx_a]

    @staticmethod
    def _gene_reassignment(values: np.ndarray, rate: float) -> None:
        for idx in range(values.shape[0]):
            if random.random() < rate:
                # Reassignment requires feasible domain knowledge; placeholder resets to self value.
                values[idx] = values[idx]

    # ------------------------------------------------------------------
    # Execution loop (high level)
    # ------------------------------------------------------------------

    def run(self) -> DualResourceChromosome:
        if not self.population:
            raise RuntimeError("Population is empty; call initialise_population first")

        best = min(self.population, key=self.evaluate).clone()
        for _ in range(self.config.generations):
            next_generation: list[DualResourceChromosome] = [best.clone()]
            while len(next_generation) < self.config.population:
                parent_a = self.tournament_select()
                parent_b = self.tournament_select()
                child = self.crossover(parent_a, parent_b)
                self.mutate(child)
                next_generation.append(child)
            for chromosome in next_generation:
                self.evaluate(chromosome)
                try:
                    self.hybrid_local_search(chromosome)
                except NotImplementedError:
                    continue
            self.population = next_generation
            elite = min(self.population, key=self.evaluate)
            if elite.fitness < best.fitness:
                best = elite.clone()
        return best


def build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--population", type=int, default=40)
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--crossover_rate", type=float, default=0.9)
    parser.add_argument("--mutation_rate", type=float, default=0.2)
    parser.add_argument("--mutation_rate_machine", type=float, default=0.2)
    parser.add_argument("--mutation_rate_resource", type=float, default=0.2)
    parser.add_argument("--tournament_size", type=int, default=3)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--dry_run", action="store_true", help="Skip GA execution for debugging")
    return parser


def parse_args(raw_args: Sequence[str] | None = None) -> DualResourceGAConfig:
    parser = build_cli()
    namespace = parser.parse_args(raw_args)
    ns = vars(namespace)
    ns.setdefault("dry_run", False)
    return DualResourceGAConfig(**ns)


def load_dataset() -> list[tuple[np.ndarray, np.ndarray, list | None]]:
    """Load datasets using the same helper as other baselines."""

    packed = pack_data_from_config(configs.data_source, configs.test_data)
    if not packed:
        raise FileNotFoundError("No dataset found; check --data_source/--test_data")
    return packed


@dataclass
class GAResult:
    makespans: np.ndarray
    stats: dict


def run_for_instance(instance_entry, ga_config: DualResourceGAConfig) -> GAResult:
    domains = _domains_from_tuple(instance_entry)
    if ga_config.population <= 0 or ga_config.generations <= 0:
        return GAResult(np.array([], dtype=np.float32), {"best": np.inf, "mean": np.inf, "std": 0.0})
    decoder = build_decoder(domains)
    ga = DualResourceHybridGA(ga_config, decoder)
    _initialise_ga_for_instance(ga, domains)
    if ga_config.dry_run:
        return GAResult(np.array([], dtype=np.float32), {"best": 0.0, "mean": 0.0, "std": 0.0})
    best = ga.run()
    best, scores = _decode_population(ga)
    return GAResult(scores, _summarise(scores))
    best = ga.run()
    best, scores = _decode_population(ga)
    return GAResult(scores, _summarise(scores))


def run_ga(config: DualResourceGAConfig) -> list[GAResult]:
    results = []
    dataset = load_dataset()
    for entry in dataset:
        result = run_for_instance(entry[0], config)
        results.append(result)
    return results


def main(raw_args: Sequence[str] | None = None) -> None:
    config = parse_args(raw_args)
    setup_seed(config.resolve_seed())
    results = run_ga(config)
    for idx, res in enumerate(results):
        print(f"Instance {idx}: best={res.stats['best']:.2f} mean={res.stats['mean']:.2f} std={res.stats['std']:.2f}")


if __name__ == "__main__":
    main()


@dataclass(slots=True)
class InstanceDomains:
    """Flattened per-operation feasibility information extracted from dataset metadata."""

    job_lengths: np.ndarray
    op_pt: np.ndarray
    operation_ids: np.ndarray
    machine_domains: list[np.ndarray]
    resource_domains: list[np.ndarray]
    processing_times: np.ndarray
    requires_resource: np.ndarray
    resource_move_base: float
    resource_move_linear: float
    resource_init_positions: np.ndarray
    job_move_base: float
    job_move_linear: float


def _extract_domains(job_lengths: np.ndarray, op_pt: np.ndarray, meta_entry: dict | None) -> InstanceDomains:
    """Translate metadata into flattened domain structures for GA initialisation."""

    if meta_entry and (meta_entry.get("resource_info") or meta_entry.get("job_move_info")):
        resource_info, job_move_info = assemble_metadata([meta_entry])
    else:
        resource_info = job_move_info = None

    num_jobs = int(job_lengths.shape[0])
    num_ops_total = op_pt.shape[0]
    num_machines = op_pt.shape[1]

    operation_ids = []
    machine_domains: list[np.ndarray] = []
    processing_times: list[np.ndarray] = []
    idx = 0
    for job in range(num_jobs):
        for local_op in range(int(job_lengths[job])):
            valid_machines = np.where(op_pt[idx] > 0)[0]
            if valid_machines.size == 0:
                raise ValueError("Operation has no feasible machine")
            machine_domains.append(valid_machines.astype(np.int32))
            processing_times.append(op_pt[idx][valid_machines].astype(np.float32))
            operation_ids.append((job, local_op, idx))
            idx += 1
    operation_ids_np = np.array(operation_ids, dtype=np.int32)

    resource_info = resource_info
    job_move_info = job_move_info

    if resource_info is None:
        requires = np.zeros(num_ops_total, dtype=bool)
        resource_domains = [np.arange(0, 1, dtype=np.int32) for _ in range(num_ops_total)]
        resource_move_base = resource_move_linear = 0.0
        resource_init_positions = np.zeros(1, dtype=np.int32)
    else:
        requires = resource_info.get("requires_resource")
        if requires is None:
            requires = np.zeros(num_ops_total, dtype=bool)
        requires = requires.astype(bool)
        if requires.ndim > 1:
            requires = requires[0]
        domains_raw = resource_info.get("resource_domains")
        if domains_raw is None:
            raise ValueError("resource_domains missing in metadata")
        if domains_raw.ndim > 2:
            domains_raw = domains_raw[0]
        num_resources = domains_raw.shape[1]
        resource_domains = []
        for op_idx in range(num_ops_total):
            feasible = np.where(domains_raw[op_idx])[0]
            if requires[op_idx] and feasible.size == 0:
                raise ValueError("Resource-required operation without feasible resources")
            if feasible.size == 0:
                feasible = np.arange(num_resources)
            resource_domains.append(feasible.astype(np.int32))
        resource_move_base = float(resource_info.get("resource_move_base", 0.0))
        resource_move_linear = float(resource_info.get("resource_move_linear", 0.0))
        resource_init_positions = np.asarray(resource_info.get("resource_init_positions", []), dtype=np.int32)
        if resource_init_positions.ndim == 0:
            resource_init_positions = resource_init_positions.reshape(1)

    job_move_base = float((job_move_info or {}).get("job_move_base", 0.0))
    job_move_linear = float((job_move_info or {}).get("job_move_linear", 0.0))

    return InstanceDomains(
        job_lengths=job_lengths.astype(np.int32),
        op_pt=op_pt.astype(np.float32),
        operation_ids=operation_ids_np,
        machine_domains=machine_domains,
        resource_domains=resource_domains,
        processing_times=np.array(processing_times, dtype=object),
        requires_resource=requires,
        resource_move_base=resource_move_base,
        resource_move_linear=resource_move_linear,
        resource_init_positions=resource_init_positions,
        job_move_base=job_move_base,
        job_move_linear=job_move_linear,
    )


class DualResourceContext:
    def __init__(self, domains: InstanceDomains):
        self.domains = domains
        self.num_ops = domains.operation_ids.shape[0]
        self.num_resources = (domains.resource_domains[0].shape[0]
                              if domains.resource_domains else 0)

    def initial_state(self):
        num_machines = self.domains.op_pt.shape[1]
        return dict(
            mch_ready=np.zeros(num_machines, dtype=np.float32),
            mch_busy_to=np.zeros(num_machines, dtype=np.float32),
            mch_last_op=np.full(num_machines, -1, dtype=np.int32),
            res_ready=np.zeros(self.domains.resource_init_positions.shape[-1], dtype=np.float32),
            res_position=self.domains.resource_init_positions.astype(np.int32).copy(),
            job_ready=np.zeros(int(self.domains.job_lengths.shape[0]), dtype=np.float32),
            job_last_machine=np.full(int(self.domains.job_lengths.shape[0]), -1, dtype=np.int32),
            job_completed_ops=np.zeros(int(self.domains.job_lengths.shape[0]), dtype=np.int32),
            job_required_ops_todo=self.domains.job_lengths.astype(np.int32).copy(),
            job_next_op_idx=np.zeros(int(self.domains.job_lengths.shape[0]), dtype=np.int32),
            op_scheduled=np.zeros(self.num_ops, dtype=bool),
        )


def _job_move_penalty(context_state, job_idx: int, machine_idx: int, domains: InstanceDomains) -> float:
    last_machine = context_state['job_last_machine'][job_idx]
    if last_machine < 0:
        return 0.0
    return (domains.job_move_base +
            domains.job_move_linear * abs(last_machine - machine_idx))


def _resource_travel_time(res_idx: int, machine_idx: int, context_state, domains: InstanceDomains) -> float:
    position = context_state['res_position'][res_idx]
    return (domains.resource_move_base +
            domains.resource_move_linear * abs(position - machine_idx))


def _schedule_operation(op_idx: int,
                        machine_idx: int,
                        res_idx: int | None,
                        context_state,
                        domains: InstanceDomains) -> float:
    job_idx, _, flat_idx = domains.operation_ids[op_idx]
    processing_time = domains.op_pt[flat_idx, machine_idx]
    job_ready = context_state['job_ready'][job_idx]
    job_transfer = _job_move_penalty(context_state, job_idx, machine_idx, domains)
    job_ready_with_transfer = job_ready + job_transfer
    machine_ready = context_state['mch_ready'][machine_idx]

    res_ready = 0.0
    if res_idx is not None:
        travel = _resource_travel_time(res_idx, machine_idx, context_state, domains)
        res_ready = context_state['res_ready'][res_idx] + travel

    start_time = max(job_ready_with_transfer, machine_ready, res_ready)
    finish_time = start_time + processing_time

    context_state['job_ready'][job_idx] = finish_time
    context_state['job_last_machine'][job_idx] = machine_idx
    context_state['mch_ready'][machine_idx] = finish_time
    context_state['mch_busy_to'][machine_idx] = finish_time
    context_state['mch_last_op'][machine_idx] = flat_idx

    if res_idx is not None:
        context_state['res_ready'][res_idx] = finish_time
        context_state['res_position'][res_idx] = machine_idx

    context_state['job_completed_ops'][job_idx] += 1
    context_state['job_next_op_idx'][job_idx] += 1
    context_state['op_scheduled'][op_idx] = True

    return finish_time


def _select_resource(op_idx: int, res_gene: int, domains: InstanceDomains) -> int | None:
    feasible = domains.resource_domains[op_idx]
    if feasible.size == 0:
        return None
    if res_gene in feasible:
        return int(res_gene)
    # fallback: map gene to nearest feasible id
    return int(feasible[np.mod(res_gene, feasible.size)])


class DualResourceDecoder:
    """Decode chromosomes by simulating the dual-resource environment."""

    def __init__(self, domains: InstanceDomains):
        self.domains = domains
        self.context = DualResourceContext(domains)

    def decode(self, chromosome: DualResourceChromosome) -> float:
        os_sequence = chromosome.operation_sequence
        ms_sequence = chromosome.machine_sequence
        rs_sequence = chromosome.resource_sequence

        state = self.context.initial_state()
        makespan = 0.0
        for idx, op_idx in enumerate(os_sequence):
            job_idx, local_op, flat_idx = self.domains.operation_ids[op_idx]
            if state['job_next_op_idx'][job_idx] != local_op:
                continue

            machine_candidates = self.domains.machine_domains[op_idx]
            machine_gene = ms_sequence[idx]
            machine_idx = int(machine_candidates[np.mod(machine_gene, machine_candidates.size)])

            resource_idx = None
            if self.domains.requires_resource[flat_idx]:
                resource_candidates = self.domains.resource_domains[flat_idx]
                resource_gene = rs_sequence[idx]
                resource_idx = _select_resource(flat_idx, resource_gene, self.domains)
                if resource_idx not in resource_candidates:
                    resource_idx = int(resource_candidates[np.mod(resource_gene, resource_candidates.size)])

            finish = _schedule_operation(flat_idx, machine_idx, resource_idx, state, self.domains)
            makespan = max(makespan, finish)

        if not state['op_scheduled'].all():
            raise ValueError("Incomplete schedule produced by decoder")
        return makespan


def build_decoder(domains: InstanceDomains) -> DualResourceDecoder:
    return DualResourceDecoder(domains)




def _flatten_operation_domain(domains: InstanceDomains) -> list[int]:
    return list(range(domains.operation_ids.shape[0]))


def _to_gene_domain(values: list[np.ndarray]) -> list[np.ndarray]:
    return [np.asarray(v, dtype=np.int32) for v in values]


def _initialise_ga_for_instance(ga: DualResourceHybridGA, domains: InstanceDomains) -> None:
    op_domain = _flatten_operation_domain(domains)
    machine_domains = _to_gene_domain(domains.machine_domains)
    resource_domains = _to_gene_domain(domains.resource_domains)
    ga.initialise_population(op_domain, machine_domains, resource_domains)


def _decode_population(ga: DualResourceHybridGA) -> Tuple[DualResourceChromosome, np.ndarray]:
    fitness = []
    for chrom in ga.population:
        fitness.append(ga.evaluate(chrom))
    scores = np.asarray(fitness, dtype=np.float32)
    best = ga.population[int(np.argmin(scores))]
    return best.clone(), scores


def _summarise(scores: np.ndarray) -> dict:
    return {
        "best": float(scores.min()),
        "mean": float(scores.mean()),
        "std": float(scores.std(ddof=1)) if scores.size > 1 else 0.0,
    }


def _domains_from_tuple(dataset_entry) -> InstanceDomains:
    job_length_list, op_pt_list, meta_list = dataset_entry
    job_lengths = job_length_list[0]
    op_pt = op_pt_list[0]
    meta_entry = meta_list[0] if meta_list else None
    return _extract_domains(job_lengths, op_pt, meta_entry)


__all__ = [
    "DualResourceGAConfig",
    "DualResourceChromosome",
    "InstanceDomains",
    "build_decoder",
    "_domains_from_tuple",
    "_initialise_ga_for_instance",
    "_decode_population",
    "_summarise",
    "run_for_instance",
    "run_ga",
    "main",
]
