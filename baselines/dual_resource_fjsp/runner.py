from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

import numpy as np

# Ensure project root is on sys.path when executed as a script.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

BASELINE_PARSER = argparse.ArgumentParser(description="Dual-resource HGSA baseline")
BASELINE_PARSER.add_argument("--population", type=int, default=50)
BASELINE_PARSER.add_argument("--generations", type=int, default=80)
BASELINE_PARSER.add_argument("--crossover_rate", type=float, default=0.9)
BASELINE_PARSER.add_argument("--mutation_rate_os", type=float, default=0.2)
BASELINE_PARSER.add_argument("--mutation_rate_machine", type=float, default=0.15)
BASELINE_PARSER.add_argument("--mutation_rate_resource", type=float, default=0.1)
BASELINE_PARSER.add_argument("--mutation_rate_worker", type=float, default=0.15)
BASELINE_PARSER.add_argument("--tournament_size", type=int, default=3)
BASELINE_PARSER.add_argument("--sa_iterations", type=int, default=40)
BASELINE_PARSER.add_argument("--sa_initial_temp", type=float, default=100.0)
BASELINE_PARSER.add_argument("--sa_cooling", type=float, default=0.92)
BASELINE_PARSER.add_argument("--seed", type=int, default=None)
BASELINE_PARSER.add_argument("--objective_alpha", type=float, default=None,
                             help="Override alpha weight for makespan (defaults to params)")
BASELINE_PARSER.add_argument("--objective_gamma", type=float, default=None,
                             help="Override gamma weight for worker load balance (defaults to params)")
BASELINE_PARSER.add_argument(
    "--save",
    action="store_true",
    help="Persist results under test_results/<data_source>/<test_data>",
)

try:
    _BASELINE_NAMESPACE, _BASELINE_REMAINING = BASELINE_PARSER.parse_known_args(sys.argv[1:])
except SystemExit as exc:
    # argparse already printed help/version; stop further initialisation.
    raise

# Leave remaining arguments for the global params parser
sys.argv = [sys.argv[0]] + _BASELINE_REMAINING

from common_utils import setup_seed
from data_utils import pack_data_from_config, build_worker_payload, build_dynamic_resource_payload
from params import configs

from baselines.dual_resource_fjsp.decoder import ScheduleDecoder
from baselines.dual_resource_fjsp.domains import extract_domains
from baselines.dual_resource_fjsp.hgsa import HGSAConfig, HybridGASA
from baselines.dual_resource_fjsp.worker_allocator import greedy_worker_allocation


def parse_config(raw_args: Sequence[str] | None = None) -> HGSAConfig:
    if raw_args is not None:
        namespace = BASELINE_PARSER.parse_args(raw_args)
    else:
        namespace = _BASELINE_NAMESPACE

    alpha = namespace.objective_alpha if namespace.objective_alpha is not None else configs.objective_alpha
    gamma = namespace.objective_gamma if namespace.objective_gamma is not None else configs.objective_gamma

    cfg = HGSAConfig(
        population=namespace.population,
        generations=namespace.generations,
        crossover_rate=namespace.crossover_rate,
        mutation_rate_os=namespace.mutation_rate_os,
        mutation_rate_machine=namespace.mutation_rate_machine,
        mutation_rate_resource=namespace.mutation_rate_resource,
        mutation_rate_worker=namespace.mutation_rate_worker,
        tournament_size=namespace.tournament_size,
        sa_iterations=namespace.sa_iterations,
        sa_initial_temp=namespace.sa_initial_temp,
        sa_cooling=namespace.sa_cooling,
        seed=namespace.seed,
        save_results=namespace.save,
        objective_alpha=float(alpha),
        objective_gamma=float(gamma),
    )
    return cfg


def _build_worker_domains(capability: np.ndarray, machine_domains: Sequence[np.ndarray]) -> list[np.ndarray]:
    if capability.size == 0:
        return [np.empty(0, dtype=np.int32) for _ in machine_domains]
    domains: list[np.ndarray] = []
    num_workers = capability.shape[0]
    for machines in machine_domains:
        feasible = np.where(capability[:, machines].any(axis=1))[0]
        if feasible.size == 0:
            feasible = np.arange(num_workers)
        domains.append(feasible.astype(np.int32))
    return domains


def run_baseline(config: HGSAConfig | None = None) -> list[dict]:
    cfg = config or HGSAConfig()
    seed = cfg.seed if cfg.seed is not None else configs.seed_test
    setup_seed(seed)

    dataset = pack_data_from_config(configs.data_source, configs.test_data)
    if not dataset:
        raise FileNotFoundError("Dataset not found; verify --data_source and --test_data.")

    all_results: list[dict] = []

    for data_index, ((job_lengths_list, op_pt_list, meta_list), data_name) in enumerate(dataset):
        if not job_lengths_list or not op_pt_list:
            print(f"[HGSA] {data_name}: no instances found under specified dataset, skip.")
            continue

        job_lengths = job_lengths_list[0]
        op_pt = op_pt_list[0]
        meta_entry = meta_list[0] if meta_list else None

        resource_info = meta_entry.get("resource_info") if meta_entry else None
        job_move_info = meta_entry.get("job_move_info") if meta_entry else None
        worker_info = meta_entry.get("worker_info") if meta_entry else None

        need_resource = getattr(configs, "enable_dynamic_resource", False) or getattr(configs, "action_mode", "jm") != "jm"
        need_job_move = getattr(configs, "enable_job_movement", False)

        if (resource_info is None and need_resource) or (job_move_info is None and need_job_move):
            res_payload, job_payload = build_dynamic_resource_payload([job_lengths], [op_pt], configs, seed=seed + data_index)
            if resource_info is None and res_payload is not None:
                resource_info = {
                    'enable_dynamic_resource': res_payload.get('enable_dynamic_resource', False),
                    'num_dynamic_resources': int(res_payload.get('num_dynamic_resources', 0)),
                    'resource_init_positions': np.asarray(res_payload.get('resource_init_positions', []), dtype=int)[0]
                    if res_payload.get('resource_init_positions') is not None else np.zeros(0, dtype=int),
                    'requires_resource': np.asarray(res_payload.get('requires_resource', []), dtype=bool)[0]
                    if res_payload.get('requires_resource') is not None else np.zeros(op_pt.shape[0], dtype=bool),
                    'resource_domains': np.asarray(res_payload.get('resource_domains', []), dtype=bool)[0]
                    if res_payload.get('resource_domains') is not None else np.ones((op_pt.shape[0], int(res_payload.get('num_dynamic_resources', 0))), dtype=bool),
                    'resource_move_base': res_payload.get('resource_move_base', 0.0),
                    'resource_move_linear': res_payload.get('resource_move_linear', 0.0),
                }
            if job_move_info is None and job_payload is not None:
                job_move_info = {
                    'enable_job_movement': job_payload.get('enable_job_movement', False),
                    'job_move_base': job_payload.get('job_move_base', 0.0),
                    'job_move_linear': job_payload.get('job_move_linear', 0.0),
                }

        meta_compiled = {
            'resource_info': resource_info,
            'job_move_info': job_move_info,
            'worker_info': worker_info,
        }

        domains = extract_domains(job_lengths, op_pt, meta_compiled)

        worker_capability = None
        if domains.num_workers > 0 and domains.worker_capability.size > 0:
            worker_capability = domains.worker_capability.copy()
        elif getattr(configs, "enable_worker_constraint", False):
            worker_payload = build_worker_payload([job_lengths], [op_pt], configs, seed=seed + data_index)
            if worker_payload is not None:
                capability = worker_payload['worker_capability_matrix']
                if capability.ndim == 3:
                    capability = capability[0]
                worker_capability = capability.astype(bool)

        if worker_capability is not None and worker_capability.size > 0:
            target_workers = getattr(configs, 'num_workers', 0)
            if target_workers <= 0:
                target_workers = worker_capability.shape[0]
            allocation = greedy_worker_allocation(worker_capability, target_workers)
            domains.num_workers = int(allocation.capability_matrix.shape[0])
            domains.worker_capability = allocation.capability_matrix.copy()
            domains.worker_domains = _build_worker_domains(domains.worker_capability, domains.machine_domains)
        else:
            domains.num_workers = 0
            domains.worker_capability = np.zeros((0, domains.op_pt.shape[1]), dtype=bool)
            domains.worker_domains = [np.empty(0, dtype=np.int32) for _ in domains.machine_domains]

        decoder = ScheduleDecoder(domains)
        hgsa = HybridGASA(domains, decoder, cfg)
        hgsa.initialise_population()

        start = time.perf_counter()
        best = hgsa.run()
        elapsed = time.perf_counter() - start

        best_result = decoder.decode(
            best.operation_sequence,
            best.machine_sequence,
            best.resource_sequence,
            best.worker_sequence,
        )
        worker_std = 0.0
        if best_result.worker_loads is not None and best_result.worker_loads.size > 0:
            worker_std = float(np.std(best_result.worker_loads))
        objective_value = float(cfg.objective_alpha * best_result.makespan + cfg.objective_gamma * worker_std)
        stats = {
            "data_name": data_name,
            "makespan": float(best_result.makespan),
            "worker_load_std": worker_std,
            "objective": objective_value,
            "runtime": float(elapsed),
            "num_workers": int(domains.num_workers),
            "config": asdict(cfg),
        }
        all_results.append(stats)
        print(
            f"[HGSA] {data_name}: makespan={stats['makespan']:.2f}, "
            f"worker_std={worker_std:.2f}, runtime={stats['runtime']:.2f}s"
        )

        if cfg.save_results:
            _persist_result(data_name, best_result, elapsed, cfg, objective_value)

    return all_results


def _persist_result(data_name: str, result, runtime: float, cfg: HGSAConfig, objective_value: float) -> None:
    save_dir = Path("test_results") / configs.data_source / data_name
    save_dir.mkdir(parents=True, exist_ok=True)
    worker_std = 0.0
    if result.worker_loads is not None and result.worker_loads.size > 0:
        worker_std = float(np.std(result.worker_loads))
    array = np.array([[result.makespan, worker_std, runtime, objective_value]], dtype=np.float32)
    np.save(save_dir / "Result_HGSA.npy", array)
    with (save_dir / "Result_HGSA.txt").open("w", encoding="utf-8") as fh:
        fh.write(f"makespan: {result.makespan:.2f}\n")
        fh.write(f"worker_std: {worker_std:.4f}\n")
        fh.write(f"objective: {objective_value:.4f}\n")
        fh.write(f"runtime: {runtime:.4f}s\n")
        fh.write(f"config: {cfg}\n")


def main(raw_args: Sequence[str] | None = None) -> None:
    config = parse_config(raw_args)
    run_baseline(config)


if __name__ == "__main__":
    main()
