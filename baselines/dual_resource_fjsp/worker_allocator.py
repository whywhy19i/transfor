from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class WorkerAllocationResult:
    selected_indices: np.ndarray
    capability_matrix: np.ndarray


def greedy_worker_allocation(
    initial_matrix: np.ndarray,
    num_selected: int | None = None,
) -> WorkerAllocationResult:
    """Apply a lightweight greedy allocation inspired by the paper's RGA rules.

    The procedure keeps the project conventions: no training costs, only ensuring
    sufficient coverage for machines and balancing worker responsibility.
    """

    if initial_matrix.size == 0:
        return WorkerAllocationResult(
            selected_indices=np.zeros(0, dtype=np.int32),
            capability_matrix=initial_matrix.astype(bool, copy=True),
        )

    matrix = initial_matrix.astype(bool, copy=True)
    total_workers, num_machines = matrix.shape

    target_workers = num_selected if num_selected is not None and num_selected > 0 else total_workers
    target_workers = min(target_workers, total_workers)

    # Select workers with highest coverage first (Rule 1 analogue).
    coverage_counts = matrix.sum(axis=1)
    sorted_indices = np.argsort(-coverage_counts)
    selected_indices = list(sorted_indices[:target_workers])

    selected_matrix = matrix[selected_indices].copy()

    def _machine_coverage(mat: np.ndarray) -> np.ndarray:
        return mat.sum(axis=0)

    # Ensure every machine has at least one capable worker (Rule 2).
    machine_cov = _machine_coverage(selected_matrix)
    for machine_idx in range(num_machines):
        if machine_cov[machine_idx] > 0:
            continue
        # Prefer bringing in a worker that already has the skill.
        candidates = np.where(matrix[:, machine_idx])[0].tolist()
        replacement_made = False
        for candidate in candidates:
            if candidate in selected_indices:
                candidate_pos = selected_indices.index(candidate)
                selected_matrix[candidate_pos, machine_idx] = True
                replacement_made = True
                break
        if replacement_made:
            continue

        for candidate in candidates:
            # Swap in candidate with lowest coverage among selected workers.
            worst_idx = int(np.argmin(selected_matrix.sum(axis=1)))
            if selected_indices[worst_idx] == candidate:
                selected_matrix[worst_idx, machine_idx] = True
                replacement_made = True
                break
            if candidate not in selected_indices:
                selected_indices[worst_idx] = candidate
                selected_matrix[worst_idx] = matrix[candidate]
                replacement_made = True
                break
        if replacement_made:
            machine_cov = _machine_coverage(selected_matrix)
            continue

        # As a last resort, train the least loaded worker to handle this machine.
        target_worker = int(np.argmin(selected_matrix.sum(axis=1)))
        selected_matrix[target_worker, machine_idx] = True
        machine_cov[machine_idx] = 1

    # Reinforce bottleneck machines (Rule 3 analogue).
    machine_cov = _machine_coverage(selected_matrix)
    min_cov = machine_cov.min()
    bottleneck_machines = np.where(machine_cov == min_cov)[0]
    for machine_idx in bottleneck_machines:
        target_worker = int(np.argmin(selected_matrix.sum(axis=1)))
        selected_matrix[target_worker, machine_idx] = True

    # Balance workloads by letting low-skill workers learn an extra machine (Rule 4 analogue).
    worker_skills = selected_matrix.sum(axis=1)
    median_skill = np.median(worker_skills)
    for worker_idx, skill_count in enumerate(worker_skills):
        if skill_count >= median_skill:
            continue
        lacking_machines = np.where(~selected_matrix[worker_idx])[0]
        if lacking_machines.size == 0:
            continue
        preferred_machine = int(lacking_machines[0])
        selected_matrix[worker_idx, preferred_machine] = True

    return WorkerAllocationResult(
        selected_indices=np.asarray(selected_indices, dtype=np.int32),
        capability_matrix=selected_matrix.astype(bool, copy=False),
    )
