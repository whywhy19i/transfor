from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from data_utils import assemble_metadata


@dataclass(slots=True)
class InstanceDomains:
    job_lengths: np.ndarray  # shape [J]
    op_pt: np.ndarray  # shape [N, M]
    operation_ids: np.ndarray  # shape [N, 3] -> (job_idx, local_op_idx, flat_idx)
    machine_domains: List[np.ndarray]
    requires_resource: np.ndarray  # shape [N]
    resource_domains: List[np.ndarray]
    num_resources: int
    resource_move_base: float
    resource_move_linear: float
    resource_init_positions: np.ndarray
    job_move_base: float
    job_move_linear: float
    num_workers: int
    worker_domains: List[np.ndarray]
    worker_capability: np.ndarray  # shape [W, M]


def extract_domains(
    job_length: np.ndarray,
    op_pt: np.ndarray,
    meta_entry: dict | None,
) -> InstanceDomains:
    """Convert raw dataset structures into flattened domains for GA decoding."""

    if meta_entry and (meta_entry.get("resource_info") or meta_entry.get("job_move_info")):
        resource_info, job_move_info = assemble_metadata([meta_entry])
    else:
        resource_info = job_move_info = None

    num_jobs = int(job_length.shape[0])
    num_ops_total = int(op_pt.shape[0])
    num_machines = int(op_pt.shape[1])

    operation_ids: list[tuple[int, int, int]] = []
    machine_domains: list[np.ndarray] = []

    flat_idx = 0
    for job_idx in range(num_jobs):
        ops_in_job = int(job_length[job_idx])
        for local_op in range(ops_in_job):
            feasible_machines = np.where(op_pt[flat_idx] > 0)[0]
            if feasible_machines.size == 0:
                raise ValueError(f"Operation {flat_idx} of job {job_idx} has no feasible machines")
            machine_domains.append(feasible_machines.astype(np.int32))
            operation_ids.append((job_idx, local_op, flat_idx))
            flat_idx += 1

    operation_ids_np = np.asarray(operation_ids, dtype=np.int32)

    if resource_info is None:
        requires_resource = np.zeros(num_ops_total, dtype=bool)
        num_resources = int((resource_info or {}).get("num_dynamic_resources", 0))
        if num_resources <= 0:
            num_resources = 0
        resource_domains = [
            np.arange(num_resources, dtype=np.int32) if num_resources > 0 else np.empty(0, dtype=np.int32)
            for _ in range(num_ops_total)
        ]
        resource_move_base = resource_move_linear = 0.0
        resource_init_positions = np.zeros(num_resources if num_resources > 0 else 0, dtype=np.int32)
    else:
        requires_resource = resource_info.get("requires_resource")
        if requires_resource is None:
            requires_resource = np.zeros(num_ops_total, dtype=bool)
        requires_resource = np.asarray(requires_resource, dtype=bool)
        if requires_resource.ndim > 1:
            requires_resource = requires_resource[0]

        domains_raw = resource_info.get("resource_domains")
        if domains_raw is None:
            raise ValueError("resource_domains missing in metadata.")
        domains_raw = np.asarray(domains_raw, dtype=bool)
        if domains_raw.ndim == 3:
            domains_raw = domains_raw[0]
        num_resources = int(domains_raw.shape[1])

        resource_domains = []
        for op_idx in range(num_ops_total):
            feasible = np.where(domains_raw[op_idx])[0]
            if feasible.size == 0:
                # homogeneous resources → allow all resources
                feasible = np.arange(num_resources)
            resource_domains.append(feasible.astype(np.int32))

        resource_move_base = float(resource_info.get("resource_move_base", 0.0))
        resource_move_linear = float(resource_info.get("resource_move_linear", 0.0))
        resource_init_positions = np.asarray(
            resource_info.get("resource_init_positions", np.zeros(num_resources, dtype=np.int32)),
            dtype=np.int32,
        )
        if resource_init_positions.ndim == 2:
            resource_init_positions = resource_init_positions[0]

    worker_info = meta_entry.get("worker_info") if meta_entry else None
    if worker_info and worker_info.get("enable_worker_constraint", False):
        capability = np.asarray(worker_info.get("worker_capability_matrix", []), dtype=bool)
        if capability.ndim == 3:
            capability = capability[0]
        num_workers = int(worker_info.get("num_workers", capability.shape[0]))
        if capability.size == 0:
            capability = np.ones((num_workers, num_machines), dtype=bool)
        if capability.shape[0] != num_workers:
            capability = np.resize(capability, (num_workers, capability.shape[1]))
        if capability.shape[1] != num_machines:
            capability = np.resize(capability, (num_workers, num_machines))
        capability = capability.astype(bool)
    else:
        num_workers = 0
        capability = np.zeros((0, num_machines), dtype=bool)

    worker_domains: list[np.ndarray] = []
    if num_workers > 0:
        for machine_domain in machine_domains:
            feasible_workers = np.where(capability[:, machine_domain].any(axis=1))[0]
            if feasible_workers.size == 0:
                feasible_workers = np.arange(num_workers)
            worker_domains.append(feasible_workers.astype(np.int32))
    else:
        worker_domains = [np.empty(0, dtype=np.int32) for _ in range(num_ops_total)]

    job_move_base = float((job_move_info or {}).get("job_move_base", 0.0))
    job_move_linear = float((job_move_info or {}).get("job_move_linear", 0.0))

    return InstanceDomains(
        job_lengths=job_length.astype(np.int32),
        op_pt=op_pt.astype(np.float32),
        operation_ids=operation_ids_np,
        machine_domains=machine_domains,
        requires_resource=requires_resource,
        resource_domains=resource_domains,
        num_resources=num_resources,
        resource_move_base=resource_move_base,
        resource_move_linear=resource_move_linear,
        resource_init_positions=resource_init_positions.astype(np.int32),
        job_move_base=job_move_base,
        job_move_linear=job_move_linear,
        num_workers=num_workers,
        worker_domains=worker_domains,
        worker_capability=capability.astype(bool),
    )
