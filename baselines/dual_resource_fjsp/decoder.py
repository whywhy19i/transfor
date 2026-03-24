from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .domains import InstanceDomains


@dataclass(slots=True)
class DecodeResult:
    makespan: float
    machine_finish_times: np.ndarray
    job_finish_times: np.ndarray
    worker_finish_times: np.ndarray | None = None
    worker_loads: np.ndarray | None = None


class ScheduleDecoder:
    """Decode OS/MS/RS chromosomes under homogeneous dynamic resources."""

    def __init__(self, domains: InstanceDomains):
        self.domains = domains
        self.num_ops = domains.operation_ids.shape[0]
        self.num_jobs = int(domains.job_lengths.shape[0])
        self.num_machines = int(domains.op_pt.shape[1])
        self.num_resources = int(domains.num_resources)
        self.num_workers = int(domains.num_workers)
        self.worker_domains = domains.worker_domains
        self.worker_capability = domains.worker_capability

    def decode(
        self,
        op_sequence: np.ndarray,
        machine_sequence: np.ndarray,
        resource_sequence: np.ndarray,
        worker_sequence: np.ndarray | None = None,
    ) -> DecodeResult:
        domains = self.domains
        job_next_op = np.zeros(self.num_jobs, dtype=np.int32)
        job_ready = np.zeros(self.num_jobs, dtype=np.float32)
        job_last_machine = np.full(self.num_jobs, -1, dtype=np.int32)

        machine_ready = np.zeros(self.num_machines, dtype=np.float32)

        if self.num_resources > 0:
            res_ready = np.zeros(self.num_resources, dtype=np.float32)
            res_position = domains.resource_init_positions.copy()
            if res_position.size != self.num_resources:
                res_position = np.full(self.num_resources, 0, dtype=np.int32)
        else:
            res_ready = np.zeros(0, dtype=np.float32)
            res_position = np.zeros(0, dtype=np.int32)

        if self.num_workers > 0:
            worker_ready = np.zeros(self.num_workers, dtype=np.float32)
            worker_loads = np.zeros(self.num_workers, dtype=np.float32)
        else:
            worker_ready = np.zeros(0, dtype=np.float32)
            worker_loads = np.zeros(0, dtype=np.float32)

        scheduled_flags = np.zeros_like(op_sequence, dtype=bool)
        op_scheduled = np.zeros(self.num_ops, dtype=bool)

        makespan = 0.0
        iterations = 0
        max_iterations = self.num_ops * 3  # safety guard

        while not scheduled_flags.all():
            progress = False
            iterations += 1
            if iterations > max_iterations:
                raise RuntimeError("Decoder failed to produce a complete schedule.")

            for gene_idx, op_idx in enumerate(op_sequence):
                if scheduled_flags[gene_idx]:
                    continue

                job_idx, local_op_idx, flat_idx = domains.operation_ids[op_idx]
                if job_next_op[job_idx] != local_op_idx:
                    continue

                machine_choices = domains.machine_domains[op_idx]
                if machine_choices.ndim == 0:
                    machine_choices = machine_choices.reshape(1)
                ms_gene = machine_sequence[gene_idx]
                machine_idx = int(machine_choices[np.mod(ms_gene, machine_choices.size)])

                if self.num_workers > 0:
                    worker_candidates = self.worker_domains[op_idx]
                    gene_val = worker_sequence[gene_idx] if worker_sequence is not None else 0
                    if worker_candidates.size > 0:
                        worker_idx = int(worker_candidates[np.mod(gene_val, worker_candidates.size)])
                    else:
                        feasible = np.where(self.worker_capability[:, machine_idx])[0]
                        if feasible.size == 0:
                            raise RuntimeError("No available worker can operate selected machine")
                        worker_idx = int(feasible[np.mod(gene_val, feasible.size)])

                    if not self.worker_capability[worker_idx, machine_idx]:
                        feasible = np.where(self.worker_capability[:, machine_idx])[0]
                        if feasible.size == 0:
                            raise RuntimeError("No available worker can operate selected machine")
                        worker_idx = int(feasible[np.mod(gene_val, feasible.size)])
                else:
                    worker_idx = -1

                start_time = self._earliest_start(
                    job_idx,
                    machine_idx,
                    worker_idx,
                    job_ready,
                    job_last_machine,
                    machine_ready,
                    res_ready,
                    res_position,
                    domains,
                    flat_idx,
                    worker_ready,
                )

                processing_time = float(domains.op_pt[flat_idx, machine_idx])
                finish_time = start_time + processing_time

                if domains.requires_resource[flat_idx] and self.num_resources > 0:
                    res_idx = self._select_resource(
                        resource_sequence[gene_idx],
                        domains.resource_domains[flat_idx],
                        machine_idx,
                        res_ready,
                        res_position,
                        domains,
                    )
                    res_ready[res_idx] = finish_time
                    res_position[res_idx] = machine_idx

                job_ready[job_idx] = finish_time
                job_last_machine[job_idx] = machine_idx
                job_next_op[job_idx] += 1
                machine_ready[machine_idx] = finish_time
                if worker_idx >= 0 and worker_ready.size > 0:
                    worker_ready[worker_idx] = finish_time
                    worker_loads[worker_idx] += processing_time
                scheduled_flags[gene_idx] = True
                op_scheduled[op_idx] = True
                makespan = max(makespan, finish_time)
                progress = True

            if not progress:
                raise RuntimeError("Decoder stalled: unable to schedule remaining operations.")

        return DecodeResult(
            makespan=makespan,
            machine_finish_times=machine_ready,
            job_finish_times=job_ready,
            worker_finish_times=worker_ready if worker_ready.size > 0 else None,
            worker_loads=worker_loads if worker_loads.size > 0 else None,
        )

    def _earliest_start(
        self,
        job_idx: int,
        machine_idx: int,
        worker_idx: int,
        job_ready: np.ndarray,
        job_last_machine: np.ndarray,
        machine_ready: np.ndarray,
        res_ready: np.ndarray,
        res_position: np.ndarray,
        domains: InstanceDomains,
        flat_idx: int,
        worker_ready: np.ndarray,
    ) -> float:
        job_transfer = 0.0
        if job_last_machine[job_idx] >= 0 and domains.job_move_linear > 0.0:
            job_transfer = (
                domains.job_move_base
                + domains.job_move_linear * abs(job_last_machine[job_idx] - machine_idx)
            )
        elif job_last_machine[job_idx] >= 0 and domains.job_move_base > 0.0:
            job_transfer = domains.job_move_base

        ready_time = max(job_ready[job_idx] + job_transfer, machine_ready[machine_idx])
        if worker_idx >= 0 and worker_ready.size > 0:
            ready_time = max(ready_time, worker_ready[worker_idx])

        if domains.requires_resource[flat_idx] and self.num_resources > 0:
            best_ready = np.inf
            for res_idx in range(self.num_resources):
                travel = (
                    domains.resource_move_base
                    + domains.resource_move_linear * abs(res_position[res_idx] - machine_idx)
                )
                candidate = res_ready[res_idx] + travel
                best_ready = min(best_ready, candidate)
            ready_time = max(ready_time, best_ready)

        return ready_time

    def _select_resource(
        self,
        gene_value: int,
        feasible_resources: np.ndarray,
        machine_idx: int,
        res_ready: np.ndarray,
        res_position: np.ndarray,
        domains: InstanceDomains,
    ) -> int:
        """Choose the resource that reaches the machine earliest."""

        if feasible_resources.size == 0:
            feasible_resources = np.arange(self.num_resources, dtype=np.int32)

        best_idx = int(feasible_resources[0])
        best_ready = np.inf
        ties: list[int] = []

        for candidate in feasible_resources:
            candidate = int(candidate)
            travel = (
                domains.resource_move_base
                + domains.resource_move_linear * abs(res_position[candidate] - machine_idx)
            )
            ready_time = res_ready[candidate] + travel
            if ready_time < best_ready - 1e-9:
                best_ready = ready_time
                best_idx = candidate
                ties = [candidate]
            elif abs(ready_time - best_ready) <= 1e-9:
                ties.append(candidate)

        if len(ties) > 1:
            ties.sort()
            best_idx = int(ties[np.mod(gene_value, len(ties))])

        return best_idx
