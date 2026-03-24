"""Utilities for recording detailed schedule events from FJSP environments."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional

import numpy as np

try:
    from fjsp_env_dynamic import FJSPEnvWithDynamicResource
except ImportError:  # pragma: no cover - fallback for type hints
    FJSPEnvWithDynamicResource = None  # type: ignore


@dataclass
class ScheduleEvent:
    """Container describing a single scheduled operation."""

    step_index: int
    job_id: int
    op_id: int
    op_index: int
    machine_id: int
    resource_id: int
    start_time: float
    end_time: float
    processing_time: float
    job_available_time: float
    machine_available_time: float
    resource_available_time: Optional[float]
    job_move_time: float
    resource_move_time: float
    job_wait_time: float
    machine_wait_time: float
    resource_wait_time: float
    prev_machine: int
    resource_prev_position: Optional[int]
    resource_travel_start: Optional[float]
    resource_travel_end: Optional[float]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ScheduleRecorder:
    """Utility that wraps an environment and records rich scheduling events."""

    def __init__(self, env: Any):
        self.env = env
        self.events: List[ScheduleEvent] = []
        self._step_counter = 0

        self._is_dynamic = FJSPEnvWithDynamicResource is not None and isinstance(
            env, FJSPEnvWithDynamicResource  # type: ignore[arg-type]
        )

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------
    def step(self, action: np.ndarray):
        """Perform one environment step while capturing scheduling metadata."""

        action = np.asarray(action, dtype=int)
        if action.ndim == 0:
            action = action.reshape(1)

        if action.size != 1:
            raise ValueError('ScheduleRecorder currently supports single-env rollouts only.')

        pre_snapshot = self._capture_pre_step(int(action[0]))
        state, reward, done = self.env.step(action)
        self._capture_post_step(pre_snapshot)

        return state, reward, done

    # ------------------------------------------------------------------
    # Snapshot helpers
    # ------------------------------------------------------------------
    def _capture_pre_step(self, raw_action: int) -> Dict[str, Any]:
        env = self.env
        num_machines = env.number_of_machines

        job_id = int(raw_action // num_machines)
        machine_id = int(raw_action % num_machines)
        op_id = int(env.candidate[0, job_id])

        snapshot: Dict[str, Any] = {
            'job_id': job_id,
            'machine_id': machine_id,
            'op_id': op_id,
            'op_index': int(op_id - env.job_first_op_id[0, job_id]),
            'prev_machine': int(getattr(env, 'job_last_machine', np.full_like(env.mask, -1))[0, job_id])
            if hasattr(env, 'job_last_machine')
            else -1,
            'job_ready': float(env.true_candidate_free_time[0, job_id]) if hasattr(env, 'true_candidate_free_time') else 0.0,
            'machine_ready': float(env.true_mch_free_time[0, machine_id]) if hasattr(env, 'true_mch_free_time') else 0.0,
            'resource_positions': None,
            'resource_ready': None,
        }

        if self._is_dynamic:
            snapshot['resource_positions'] = np.asarray(self.env.resource_positions[0], dtype=int).copy()
            snapshot['resource_ready'] = np.asarray(self.env.true_resource_free_time[0], dtype=float).copy()

        return snapshot

    def _capture_post_step(self, snapshot: Dict[str, Any]) -> None:
        env = self.env
        job_id = snapshot['job_id']
        machine_id = snapshot['machine_id']
        op_id = snapshot['op_id']
        op_index = snapshot['op_index']

        completion_time = float(env.true_op_ct[0, op_id]) if hasattr(env, 'true_op_ct') else 0.0
        processing_time = float(env.true_op_pt[0, op_id, machine_id]) if hasattr(env, 'true_op_pt') else 0.0
        start_time = completion_time - processing_time

        prev_machine = snapshot['prev_machine']
        job_move_time = 0.0
        if self._is_dynamic and prev_machine >= 0:
            base = float(getattr(env, 'job_move_base_true', 0.0))
            linear = float(getattr(env, 'job_move_linear_true', 0.0))
            job_move_time = base + linear * abs(prev_machine - machine_id)

        job_ready_true = snapshot['job_ready'] + job_move_time
        job_wait_time = max(0.0, start_time - job_ready_true)
        machine_wait_time = max(0.0, start_time - snapshot['machine_ready'])

        resource_id = -1
        resource_move_time = 0.0
        resource_wait_time = 0.0
        resource_prev_position: Optional[int] = None
        resource_travel_start: Optional[float] = None
        resource_travel_end: Optional[float] = None
        resource_available_time: Optional[float] = None

        if self._is_dynamic:
            last_selected = getattr(env, 'last_selected_resources', None)
            if last_selected is not None:
                resource_id = int(last_selected[0])

            if resource_id is not None and resource_id >= 0:
                resource_prev_position = int(snapshot['resource_positions'][resource_id]) if snapshot['resource_positions'] is not None else None
                base = float(getattr(env, 'resource_move_base_true', 0.0))
                linear = float(getattr(env, 'resource_move_linear_true', 0.0))

                if resource_prev_position is not None:
                    resource_move_time = base + linear * abs(resource_prev_position - machine_id)

                resource_ready = snapshot['resource_ready'][resource_id] if snapshot['resource_ready'] is not None else 0.0
                resource_arrival = resource_ready + resource_move_time
                resource_wait_time = max(0.0, start_time - resource_arrival)
                resource_travel_start = resource_ready
                resource_travel_end = resource_arrival
                resource_available_time = resource_ready

        event = ScheduleEvent(
            step_index=self._step_counter,
            job_id=job_id,
            op_id=op_id,
            op_index=op_index,
            machine_id=machine_id,
            resource_id=resource_id,
            start_time=start_time,
            end_time=completion_time,
            processing_time=processing_time,
            job_available_time=snapshot['job_ready'],
            machine_available_time=snapshot['machine_ready'],
            resource_available_time=resource_available_time,
            job_move_time=job_move_time,
            resource_move_time=resource_move_time,
            job_wait_time=job_wait_time,
            machine_wait_time=machine_wait_time,
            resource_wait_time=resource_wait_time,
            prev_machine=prev_machine,
            resource_prev_position=resource_prev_position,
            resource_travel_start=resource_travel_start,
            resource_travel_end=resource_travel_end,
        )

        self.events.append(event)
        self._step_counter += 1

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------
    def to_dataframe(self):
        import pandas as pd

        return pd.DataFrame([e.to_dict() for e in self.events])

    def reset(self):
        self.events.clear()
        self._step_counter = 0
