import numpy as np
from typing import List, Sequence

from common_utils import available_mch_list_for_job, min_element_index
from data_utils import assemble_metadata, build_dynamic_resource_payload
from fjsp_env_dynamic import FJSPEnvWithDynamicResource
from fjsp_env_same_op_nums import FJSPEnvForSameOpNums
from params import configs

__all__ = [
    "create_random_priority",
    "clone_priority",
    "evaluate_priority_solution",
    "_should_use_dynamic_env",
    "_build_same_op_env",
    "_set_env_initial_data",
]


def _cfg_get(config, key, default=None):
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


def _should_use_dynamic_env(config) -> bool:
    return (
        _cfg_get(config, "action_mode", "jm") != "jm"
        or bool(_cfg_get(config, "enable_dynamic_resource", False))
        or bool(_cfg_get(config, "enable_job_movement", False))
    )


def _build_same_op_env(n_j: int, n_m: int, config) -> FJSPEnvForSameOpNums:
    if not _should_use_dynamic_env(config):
        return FJSPEnvForSameOpNums(n_j=n_j, n_m=n_m)

    env_cfg = {
        "action_mode": _cfg_get(config, "action_mode", "jm"),
        "enable_dynamic_resource": bool(_cfg_get(config, "enable_dynamic_resource", False)),
        "enable_job_movement": bool(_cfg_get(config, "enable_job_movement", False)),
        "num_dynamic_resources": int(_cfg_get(config, "num_dynamic_resources", 0)),
        "resource_init_positions": list(_cfg_get(config, "resource_init_positions", [])),
        "resource_move_base": float(_cfg_get(config, "resource_move_base", 0.0)),
        "resource_move_linear": float(_cfg_get(config, "resource_move_linear", 0.0)),
        "job_move_base": float(_cfg_get(config, "job_move_base", 0.0)),
        "job_move_linear": float(_cfg_get(config, "job_move_linear", 0.0)),
        "enable_resource_decision": bool(_cfg_get(config, "enable_resource_decision", False)),
        "resource_reward_coef": float(_cfg_get(config, "resource_reward_coef", 0.0)),
        "resource_adv_mix_coef": float(_cfg_get(config, "resource_adv_mix_coef", 0.0)),
        "resource_action_penalty": float(_cfg_get(config, "resource_action_penalty", 0.0)),
        "resource_extra_global_feats": int(_cfg_get(config, "resource_extra_global_feats", 0)),
        "resource_curriculum": bool(_cfg_get(config, "resource_curriculum", False)),
        "resource_curriculum_warmup": int(_cfg_get(config, "resource_curriculum_warmup", 0)),
        "disable_res_min_arrival_in_pairs": bool(_cfg_get(config, "disable_res_min_arrival_in_pairs", False)),
        "reward_mode": _cfg_get(config, "reward_mode", "dense_lb"),
        "reward_step_penalty": float(_cfg_get(config, "reward_step_penalty", 0.01)),
        "reward_finish_bonus": float(_cfg_get(config, "reward_finish_bonus", 1.0)),
        "reward_scale": float(_cfg_get(config, "reward_scale", 1.0)),
    }
    return FJSPEnvWithDynamicResource(n_j=n_j, n_m=n_m, config=env_cfg)


def _set_env_initial_data(env, job_list, op_list, resource_info=None, job_move_info=None):
    if isinstance(env, FJSPEnvWithDynamicResource):
        return env.set_initial_data(
            job_list,
            op_list,
            resource_info=resource_info,
            job_move_info=job_move_info,
        )
    return env.set_initial_data(job_list, op_list)


def _prepare_env(job_lengths: np.ndarray, op_pts: np.ndarray, meta_entry, seed: int):
    n_j = int(job_lengths.shape[0])
    _, n_m = op_pts.shape

    env = _build_same_op_env(n_j, n_m, configs)

    job_list = [job_lengths]
    op_list = [op_pts]

    res_info = job_move_info = None
    if meta_entry and (meta_entry.get("resource_info") or meta_entry.get("job_move_info")):
        res_info, job_move_info = assemble_metadata([meta_entry])

    if res_info is None and job_move_info is None:
        res_info, job_move_info = build_dynamic_resource_payload(
            job_list,
            op_list,
            configs,
            seed=seed,
        )

    _set_env_initial_data(env, job_list, op_list, res_info, job_move_info)
    return env


def evaluate_priority_solution(
    priorities: Sequence[np.ndarray],
    job_lengths: np.ndarray,
    op_pts: np.ndarray,
    meta_entry,
    seed: int,
) -> float:
    env = _prepare_env(job_lengths, op_pts, meta_entry, seed)

    n_j = job_lengths.shape[0]
    op_progress = np.zeros(n_j, dtype=int)

    while True:
        job_state = env.mask[0] == 0
        process_ready = env.candidate_free_time[0] <= env.next_schedule_time[0]
        ready_jobs = np.where(job_state & process_ready)[0]

        if ready_jobs.size == 0:
            candidate_free_time = env.candidate_free_time[0]
            ready_jobs = np.array(min_element_index(candidate_free_time))

        priority_values = []
        for job_idx in ready_jobs:
            op_idx = op_progress[job_idx]
            key = priorities[job_idx][op_idx]
            priority_values.append(key)
        chosen_job = ready_jobs[int(np.argmin(priority_values))]

        feasible_machines = available_mch_list_for_job(chosen_job, env)
        if len(feasible_machines) == 0:
            feasible_machines = np.where(~env.candidate_process_relation[0, chosen_job])[0]
        mch_ready_times = env.mch_free_time[0][feasible_machines]
        chosen_mch = feasible_machines[int(np.argmin(mch_ready_times))]

        action = chosen_job * env.number_of_machines + chosen_mch
        _, _, done = env.step(np.array([action]))

        op_progress[chosen_job] += 1

        if done:
            break

    return float(env.current_makespan[0])


def create_random_priority(job_lengths: Sequence[int]) -> List[np.ndarray]:
    return [np.random.rand(length).astype(np.float32) for length in job_lengths]


def clone_priority(priorities: Sequence[np.ndarray]) -> List[np.ndarray]:
    return [gene.copy() for gene in priorities]
