"""Command line utility for generating rich Gantt charts.*"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import torch

# Lazy-loaded modules that depend on params/configs
assemble_metadata = None
load_data_from_files = None
FJSPEnvWithDynamicResource = None
FJSPEnvForSameOpNums = None
RichGanttVisualizer = None
PPO_initialize = None
ResourcePPO = None
sample_action = None
greedy_select_action = None
heuristic_select_action = None
ScheduleRecorder = None


def _lazy_imports():
    global assemble_metadata, load_data_from_files
    global FJSPEnvWithDynamicResource, FJSPEnvForSameOpNums
    global RichGanttVisualizer
    global PPO_initialize, ResourcePPO
    global greedy_select_action, heuristic_select_action, sample_action
    global ScheduleRecorder

    if assemble_metadata is None:
        from data_utils import assemble_metadata as _assemble, load_data_from_files as _load

        assemble_metadata = _assemble
        load_data_from_files = _load

    if FJSPEnvWithDynamicResource is None or FJSPEnvForSameOpNums is None:
        from fjsp_env_dynamic import FJSPEnvWithDynamicResource as _dyn
        from fjsp_env_same_op_nums import FJSPEnvForSameOpNums as _static

        FJSPEnvWithDynamicResource = _dyn
        FJSPEnvForSameOpNums = _static

    if RichGanttVisualizer is None:
        from gantt_visualizer import RichGanttVisualizer as _viz

        RichGanttVisualizer = _viz

    if PPO_initialize is None:
        from model.PPO import PPO_initialize as _ppo_init

        PPO_initialize = _ppo_init

    if ResourcePPO is None:
        from model.resource_ppo import ResourcePPO as _resource_ppo

        ResourcePPO = _resource_ppo

    if greedy_select_action is None or heuristic_select_action is None or sample_action is None:
        from common_utils import greedy_select_action as _greedy, heuristic_select_action as _heuristic, sample_action as _sample

        greedy_select_action = _greedy
        heuristic_select_action = _heuristic
        sample_action = _sample

    if ScheduleRecorder is None:
        from schedule_logger import ScheduleRecorder as _rec

        ScheduleRecorder = _rec


def _parse_args():
    parser = argparse.ArgumentParser(description='Generate rich Gantt charts for FJSP schedules.')
    parser.add_argument('--methods', nargs='+', required=True,
                        choices=['drl', 'fifo', 'mor', 'spt', 'mwkr'],
                        help='Scheduling strategies to visualise.')
    parser.add_argument('--data_source', default='SD2', help='Data source directory name.')
    parser.add_argument('--dataset', required=True, help='Dataset folder under data/<data_source>.')
    parser.add_argument('--instance_id', type=int, default=1, help='1-based index of instance to visualise.')
    parser.add_argument('--output_dir', default='./gantt_reports', help='Directory to save figures/data.')
    parser.add_argument('--model_name', default=None,
                        help='Model filename (without extension) for DRL method. Defaults to dataset name.')
    parser.add_argument('--drl_mode', default='greedy', choices=['greedy', 'sample'],
                        help='Execution mode for DRL policy (greedy or sampling).')
    parser.add_argument('--sample_times', type=int, default=1,
                        help='Number of rollout samples when using sampling mode.')
    parser.add_argument('--sample_pick', default='best', choices=['best', 'index'],
                        help='How to select a rollout when sampling is enabled.')
    parser.add_argument('--sample_index', type=int, default=0,
                        help='Index of rollout to pick when sample_pick=index (0-based).')
    parser.add_argument('--show', action='store_true', help='Display the chart window interactively.')
    parser.add_argument('--no_show', dest='show', action='store_false', help='Do not display chart window.')
    parser.set_defaults(show=True)

    args, remaining = parser.parse_known_args()

    # Pass remaining arguments to params.py (e.g. device overrides)
    sys.argv = [sys.argv[0]] + remaining
    return args


def _should_use_dynamic(config) -> bool:
    return (getattr(config, 'action_mode', 'jm') != 'jm' or
            getattr(config, 'enable_dynamic_resource', False) or
            getattr(config, 'enable_job_movement', False))


def _build_env(n_j: int, n_m: int, config):
    global FJSPEnvForSameOpNums, FJSPEnvWithDynamicResource
    if not _should_use_dynamic(config):
        return FJSPEnvForSameOpNums(n_j, n_m)

    env_cfg = {
        'action_mode': getattr(config, 'action_mode', 'jm'),
        'enable_dynamic_resource': getattr(config, 'enable_dynamic_resource', False),
        'enable_job_movement': getattr(config, 'enable_job_movement', False),
        'num_dynamic_resources': getattr(config, 'num_dynamic_resources', 0),
        'resource_init_positions': getattr(config, 'resource_init_positions', []),
        'resource_move_base': getattr(config, 'resource_move_base', 0.0),
        'resource_move_linear': getattr(config, 'resource_move_linear', 0.0),
        'job_move_base': getattr(config, 'job_move_base', 0.0),
        'job_move_linear': getattr(config, 'job_move_linear', 0.0),
    }
    return FJSPEnvWithDynamicResource(n_j, n_m, env_cfg)


def _set_env_initial_data(env, job_list, op_list, resource_info=None, job_move_info=None):
    if isinstance(env, FJSPEnvWithDynamicResource):
        return env.set_initial_data(job_list, op_list,
                                    resource_info=resource_info,
                                    job_move_info=job_move_info)
    return env.set_initial_data(job_list, op_list)


def _load_instance(data_source: str, dataset: str, instance_id: int):
    global load_data_from_files, assemble_metadata
    directory = Path('data') / data_source / dataset
    job_lengths, op_pts, meta = load_data_from_files(str(directory))
    if not job_lengths:
        raise FileNotFoundError(f'No instances found under {directory}.')

    index = instance_id - 1
    if index < 0 or index >= len(job_lengths):
        raise IndexError(f'Instance id {instance_id} out of range (1..{len(job_lengths)}).')

    resource_info, job_move_info = assemble_metadata([meta[index]]) if meta else (None, None)
    return job_lengths[index], op_pts[index], resource_info, job_move_info


def _build_resource_observation(env, env_idx: int, job_idx: int, mch_idx: int, configs) -> np.ndarray:
    job_ready = float(env.true_candidate_free_time[env_idx, job_idx])
    machine_ready = float(env.true_mch_free_time[env_idx, mch_idx])
    base_ready = max(job_ready, machine_ready)

    num_resources = getattr(env, 'num_resources', 0)
    move_base = float(getattr(env, 'resource_move_base_true', 0.0))
    move_linear = float(getattr(env, 'resource_move_linear_true', 0.0))

    feats: List[float] = []
    for res_id in range(num_resources):
        res_free = float(env.true_resource_free_time[env_idx, res_id])
        res_pos = int(env.resource_positions[env_idx, res_id])
        move = float(move_base + move_linear * abs(res_pos - mch_idx))
        arrival = res_free + move
        wait = max(0.0, arrival - base_ready)
        feats.extend([res_free, move, arrival, wait])

    feats.extend([job_ready, machine_ready, float(env.current_makespan[env_idx])])

    extra_global = int(getattr(configs, 'resource_extra_global_feats', 0))
    if extra_global > 0:
        try:
            num_m = int(getattr(env, 'number_of_machines', 0))
            num_j = int(getattr(env, 'number_of_jobs', 0))
            heat = np.zeros(num_m, dtype=np.float32)
            requires = getattr(env, 'task_requires_resource', None)
            for j in range(num_j):
                if env.mask[env_idx, j] == 1:
                    continue
                op_idx_j = int(env.candidate[env_idx, j])
                if requires is not None and not bool(requires[env_idx, op_idx_j]):
                    continue
                for m in range(num_m):
                    if env.process_relation[env_idx, op_idx_j, m]:
                        heat[m] += 1.0
            sum_h = float(heat.sum())
            hm_cur = float(heat[mch_idx] / max(1.0, sum_h)) if sum_h > 0 else 0.0
            center_idx = int(np.argmax(heat)) if sum_h > 0 else 0
            center_norm = float(center_idx / max(1, num_m - 1))

            op_idx_here = int(env.candidate[env_idx, job_idx])
            denom = float(getattr(env, 'pt_upper_bound', 1.0) - getattr(env, 'pt_lower_bound', 0.0) + 1e-8)
            try:
                pt_true = float(env.true_op_pt[env_idx, op_idx_here, mch_idx]) / denom
            except Exception:
                pt_true = 0.0

            domains = getattr(env, 'resource_domains', None)
            if domains is not None and domains.shape[-1] > 0:
                feas_cnt = float(domains[env_idx, op_idx_here].sum())
                feas_ratio = feas_cnt / max(1.0, float(getattr(env, 'num_resources', 0) or 1.0))
            else:
                feas_ratio = 0.0

            rq_at_m = float(heat[mch_idx] / max(1.0, float(num_j)))
            extra_list = [hm_cur, center_norm, pt_true, feas_ratio, rq_at_m]
            feats.extend(extra_list[:extra_global])
        except Exception:
            feats.extend([0.0] * extra_global)
    return np.array(feats, dtype=np.float32)


def _maybe_apply_resource_agent(env, state, actions_np, resource_agent, configs):
    if resource_agent is None or getattr(env, 'num_resources', 0) <= 0:
        return
    if not getattr(env, 'enable_dynamic_resource', False):
        return

    n_m = env.number_of_machines
    candidate_np = state.candidate_tensor.cpu().numpy()
    chosen_job = actions_np // n_m
    chosen_mch = actions_np % n_m

    num_envs = getattr(env, 'number_of_envs', actions_np.shape[0])
    resource_assignments = np.full(num_envs, -1, dtype=int)
    assignments_applied = False

    for env_idx in range(num_envs):
        job_idx = int(chosen_job[env_idx])
        mch_idx = int(chosen_mch[env_idx])
        op_idx = int(candidate_np[env_idx, job_idx])

        requires = False
        if getattr(env, 'task_requires_resource', None) is not None:
            requires = bool(env.task_requires_resource[env_idx, op_idx])
        if not requires:
            continue

        domains = getattr(env, 'resource_domains', None)
        if domains is not None and not domains[env_idx, op_idx].any():
            continue

        obs_vec = _build_resource_observation(env, env_idx, job_idx, mch_idx, configs)
        res_mask = None
        if domains is not None:
            res_mask = domains[env_idx, op_idx].astype(np.float32)
        action_int = resource_agent.greedy_act(obs_vec, mask=res_mask)
        resource_assignments[env_idx] = action_int
        assignments_applied = True

    if assignments_applied:
        env.set_external_resource_assignment(resource_assignments)


def _rollout_episode(ppo, job_length, op_pt, resource_info, job_move_info, configs,
                     action_selector, resource_agent=None):
    env = _build_env(job_length.shape[0], op_pt.shape[1], configs)
    state = _set_env_initial_data(env, [job_length], [op_pt],
                                  resource_info=resource_info,
                                  job_move_info=job_move_info)
    recorder = ScheduleRecorder(env)

    while True:
        with torch.no_grad():
            pi, _ = ppo.policy(fea_j=state.fea_j_tensor,
                               op_mask=state.op_mask_tensor,
                               candidate=state.candidate_tensor,
                               fea_m=state.fea_m_tensor,
                               mch_mask=state.mch_mask_tensor,
                               comp_idx=state.comp_idx_tensor,
                               dynamic_pair_mask=state.dynamic_pair_mask_tensor,
                               fea_pairs=state.fea_pairs_tensor)

        action = action_selector(pi)
        actions_np = action.cpu().numpy()
        _maybe_apply_resource_agent(recorder.env, state, actions_np, resource_agent, configs)
        state, _, done = recorder.step(actions_np)
        if done.all():
            break

    return recorder.env, recorder.events


def _run_drl(job_length, op_pt, resource_info, job_move_info, configs, model_name: str,
             mode: str, sample_times: int, sample_pick: str, sample_index: int):
    global PPO_initialize, ScheduleRecorder, greedy_select_action, sample_action, ResourcePPO

    ppo = PPO_initialize()
    model_dir = Path('trained_network') / configs.model_source
    model_path = model_dir / f'{model_name}.pth'
    if not model_path.exists():
        raise FileNotFoundError(f'Model file not found: {model_path}')

    ppo.policy.load_state_dict(torch.load(model_path, map_location=configs.device))
    ppo.policy.eval()

    # Load resource agent if available
    resource_agent = None
    resource_model_path = model_path.with_name(model_path.stem + '_resource.pth')
    num_resources = 0
    if resource_info:
        num_resources = int(resource_info.get('num_dynamic_resources',
                                              resource_info.get('num_resources', 0)))
    if num_resources <= 0:
        num_resources = int(getattr(configs, 'num_dynamic_resources', 0))
    if resource_model_path.exists() and num_resources > 0:
        obs_dim = num_resources * 4 + 3 + int(getattr(configs, 'resource_extra_global_feats', 0))
        resource_agent = ResourcePPO(obs_dim, num_resources)
        resource_state = torch.load(resource_model_path, map_location=configs.device)
        resource_agent.policy.load_state_dict(resource_state)
        resource_agent.policy_old.load_state_dict(resource_agent.policy.state_dict())
        resource_agent.policy.eval()
        resource_agent.policy_old.eval()

    if mode == 'greedy':
        env, events = _rollout_episode(
            ppo, job_length, op_pt, resource_info, job_move_info, configs,
            action_selector=lambda pi: greedy_select_action(pi),
            resource_agent=resource_agent
        )
        return env, events, {'mode': 'greedy', 'makespan': float(env.current_makespan[0])}

    # Sampling mode
    sample_times = max(1, sample_times)
    results = []
    for idx in range(sample_times):
        env, events = _rollout_episode(
            ppo, job_length, op_pt, resource_info, job_move_info, configs,
            action_selector=lambda pi: sample_action(pi)[0],
            resource_agent=resource_agent
        )
        makespan = float(env.current_makespan[0])
        results.append({'env': env, 'events': events, 'makespan': makespan, 'trial': idx})

    if sample_pick == 'index':
        if sample_index < 0 or sample_index >= len(results):
            raise IndexError(f'sample_index {sample_index} out of range (0..{len(results)-1}).')
        choice = results[sample_index]
    else:  # best
        choice = min(results, key=lambda r: r['makespan'])

    info = {
        'mode': 'sample',
        'makespan': choice['makespan'],
        'trial': choice['trial'],
        'all_makespans': [r['makespan'] for r in results]
    }
    return choice['env'], choice['events'], info


def _run_heuristic(job_length, op_pt, resource_info, job_move_info, configs, method: str):
    global ScheduleRecorder, heuristic_select_action
    env = _build_env(job_length.shape[0], op_pt.shape[1], configs)
    state = _set_env_initial_data(env, [job_length], [op_pt],
                                  resource_info=resource_info,
                                  job_move_info=job_move_info)

    recorder = ScheduleRecorder(env)

    while True:
        action = heuristic_select_action(method.upper(), env)
        state, _, done = recorder.step(np.array([action]))
        if done.all():
            break

    info = {'mode': method.lower(), 'makespan': float(env.current_makespan[0])}
    return env, recorder.events, info


def main():
    args = _parse_args()
    from params import configs  # noqa: E402  (import after modifying sys.argv)

    configs.data_source = args.data_source
    configs.model_source = args.data_source
    configs.test_data = [args.dataset]

    _lazy_imports()

    job_length, op_pt, res_info, job_info = _load_instance(args.data_source, args.dataset, args.instance_id)

    methods: Dict[str, Callable[[], tuple]] = {}
    if 'drl' in args.methods:
        model_name = args.model_name or args.dataset

        def run_drl():
            return _run_drl(job_length, op_pt, res_info, job_info, configs, model_name,
                           mode=args.drl_mode, sample_times=args.sample_times,
                           sample_pick=args.sample_pick, sample_index=args.sample_index)

        methods['drl'] = run_drl

    for heuristic in ['fifo', 'mor', 'spt', 'mwkr']:
        if heuristic in args.methods:

            def make_runner(tag=heuristic):
                return lambda: _run_heuristic(job_length, op_pt, res_info, job_info, configs, tag)

            methods[heuristic] = make_runner()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for method, runner in methods.items():
        env, events, info = runner()
        num_resources = 0
        if hasattr(env, 'num_resources'):
            num_resources = int(getattr(env, 'num_resources', 0))
        elif events:
            num_resources = max((e.resource_id for e in events if e.resource_id >= 0), default=-1) + 1

        visualizer = RichGanttVisualizer()
        title = f'{method.upper()} Schedule ({args.dataset} #{args.instance_id})'
        if info and info.get('mode') == 'sample':
            title += f" | trial #{info['trial'] + 1} | makespan {info['makespan']:.2f}"
        else:
            title += f" | makespan {info.get('makespan', float(env.current_makespan[0])):.2f}"
        file_name = f'{method}_{args.dataset}_inst{args.instance_id}.png'
        save_path = str(output_dir / file_name)

        visualizer.plot(events, env.number_of_machines, env.number_of_jobs,
                        num_resources=num_resources,
                        title=title,
                        save_path=save_path,
                        show=args.show)

        if info:
            if info.get('mode') == 'sample' and info.get('all_makespans') is not None:
                makespan_list = ', '.join(f'{v:.1f}' for v in info['all_makespans'])
                print(f"[DRL sampling] makespans = [{makespan_list}] -> pick trial #{info['trial'] + 1} ({info['makespan']:.2f})")
            else:
                print(f"[{method.upper()}] makespan = {info.get('makespan', float(env.current_makespan[0])):.2f}")

        # Save raw events as CSV for reference
        try:
            import pandas as pd

            df = pd.DataFrame([ev.to_dict() for ev in events])
            csv_path = output_dir / f'{method}_{args.dataset}_inst{args.instance_id}.csv'
            df.to_csv(csv_path, index=False, encoding='utf-8-sig')
            print(f'事件详情已保存至 {csv_path}')
        except Exception as exc:  # pragma: no cover
            print(f'警告: 保存事件详情失败 - {exc}')


if __name__ == '__main__':
    main()
