import time
import os
import sys
from pathlib import Path
import numpy as np
from common_utils import *
from params import configs
from tqdm import tqdm
from data_utils import pack_data_from_config, build_dynamic_resource_payload, assemble_metadata
from model.PPO import PPO_initialize
from common_utils import setup_seed
from fjsp_env_same_op_nums import FJSPEnvForSameOpNums
from fjsp_env_dynamic import FJSPEnvWithDynamicResource
from model.resource_ppo import ResourcePPO
from gantt_visualizer import visualize_fjsp_solution, RichGanttVisualizer
from schedule_logger import ScheduleRecorder

try:
    from ui.exporter import export_schedule_to_json
    from ui.state_builder import build_frames
except ImportError:  # UI package is optional at runtime
    export_schedule_to_json = None
    build_frames = None

os.environ["CUDA_VISIBLE_DEVICES"] = str(configs.device_id)
import torch

device = torch.device(configs.device)


def _strip_resource_suffix(path: Path) -> Path:
    stem = path.stem
    suffix = path.suffix
    if stem.endswith('_resource'):
        return path.with_name(stem[:-len('_resource')] + suffix)
    return path


def _load_policy_checkpoint(policy: torch.nn.Module, model_path: str) -> str:
    checkpoint_path = Path(model_path)
    state_dict = torch.load(checkpoint_path, map_location=device)
    try:
        policy.load_state_dict(state_dict)
        return str(checkpoint_path)
    except RuntimeError as err:
        err_msg = str(err)
        stripped_path = _strip_resource_suffix(checkpoint_path)
        if stripped_path != checkpoint_path and stripped_path.exists():
            if 'actor_body' in ''.join(state_dict.keys()) or 'Unexpected key(s) in state_dict' in err_msg:
                print(f"[info] 检测到资源策略权重 {checkpoint_path.name}，自动切换到主策略 {stripped_path.name}")
                base_state_dict = torch.load(stripped_path, map_location=device)
                policy.load_state_dict(base_state_dict)
                return str(stripped_path)
        raise


def _should_use_dynamic_env(config):
    return (getattr(config, 'action_mode', 'jm') != 'jm' or
            getattr(config, 'enable_dynamic_resource', False) or
            getattr(config, 'enable_job_movement', False))


def _build_same_op_env(n_j, n_m, config):
    if not _should_use_dynamic_env(config):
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
        'enable_resource_decision': getattr(config, 'enable_resource_decision', False),
        'resource_action_penalty': getattr(config, 'resource_action_penalty', 0.0),
        'disable_res_min_arrival_in_pairs': getattr(config, 'disable_res_min_arrival_in_pairs', False),
    }
    return FJSPEnvWithDynamicResource(n_j, n_m, env_cfg)


def _set_env_initial_data(env, job_length_list, op_pt_list,
                          resource_info=None, job_move_info=None):
    if isinstance(env, FJSPEnvWithDynamicResource):
        return env.set_initial_data(job_length_list, op_pt_list,
                                    resource_info=resource_info,
                                    job_move_info=job_move_info)
    return env.set_initial_data(job_length_list, op_pt_list)


def _resolve_resource_payload(job_list,
                              op_list,
                              meta_entries,
                              config,
                              seed_base):
    """Return resource/job metadata aligned with the current config."""
    meta_resource = meta_job = None
    if meta_entries:
        meta_resource, meta_job = assemble_metadata(meta_entries)

    enable_resource = bool(getattr(config, 'enable_dynamic_resource', False))
    desired_resources = int(getattr(config, 'num_dynamic_resources', 0))
    need_regen = False

    if enable_resource:
        current_resources = 0
        if meta_resource is not None:
            current_resources = int(meta_resource.get(
                'num_dynamic_resources',
                meta_resource.get('num_resources', 0)))
        if meta_resource is None:
            need_regen = True
        elif desired_resources > 0 and current_resources not in (desired_resources, 0):
            need_regen = True
    else:
        meta_resource = None

    regen_resource = regen_job = None
    if enable_resource and need_regen:
        regen_resource, regen_job = build_dynamic_resource_payload(
            job_list, op_list, config, seed=seed_base)

    resource_info = meta_resource
    if regen_resource is not None:
        resource_info = regen_resource

    job_info = meta_job
    if job_info is None and regen_job is not None:
        job_info = regen_job

    if job_info is None and getattr(config, 'enable_job_movement', False):
        _, regen_job_extra = build_dynamic_resource_payload(
            job_list, op_list, config, seed=seed_base)
        if regen_job_extra is not None:
            job_info = regen_job_extra

    return resource_info, job_info


def _build_resource_observation_eval(env, env_idx: int, job_idx: int, mch_idx: int) -> np.ndarray:
    job_ready = float(env.true_candidate_free_time[env_idx, job_idx])
    machine_ready = float(env.true_mch_free_time[env_idx, mch_idx])
    base_ready = max(job_ready, machine_ready)

    num_resources = getattr(env, 'num_resources', 0)
    move_base = float(getattr(env, 'resource_move_base_true', 0.0))
    move_linear = float(getattr(env, 'resource_move_linear_true', 0.0))
    feats: list[float] = []
    for res_id in range(num_resources):
        res_free = float(env.true_resource_free_time[env_idx, res_id])
        res_pos = int(env.resource_positions[env_idx, res_id])
        move = float(move_base + move_linear * abs(res_pos - mch_idx))
        arrival = res_free + move
        wait = max(0.0, arrival - base_ready)
        feats.extend([res_free, move, arrival, wait])

    feats.extend([job_ready, machine_ready, float(env.current_makespan[env_idx])])

    # Optional structural features (must match training if enabled)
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

            # pt_true normalized for current op-machine
            op_idx_here = int(env.candidate[env_idx, job_idx])
            denom = float(getattr(env, 'pt_upper_bound', 1.0) - getattr(env, 'pt_lower_bound', 0.0) + 1e-8)
            try:
                pt_true = float(env.true_op_pt[env_idx, op_idx_here, mch_idx]) / denom
            except Exception:
                pt_true = 0.0

            # feasible resources ratio for this op
            feas_ratio = 0.0
            domains = getattr(env, 'resource_domains', None)
            if domains is not None and domains.shape[-1] > 0:
                feas_cnt = float(domains[env_idx, op_idx_here].sum())
                feas_ratio = feas_cnt / max(1.0, float(getattr(env, 'num_resources', 0) or 1.0))

            # local queue length at current machine normalized by jobs
            rq_at_m = float(heat[mch_idx] / max(1.0, float(num_j)))

            extra_list = [hm_cur, center_norm, pt_true, feas_ratio, rq_at_m]
            feats.extend(extra_list[:extra_global])
        except Exception:
            feats.extend([0.0] * extra_global)
    return np.array(feats, dtype=np.float32)


def _maybe_apply_resource_agent(env, state, actions_np, resource_agent, n_m):
    if resource_agent is None or getattr(env, 'num_resources', 0) <= 0:
        return
    if not getattr(env, 'enable_dynamic_resource', False):
        return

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

        obs_vec = _build_resource_observation_eval(env, env_idx, job_idx, mch_idx)
        # Action mask: only allow feasible resources for this operation
        res_mask = None
        if getattr(env, 'resource_domains', None) is not None:
            res_mask = env.resource_domains[env_idx, op_idx].astype(np.float32)
        action_int = resource_agent.greedy_act(obs_vec, mask=res_mask)
        resource_assignments[env_idx] = action_int
        assignments_applied = True

    if assignments_applied:
        env.set_external_resource_assignment(resource_assignments)


ppo = PPO_initialize()
test_time = time.strftime("%Y%m%d_%H%M%S", time.localtime(time.time()))


def test_greedy_strategy(data_set, model_path, seed, data_name=None, collect_gantt=False,
                         gantt_save_dir="./gantt_results/testing", gantt_prefix="DRL",
                         gantt_instances=1, show_gantt=False, gantt_instance_indices=None,
                         rich_gantt=False, schedule_export_dir=None,
                         schedule_export_instances=None,
                         schedule_export_metadata=None,
                         schedule_export_prefix="schedule",
                         first_rollout_json_path=None,
                         first_rollout_metadata=None):
    """
        test the model on the given data using the greedy strategy
    :param data_set: test data
    :param model_path: the path of the model file
    :param seed: the seed for testing
    :return: the test results including the makespan and time
    """

    test_result_list = []
    gantt_count = 0

    if collect_gantt:
        os.makedirs(gantt_save_dir, exist_ok=True)

    setup_seed(seed)
    model_path = _load_policy_checkpoint(ppo.policy, model_path)
    ppo.policy.eval()

    job_lengths, op_pts, meta_info = data_set

    n_j = job_lengths[0].shape[0]
    n_op, n_m = op_pts[0].shape

    resource_state_dict = None
    resource_agent_available = (getattr(configs, 'hierarchical_mode', False) or
                                getattr(configs, 'enable_resource_decision', False))
    resource_model_path = os.path.splitext(model_path)[0] + '_resource.pth'
    if resource_agent_available and os.path.exists(resource_model_path):
        resource_state_dict = torch.load(resource_model_path, map_location=device)

    if collect_gantt and gantt_instance_indices is None:
        gantt_instance_indices = list(range(min(gantt_instances, len(job_lengths))))
    elif collect_gantt:
        gantt_instance_indices = [idx for idx in gantt_instance_indices if 0 <= idx < len(job_lengths)]
        if not gantt_instance_indices:
            collect_gantt = False

    export_enabled = bool(schedule_export_dir and export_schedule_to_json)
    if schedule_export_dir and not export_enabled:
        print("[warn] schedule export requested but ui package not available; skipping export")
    export_index_set = set(schedule_export_instances or []) if schedule_export_instances is not None else None

    first_rollout_enabled = bool(first_rollout_json_path) and export_schedule_to_json is not None
    if first_rollout_json_path and not first_rollout_enabled:
        print("[warn] first rollout export requested but ui package not available; skipping first-run export")
    first_rollout_path = Path(first_rollout_json_path) if first_rollout_enabled else None
    first_rollout_exported = False

    instance_limit = int(getattr(configs, 'test_instance_limit', -1))
    total_instances = len(job_lengths) if instance_limit < 0 else min(len(job_lengths), instance_limit)
    for i in tqdm(range(total_instances), file=sys.stdout, desc="progress", colour='blue'):
        env = _build_same_op_env(n_j=n_j, n_m=n_m, config=configs)
        job_list = [job_lengths[i]]
        op_list = [op_pts[i]]

        meta_entries = None
        if meta_info:
            meta_entry = meta_info[i]
            if meta_entry and (meta_entry.get('resource_info') or meta_entry.get('job_move_info')):
                meta_entries = [meta_entry]

        res_info, job_info = _resolve_resource_payload(
            job_list,
            op_list,
            meta_entries,
            configs,
            seed_base=getattr(configs, 'seed_test', 0) + i)
        state = _set_env_initial_data(env, job_list, op_list,
                                      resource_info=res_info,
                                      job_move_info=job_info)

        resource_agent = None
        if resource_state_dict is not None and getattr(env, 'num_resources', 0) > 0:
            num_resources = getattr(env, 'num_resources', getattr(configs, 'num_dynamic_resources', 0))
            if num_resources > 0:
                obs_dim = num_resources * 4 + 3 + int(getattr(configs, 'resource_extra_global_feats', 0))
                resource_agent = ResourcePPO(obs_dim, num_resources)
                resource_agent.policy.load_state_dict(resource_state_dict)
                resource_agent.policy_old.load_state_dict(resource_agent.policy.state_dict())

        should_collect = False
        recorder = None
        actions_history = []
        capture_first_rollout = first_rollout_enabled and not first_rollout_exported

        export_this_instance = False
        if export_enabled:
            export_this_instance = export_index_set is None or i in export_index_set

        if (collect_gantt and gantt_count < gantt_instances and i in (gantt_instance_indices or [])):
            should_collect = True
            recorder = ScheduleRecorder(env)
            actions_history = []  # backward compatibility for simple visualiser
        elif export_this_instance or capture_first_rollout:
            recorder = ScheduleRecorder(env)

        record_env = recorder.env if recorder is not None else env

        t1 = time.time()
        while True:

            with torch.no_grad():
                pi, _ = ppo.policy(fea_j=state.fea_j_tensor,  # [1, N, 8]
                                   op_mask=state.op_mask_tensor,  # [1, N, N]
                                   candidate=state.candidate_tensor,  # [1, J]
                                   fea_m=state.fea_m_tensor,  # [1, M, 6]
                                   mch_mask=state.mch_mask_tensor,  # [1, M, M]
                                   comp_idx=state.comp_idx_tensor,  # [1, M, M, J]
                                   dynamic_pair_mask=state.dynamic_pair_mask_tensor,
                                   fea_pairs=state.fea_pairs_tensor)  # [1, J, M]

            action = greedy_select_action(pi)
            action_np = action.cpu().numpy()

            _maybe_apply_resource_agent(record_env, state, action_np, resource_agent, n_m)

            if recorder is not None:
                if should_collect:
                    actions_history.append(int(action_np.item()))
                state, reward, done = recorder.step(action_np)
            else:
                state, reward, done = env.step(action_np)
            if done:
                break
        t2 = time.time()

        test_result_list.append([env.current_makespan[0], t2 - t1])

        if should_collect and recorder is not None:
            instance_label = f"{gantt_prefix}_{data_name or 'dataset'}_Instance_{i + 1}"
            timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(time.time()))
            if rich_gantt and recorder is not None:
                visualizer = RichGanttVisualizer()
                gantt_path = os.path.join(
                    gantt_save_dir,
                    f"gantt_{instance_label}_{timestamp}.png"
                )
                df_path = os.path.join(
                    gantt_save_dir,
                    f"schedule_{instance_label}_{timestamp}.csv"
                )
                visualizer.plot(
                    recorder.events,
                    n_machines=env.number_of_machines,
                    n_jobs=env.number_of_jobs,
                    num_resources=getattr(env, 'num_resources', getattr(env, 'num_dynamic_resources', 0)),
                    title=f"{gantt_prefix} Schedule ({data_name or 'dataset'} #{i + 1})",
                    save_path=gantt_path,
                    show=show_gantt
                )
                try:
                    recorder.to_dataframe().to_csv(df_path, index=False)
                    print(f"调度数据已保存到: {df_path}")
                except Exception as csv_err:  # pragma: no cover - logging only
                    print(f"保存调度数据失败: {csv_err}")
                print(f"甘特图已保存到: {gantt_path}")
                print(f"实例 {i + 1} - Makespan: {env.current_makespan[0]:.2f}, 步数: {len(recorder.events)}")
            else:
                visualize_fjsp_solution(
                    env,
                    method_name=instance_label,
                    actions_history=actions_history,
                    save_dir=gantt_save_dir,
                    show=show_gantt
                )
            gantt_count += 1

        if export_this_instance and recorder is not None and export_enabled:
            meta = schedule_export_metadata
            if meta is None:
                metadata_dict = {}
            elif hasattr(meta, "to_dict"):
                metadata_dict = meta.to_dict()  # type: ignore[assignment]
            else:
                metadata_dict = dict(meta)
            metadata_dict.setdefault("data_name", data_name or 'dataset')
            metadata_dict.setdefault("instance_index", i)
            metadata_dict.setdefault("makespan", float(env.current_makespan[0]))
            metadata_dict.setdefault("mode", "greedy")

            frames = build_frames(recorder.events) if build_frames else None
            export_path = Path(schedule_export_dir) / f"{schedule_export_prefix}_{data_name or 'dataset'}_{i+1}.json"
            try:
                export_schedule_to_json(
                    recorder.events,
                    export_path,
                    metadata=metadata_dict,
                    extra_frames=frames,
                )
                print(f"调度JSON已保存到: {export_path}")
            except Exception as err:
                print(f"导出调度JSON失败: {err}")

        if capture_first_rollout and recorder is not None and first_rollout_path is not None and not first_rollout_exported:
            metadata_dict = dict(first_rollout_metadata or {})
            metadata_dict.setdefault("instance_name", f"{data_name or 'dataset'}_{i + 1}")
            metadata_dict.setdefault("model_name", Path(model_path).stem)
            metadata_dict.setdefault("data_source", getattr(configs, 'data_source', 'unknown'))
            metadata_dict.setdefault("timestamp", time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()))
            metadata_dict.setdefault("config_overrides", {
                "test_mode": bool(getattr(configs, 'test_mode', False)),
                "sample_times": int(getattr(configs, 'sample_times', 1)),
            })

            first_frames = build_frames(recorder.events) if build_frames else None
            first_rollout_exported = True
            try:
                export_schedule_to_json(
                    recorder.events,
                    first_rollout_path,
                    metadata=metadata_dict,
                    extra_frames=first_frames,
                )
                print(f"首轮调度JSON已保存到: {first_rollout_path}")
            except Exception as err:
                print(f"首轮调度JSON导出失败: {err}")

    return np.array(test_result_list)


def test_sampling_strategy(data_set, model_path, sample_times, seed):
    """
        test the model on the given data using the sampling strategy
    :param data_set: test data
    :param model_path: the path of the model file
    :param seed: the seed for testing
    :return: the test results including the makespan and time
    """
    setup_seed(seed)
    test_result_list = []
    model_path = _load_policy_checkpoint(ppo.policy, model_path)
    ppo.policy.eval()

    job_lengths, op_pts, meta_info = data_set

    n_j = job_lengths[0].shape[0]
    n_op, n_m = op_pts[0].shape
    env = _build_same_op_env(n_j, n_m, configs)

    resource_state_dict = None
    resource_agent_available = (getattr(configs, 'hierarchical_mode', False) or
                                getattr(configs, 'enable_resource_decision', False))
    resource_model_path = os.path.splitext(model_path)[0] + '_resource.pth'
    if resource_agent_available and os.path.exists(resource_model_path):
        resource_state_dict = torch.load(resource_model_path, map_location=device)
    resource_agent = None
    if resource_state_dict is not None and getattr(env, 'num_resources', 0) > 0:
        num_resources = getattr(env, 'num_resources', getattr(configs, 'num_dynamic_resources', 0))
        if num_resources > 0:
            extra_global = int(getattr(configs, 'resource_extra_global_feats', 0))
            obs_dim = num_resources * 4 + 3 + extra_global
            resource_agent = ResourcePPO(obs_dim, num_resources)
            resource_agent.policy.load_state_dict(resource_state_dict)
            resource_agent.policy_old.load_state_dict(resource_agent.policy.state_dict())

    instance_limit = int(getattr(configs, 'test_instance_limit', -1))
    total_instances = len(job_lengths) if instance_limit < 0 else min(len(job_lengths), instance_limit)
    for i in tqdm(range(total_instances), file=sys.stdout, desc="progress", colour='blue'):
        # copy the testing environment
        JobLength_dataset = np.tile(np.expand_dims(job_lengths[i], axis=0), (sample_times, 1))
        OpPT_dataset = np.tile(np.expand_dims(op_pts[i], axis=0), (sample_times, 1, 1))

        job_list = [JobLength_dataset[j] for j in range(sample_times)]
        op_list = [OpPT_dataset[j] for j in range(sample_times)]

        meta_entries = None
        if meta_info:
            meta_entry = meta_info[i]
            if meta_entry and (meta_entry.get('resource_info') or meta_entry.get('job_move_info')):
                meta_entries = [meta_entry] * sample_times

        res_info, job_info = _resolve_resource_payload(
            job_list,
            op_list,
            meta_entries,
            configs,
            seed_base=getattr(configs, 'seed_test', 0) + i)

        state = _set_env_initial_data(env, job_list, op_list,
                                      resource_info=res_info,
                                      job_move_info=job_info)
        t1 = time.time()
        while True:

            with torch.no_grad():
                pi, _ = ppo.policy(fea_j=state.fea_j_tensor,  # [100, N, 8]
                                   op_mask=state.op_mask_tensor,  # [100, N, N]
                                   candidate=state.candidate_tensor,  # [100, J]
                                   fea_m=state.fea_m_tensor,  # [100, M, 6]
                                   mch_mask=state.mch_mask_tensor,  # [100, M, M]
                                   comp_idx=state.comp_idx_tensor,  # [100, M, M, J]
                                   dynamic_pair_mask=state.dynamic_pair_mask_tensor,  # [100, J, M]
                                   fea_pairs=state.fea_pairs_tensor)  # [100, J, M]

            action_envs, _ = sample_action(pi)
            actions_np = action_envs.cpu().numpy()
            _maybe_apply_resource_agent(env, state, actions_np, resource_agent, n_m)
            state, _, done = env.step(actions_np)
            if done.all():
                break

        t2 = time.time()
        best_makespan = np.min(env.current_makespan)
        test_result_list.append([best_makespan, t2 - t1])

    return np.array(test_result_list)


def main(config, flag_sample):
    """
        test the trained model following the config and save the results
    :param flag_sample: whether using the sampling strategy
    """
    setup_seed(config.seed_test)
    if not os.path.exists('./test_results'):
        os.makedirs('./test_results')

    # collect the path of test models
    test_model = []

    for model_name in config.test_model:
        test_model.append((f'./trained_network/{config.model_source}/{model_name}.pth', model_name))

    # collect the test data
    test_data = pack_data_from_config(config.data_source, config.test_data)

    if flag_sample:
        model_prefix = "DANIELS"
    else:
        model_prefix = "DANIELG"

    for data in test_data:
        print("-" * 25 + "Test Learned Model" + "-" * 25)
        print(f"test data name: {data[1]}")
        print(f"test mode: {model_prefix}")
        save_direc = f'./test_results/{config.data_source}/{data[1]}'
        if not os.path.exists(save_direc):
            os.makedirs(save_direc)

        for model in test_model:
            save_path = save_direc + f'/Result_{model_prefix}+{model[1]}_{data[1]}.npy'
            if (not os.path.exists(save_path)) or config.cover_flag:
                print(f"Model name : {model[1]}")
                print(f"data name: ./data/{config.data_source}/{data[1]}")

                if not flag_sample:
                    print("Test mode: Greedy")
                    result_5_times = []
                    # Greedy mode, test 5 times, record average time.
                    for j in range(5):
                        first_json_path = (
                            config.first_rollout_json_path
                            if (j == 0 and getattr(config, 'export_first_rollout', False))
                            else None
                        )
                        result = test_greedy_strategy(
                            data[0],
                            model[0],
                            config.seed_test,
                            data_name=data[1],
                            first_rollout_json_path=first_json_path,
                        )
                        result_5_times.append(result)
                    result_5_times = np.array(result_5_times)

                    save_result = np.mean(result_5_times, axis=0)
                    print("testing results:")
                    print(f"makespan(greedy): ", save_result[:, 0].mean())
                    print(f"time: ", save_result[:, 1].mean())

                    per_instance_makespans = result_5_times[:, :, 0].mean(axis=0)
                    avg_makespan = per_instance_makespans.mean()
                    closest_idx = int(np.argmin(np.abs(per_instance_makespans - avg_makespan)))
                    print(f"平均makespan附近的实例索引: {closest_idx} (makespan={per_instance_makespans[closest_idx]:.2f})")

                else:
                    # Sample mode, test once.
                    print("Test mode: Sample")
                    save_result = test_sampling_strategy(data[0], model[0], config.sample_times, config.seed_test)
                    print("testing results:")
                    print(f"makespan(sampling): ", save_result[:, 0].mean())
                    print(f"time: ", save_result[:, 1].mean())
                np.save(save_path, save_result)

                if (not flag_sample) and config.generate_gantt:
                    method_label = f"{model_prefix}_{model[1]}"
                    gantt_dir = os.path.join(
                        config.gantt_output_dir,
                        config.data_source,
                        data[1],
                        method_label
                    )
                    print(f"Generating Gantt charts for {method_label}...")
                    test_greedy_strategy(
                        data[0],
                        model[0],
                        config.seed_test,
                        data_name=data[1],
                        collect_gantt=True,
                        gantt_save_dir=gantt_dir,
                        gantt_prefix=method_label,
                        gantt_instances=config.gantt_instances,
                        show_gantt=config.gantt_show,
                        gantt_instance_indices=[closest_idx] if not flag_sample else None,
                        rich_gantt=True
                    )


if __name__ == '__main__':
    flag_sample = bool(getattr(configs, 'test_mode', False))
    main(configs, flag_sample)
