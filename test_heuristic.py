from common_utils import *
from params import configs
from fjsp_env_same_op_nums import FJSPEnvForSameOpNums
from fjsp_env_dynamic import FJSPEnvWithDynamicResource
from tqdm import tqdm
from data_utils import pack_data_from_config, build_dynamic_resource_payload, assemble_metadata
import time
import numpy as np
import sys
import os

os.environ["CUDA_VISIBLE_DEVICES"] = configs.device_id


def _should_use_dynamic_env(config):
    return (getattr(config, 'action_mode', 'jm') != 'jm' or
            getattr(config, 'enable_dynamic_resource', False) or
            getattr(config, 'enable_job_movement', False))


def _build_same_op_env(n_j, n_m, config):
    if not _should_use_dynamic_env(config):
        return FJSPEnvForSameOpNums(n_j=n_j, n_m=n_m)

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
    return FJSPEnvWithDynamicResource(n_j=n_j, n_m=n_m, config=env_cfg)


def _set_env_initial_data(env, job_list, op_list, resource_info=None, job_move_info=None):
    if isinstance(env, FJSPEnvWithDynamicResource):
        return env.set_initial_data(job_list, op_list,
                                    resource_info=resource_info,
                                    job_move_info=job_move_info)
    return env.set_initial_data(job_list, op_list)


def heuristic_select_resource(env, env_idx, job_idx, mch_idx, heuristic_rule='earliest'):
    """
    启发式资源分配规则

    :param env: 环境对象
    :param env_idx: 环境索引
    :param job_idx: 选中的job
    :param mch_idx: 选中的machine
    :param heuristic_rule: 资源选择规则
        - 'earliest': 选择最早可用的资源 (free_time最小)
        - 'nearest': 选择离目标机器最近的资源
        - 'combined': 结合可用性和距离（推荐）
    :return: 选中的资源ID
    """

    # 检查是否需要资源
    requires = getattr(env, 'task_requires_resource', None)
    if requires is None or not requires[env_idx, int(env.candidate[env_idx, job_idx])]:
        return -1

    # 获取该操作可用的资源列表
    op_idx = int(env.candidate[env_idx, job_idx])
    domains = getattr(env, 'resource_domains', None)
    if domains is None or not domains[env_idx, op_idx].any():
        return -1

    feasible_res = np.where(domains[env_idx, op_idx])[0]
    if len(feasible_res) == 0:
        return -1

    # 获取资源相关信息
    num_resources = getattr(env, 'num_resources', 0)
    true_res_free = getattr(env, 'true_resource_free_time', None)
    positions = getattr(env, 'resource_positions', None)
    move_base = float(getattr(env, 'resource_move_base_true', 0.0))
    move_linear = float(getattr(env, 'resource_move_linear_true', 0.0))

    if true_res_free is None or positions is None:
        return feasible_res[0]  # 无法计算，返回第一个可用资源

    if heuristic_rule == 'earliest':
        # 规则1: 选择最早可用的资源
        res_free_times = true_res_free[env_idx, feasible_res]
        best_res_idx = feasible_res[np.argmin(res_free_times)]
        return best_res_idx

    elif heuristic_rule == 'nearest':
        # 规则2: 选择离目标机器最近的资源
        distances = np.zeros(len(feasible_res), dtype=np.float32)
        for i, res_id in enumerate(feasible_res):
            res_pos = int(positions[env_idx, res_id])
            distances[i] = abs(res_pos - mch_idx)
        best_res_idx = feasible_res[np.argmin(distances)]
        return best_res_idx

    else:  # 'combined' 或其他
        # 规则3: 结合可用性和距离（权衡）
        # 评分 = 可用时间权重 * 0.4 + 距离权重 * 0.6
        res_free_times = true_res_free[env_idx, feasible_res]
        max_free_time = np.max(res_free_times) + 1e-8

        distances = np.zeros(len(feasible_res), dtype=np.float32)
        for i, res_id in enumerate(feasible_res):
            res_pos = int(positions[env_idx, res_id])
            distances[i] = abs(res_pos - mch_idx)

        max_distance = np.max(distances) + 1e-8

        # 归一化评分：数值越小越好
        free_time_score = res_free_times / max_free_time
        distance_score = distances / max_distance
        combined_score = 0.4 * free_time_score + 0.6 * distance_score

        best_res_idx = feasible_res[np.argmin(combined_score)]
        return best_res_idx


def test_heuristic_method(data_set, heuristic, seed):
    """
        test one heuristic method on the given data
    :param data_set:  test data
    :param heuristic: the name of heuristic method
    :param seed: seed for testing
    :return: the test results including the makespan and time
    """
    setup_seed(seed)
    result = []

    job_lengths, op_pts, meta_info = data_set

    if len(job_lengths) == 0:
        return np.array(result)

    for i in tqdm(range(len(job_lengths)), file=sys.stdout, desc="progress", colour='blue'):
        n_j = job_lengths[i].shape[0]
        n_op, n_m = op_pts[i].shape
        env = _build_same_op_env(n_j=n_j, n_m=n_m, config=configs)

        job_list = [job_lengths[i]]
        op_list = [op_pts[i]]

        res_info = job_info = None
        if meta_info:
            meta_entry = meta_info[i]
            if meta_entry and (meta_entry.get('resource_info') or meta_entry.get('job_move_info')):
                res_info, job_info = assemble_metadata([meta_entry])

        # 强制覆盖：如果配置中的资源数量与元数据中的不同，使用配置中的资源数量重新生成
        config_num_resources = getattr(configs, 'num_dynamic_resources', 0)
        regen_resource = False
        if res_info is not None and config_num_resources > 0:
            loaded_num_resources = res_info.get('num_dynamic_resources', 0)
            if loaded_num_resources != config_num_resources:
                # 资源数量不匹配，使用配置中的资源数量重新生成
                res_info = None
                regen_resource = True
        elif res_info is None and getattr(configs, 'enable_dynamic_resource', False):
            regen_resource = True

        regen_job_move = job_info is None and getattr(configs, 'enable_job_movement', False)

        if regen_resource or regen_job_move:
            gen_res_info, gen_job_info = build_dynamic_resource_payload(
                job_list, op_list, configs,
                seed=seed + i)
            if regen_resource and gen_res_info is not None:
                res_info = gen_res_info
            if regen_job_move and gen_job_info is not None:
                job_info = gen_job_info

        _set_env_initial_data(env, job_list, op_list,
                              resource_info=res_info,
                              job_move_info=job_info)

        t1 = time.time()
        while True:
            action = heuristic_select_action(heuristic, env)

            # 解析 action 为 job 和 machine
            chosen_job = action // env.number_of_machines
            chosen_mch = action % env.number_of_machines

            # 如果环境有动态资源，使用启发式规则选择资源
            if isinstance(env, FJSPEnvWithDynamicResource) and getattr(env, 'num_resources', 0) > 0:
                resource_id = heuristic_select_resource(env, 0, chosen_job, chosen_mch,
                                                       heuristic_rule='combined')
                if resource_id >= 0:
                    # 设置资源分配
                    resource_assignments = np.array([resource_id], dtype=int)
                    env.set_external_resource_assignment(resource_assignments)

            _, _, done = env.step(np.array([action]))

            if done:
                break

        t2 = time.time()
        # tqdm.write(f'Instance {i + 1} , makespan:{-ep_reward} , time:{t2 - t1}')
        result.append([env.current_makespan[0], t2 - t1])

    return np.array(result)


def main():
    """
        test heuristic methods following the config and save the results:
        here are heuristic methods selected for comparison:

        FIFO: First in first out
        MOR(or MOPNR): Most operations remaining
        SPT: Shortest processing time
        MWKR: Most work remaining
    """
    setup_seed(configs.seed_test)
    if not os.path.exists('./test_results'):
        os.makedirs('./test_results')

    test_data = pack_data_from_config(configs.data_source, configs.test_data)

    if len(configs.test_method) == 0:
        test_method = ['FIFO', 'MOR', 'SPT', 'MWKR']
    else:
        test_method = configs.test_method

    for data in test_data:
        print("-" * 25 + "Test Heuristic Methods" + "-" * 25)
        print('Test Methods:', test_method)
        print(f"test data name: {configs.data_source},{data[1]}")
        save_direc = f'./test_results/{configs.data_source}/{data[1]}'

        if not os.path.exists(save_direc):
            os.makedirs(save_direc)
        job_lengths, op_pts, meta_info = data[0]
        if len(job_lengths) == 0:
            print("No instances found under the specified dataset, skip.")
            continue
        for method in test_method:
            save_path = save_direc + f'/Result_{method}_{data[1]}.npy'

            if (not os.path.exists(save_path)) or configs.cover_heu_flag:
                print(f"Heuristic method : {method}")
                seed = configs.seed_test

                result_5_times = []
                # test 5 times, record average makespan and time.
                for j in range(5):
                    result = test_heuristic_method(data[0], method, seed + j)
                    if result.size == 0:
                        print("No instances returned from test_heuristic_method; skip averages.")
                        result_5_times = []
                        break
                    result_5_times.append(result)

                    print(f"the {j + 1}th makespan:", np.mean(result[:, 0]))

                if result_5_times:
                    result_5_times = np.array(result_5_times)
                    save_result = np.mean(result_5_times, axis=0)
                    print(f"testing results of {method}:")
                    print(f"makespan(sampling): ", save_result[:, 0].mean())
                    print(f"time: ", save_result[:, 1].mean())
                    np.save(save_path, save_result)


if __name__ == '__main__':
    main()
