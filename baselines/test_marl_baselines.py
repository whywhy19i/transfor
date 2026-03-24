"""
测试MARL Baselines (IQL & VDN)
"""
import torch
import numpy as np
import argparse
from pathlib import Path

from baselines.iql_baseline import IQL_FJSP
from baselines.vdn_baseline import VDN_FJSP
from fjsp_env_dynamic import FJSPEnvWithDynamicResource
from params import parse_args
from data_utils import load_data_from_files


def test_marl_baseline(method='iql', model_path=None, config=None):
    """
    测试MARL baseline
    method: 'iql' or 'vdn'
    """
    print(f"\n{'='*60}")
    print(f"Testing {method.upper()} Baseline")
    print(f"{'='*60}")

    # 创建环境
    env = FJSPEnvWithDynamicResource(
        n_j=config.n_j,
        n_m=config.n_m,
        config=vars(config)
    )

    # 加载测试数据
    test_data_path = f"data/{config.data_source}/{config.test_data}"
    test_data = load_data_from_files(
        file_path=f"{test_data_path}.npz",
        num_ins=config.num_test_ins or 100,
        config=vars(config)
    )

    # 创建并加载模型
    if method == 'iql':
        agent = IQL_FJSP(config)
    elif method == 'vdn':
        agent = VDN_FJSP(config)
    else:
        raise ValueError(f"Unknown method: {method}")

    if model_path and Path(model_path).exists():
        agent.load(model_path)
        print(f"Model loaded from {model_path}")
    else:
        print(f"Warning: No model loaded, using random policy")

    # 测试
    test_results = []
    num_test_instances = len(test_data['job_lengths'])

    print(f"\nTesting on {num_test_instances} instances...")

    for idx in range(num_test_instances):
        # 重置环境
        env.set_initial_data(
            [test_data['job_lengths'][idx]],
            [test_data['op_pt'][idx]],
            resource_info=test_data.get('resource_info'),
            job_move_info=test_data.get('job_move_info')
        )
        state = env.reset()

        done = False
        steps = 0

        # 贪婪策略 (epsilon=0)
        while not done:
            if method == 'iql':
                action, _, _, _ = agent.select_action(state, epsilon=0.0)
            elif method == 'vdn':
                action, _, _, _ = agent.select_action(state, epsilon=0.0)

            next_state, reward, done = env.step(np.array([action]))
            state = next_state
            steps += 1

        # 记录结果
        makespan = env.current_makespan[0]
        test_results.append({
            'instance_idx': idx,
            'makespan': makespan,
            'steps': steps
        })

        if (idx + 1) % 10 == 0:
            print(f"  Tested {idx+1}/{num_test_instances} instances...")

    # 统计结果
    makespans = [r['makespan'] for r in test_results]
    avg_makespan = np.mean(makespans)
    std_makespan = np.std(makespans)
    min_makespan = np.min(makespans)
    max_makespan = np.max(makespans)

    print(f"\n{'='*60}")
    print(f"Test Results for {method.upper()}")
    print(f"{'='*60}")
    print(f"Instances tested: {num_test_instances}")
    print(f"Average Makespan: {avg_makespan:.2f} ± {std_makespan:.2f}")
    print(f"Min Makespan: {min_makespan:.2f}")
    print(f"Max Makespan: {max_makespan:.2f}")
    print(f"{'='*60}\n")

    return test_results, avg_makespan


def compare_marl_methods():
    """对比IQL和VDN"""
    config = parse_args()

    # 测试IQL
    iql_path = f"trained_network/{config.data_source}/iql_baseline_final"
    iql_results, iql_makespan = test_marl_baseline('iql', iql_path, config)

    # 测试VDN
    vdn_path = f"trained_network/{config.data_source}/vdn_baseline_final"
    vdn_results, vdn_makespan = test_marl_baseline('vdn', vdn_path, config)

    # 对比
    print(f"\n{'='*60}")
    print("Comparison: IQL vs VDN")
    print(f"{'='*60}")
    print(f"IQL Average Makespan: {iql_makespan:.2f}")
    print(f"VDN Average Makespan: {vdn_makespan:.2f}")

    if vdn_makespan < iql_makespan:
        improvement = (iql_makespan - vdn_makespan) / iql_makespan * 100
        print(f"VDN is better by {improvement:.2f}%")
    else:
        degradation = (vdn_makespan - iql_makespan) / iql_makespan * 100
        print(f"IQL is better by {degradation:.2f}%")

    print(f"{'='*60}\n")

    return iql_results, vdn_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', type=str, default='both',
                       choices=['iql', 'vdn', 'both'],
                       help='Which method to test')
    args = parser.parse_args()

    if args.method == 'both':
        compare_marl_methods()
    else:
        config = parse_args()
        model_path = f"trained_network/{config.data_source}/{args.method}_baseline_final"
        test_marl_baseline(args.method, model_path, config)
