"""
带甘特图可视化的FJSP测试脚本
支持DRL模型和启发式算法的调度结果可视化
"""

import time
import os
import sys
import numpy as np
from common_utils import *
from params import configs
from tqdm import tqdm
from data_utils import pack_data_from_config, build_dynamic_resource_payload, assemble_metadata
from model.PPO import PPO_initialize
from common_utils import setup_seed, heuristic_select_action
from fjsp_env_same_op_nums import FJSPEnvForSameOpNums
from fjsp_env_dynamic import FJSPEnvWithDynamicResource
from gantt_visualizer import visualize_fjsp_solution, FJSPGanttVisualizer

os.environ["CUDA_VISIBLE_DEVICES"] = configs.device_id
import torch

device = torch.device(configs.device)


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

def test_drl_with_gantt(data_set, model_path, method_name="DRL", seed=50, num_instances=3):
    """
    测试DRL模型并生成甘特图
    
    Args:
        data_set: 测试数据集 (来自pack_data_from_config的格式)
        model_path: 模型路径
        method_name: 方法名称
        seed: 随机种子
        num_instances: 要可视化的实例数量
    """
    print(f"\n=== 开始测试{method_name}模型并生成甘特图 ===")
    
    setup_seed(seed)
    
    # 加载模型
    ppo = PPO_initialize()
    ppo.policy.load_state_dict(torch.load(model_path, map_location=device))
    ppo.policy.eval()
    
    # 参考test_trained_model.py:138行的数据迭代方式
    for data in data_set:
        print(f"\n--- 处理数据集: {data[1]} ---")
        dataset = data[0]  # 获取实际数据内容
        job_lengths, op_pts, meta_info = dataset

        n_j = job_lengths[0].shape[0]
        n_op, n_m = op_pts[0].shape
        env = _build_same_op_env(n_j=n_j, n_m=n_m, config=configs)
        
        # 测试前几个实例
        for i in range(min(num_instances, len(job_lengths))):
            print(f"\n--- 正在测试实例 {i+1}/{num_instances} ---")
            
            job_list = [job_lengths[i]]
            op_list = [op_pts[i]]

            res_info = job_info = None
            if meta_info:
                meta_entry = meta_info[i]
                if meta_entry and (meta_entry.get('resource_info') or meta_entry.get('job_move_info')):
                    res_info, job_info = assemble_metadata([meta_entry])

            if res_info is None and job_info is None:
                res_info, job_info = build_dynamic_resource_payload(
                    job_list, op_list, configs,
                    seed=getattr(configs, 'seed_test', 0) + i)
            state = _set_env_initial_data(env, job_list, op_list,
                                          resource_info=res_info,
                                          job_move_info=job_info)
            actions_history = []
            
            t1 = time.time()
            step_count = 0
            
            # 执行调度
            while True:
                step_count += 1
                
                with torch.no_grad():
                    pi, _ = ppo.policy(
                        fea_j=state.fea_j_tensor,
                        op_mask=state.op_mask_tensor,
                        candidate=state.candidate_tensor,
                        fea_m=state.fea_m_tensor,
                        mch_mask=state.mch_mask_tensor,
                        comp_idx=state.comp_idx_tensor,
                        dynamic_pair_mask=state.dynamic_pair_mask_tensor,
                        fea_pairs=state.fea_pairs_tensor
                    )
                    
                    # 贪婪选择动作
                    action = greedy_select_action(pi)
                    actions_history.append(action.item())
                    
                    # 执行动作
                    state, reward, done = env.step(action.cpu().numpy())
                    
                    if done:
                        break
            
            t2 = time.time()
            
            # 生成甘特图
            schedule_data, fig, df = visualize_fjsp_solution(
                env, 
                method_name=f"{method_name}_{data[1]}_Instance_{i+1}", 
                actions_history=actions_history,
                save_dir=f"./gantt_results/{method_name}/"
            )
            
            print(f"实例 {i+1} - Makespan: {env.current_makespan[0]:.2f}, 求解时间: {t2-t1:.3f}s, 步数: {step_count}")

def test_heuristic_with_gantt(data_set, heuristic_method, seed=50, num_instances=3):
    """
    测试启发式算法并生成甘特图
    
    Args:
        data_set: 测试数据集 (来自pack_data_from_config的格式)
        heuristic_method: 启发式方法名称 (FIFO/MOR/SPT/MWKR)
        seed: 随机种子
        num_instances: 要可视化的实例数量
    """
    print(f"\n=== 开始测试{heuristic_method}启发式算法并生成甘特图 ===")
    
    setup_seed(seed)
    
    # 参考test_heuristic.py:70行的数据迭代方式
    for data in data_set:
        print(f"\n--- 处理数据集: {data[1]} ---")
        dataset = data[0]  # 获取实际数据内容
        job_lengths, op_pts, meta_info = dataset

        n_j = job_lengths[0].shape[0]
        n_op, n_m = op_pts[0].shape
        
        # 测试前几个实例
        for i in range(min(num_instances, len(job_lengths))):
            print(f"\n--- 正在测试实例 {i+1}/{num_instances} ---")
            
            env = _build_same_op_env(n_j=n_j, n_m=n_m, config=configs)
            job_list = [job_lengths[i]]
            op_list = [op_pts[i]]

            res_info = job_info = None
            if meta_info:
                meta_entry = meta_info[i]
                if meta_entry and (meta_entry.get('resource_info') or meta_entry.get('job_move_info')):
                    res_info, job_info = assemble_metadata([meta_entry])

            if res_info is None and job_info is None:
                res_info, job_info = build_dynamic_resource_payload(
                    job_list, op_list, configs,
                    seed=getattr(configs, 'seed_test', 0) + i)
            _set_env_initial_data(env, job_list, op_list,
                                  resource_info=res_info,
                                  job_move_info=job_info)
            
            actions_history = []
            t1 = time.time()
            step_count = 0
            
            # 执行调度
            while True:
                step_count += 1
                
                # 使用启发式方法选择动作
                action = heuristic_select_action(heuristic_method, env)
                actions_history.append(action)
                
                # 执行动作
                _, _, done = env.step(np.array([action]))
                
                if done:
                    break
            
            t2 = time.time()
            
            # 生成甘特图
            schedule_data, fig, df = visualize_fjsp_solution(
                env, 
                method_name=f"{heuristic_method}_{data[1]}_Instance_{i+1}", 
                actions_history=actions_history,
                save_dir=f"./gantt_results/{heuristic_method}/"
            )
            
            print(f"实例 {i+1} - Makespan: {env.current_makespan[0]:.2f}, 求解时间: {t2-t1:.3f}s, 步数: {step_count}")

def compare_methods_with_gantt(test_data_name="10x5+mix", num_instances=2):
    """
    对比多种方法并生成甘特图
    
    Args:
        test_data_name: 测试数据名称
        num_instances: 每种方法测试的实例数量
    """
    print(f"\n{'='*50}")
    print(f"开始对比测试：{test_data_name}")
    print(f"{'='*50}")
    
    # 加载测试数据 - 参考test_heuristic.py和test_trained_model.py的实现
    data_set = pack_data_from_config(configs.data_source, [test_data_name])
    
    # 测试方法列表
    methods_to_test = [
        ("DRL", f"./trained_network/{configs.model_source}/{test_data_name}.pth"),
        ("SPT", None),
        ("MWKR", None),
        ("FIFO", None)
    ]
    
    results_summary = []
    
    for method_name, model_path in methods_to_test:
        try:
            if method_name == "DRL":
                if os.path.exists(model_path):
                    test_drl_with_gantt(data_set, model_path, method_name, num_instances=num_instances)
                else:
                    print(f"警告: DRL模型文件不存在: {model_path}")
                    continue
            else:
                test_heuristic_with_gantt(data_set, method_name, num_instances=num_instances)
            
            print(f"✓ {method_name}方法测试完成")
            
        except Exception as e:
            print(f"✗ {method_name}方法测试失败: {str(e)}")
    
    print(f"\n{'='*50}")
    print("所有甘特图已生成完成！")
    print("结果保存在 ./gantt_results/ 目录下")
    print(f"{'='*50}")

def main():
    """
    主函数 - 提供交互式选择
    """
    print("FJSP调度结果甘特图可视化工具")
    print("-" * 40)
    print("1. 测试DRL模型")
    print("2. 测试启发式算法")
    print("3. 对比所有方法")
    print("4. 自定义测试")
    
    try:
        choice = input("\n请选择测试模式 (1-4): ").strip()
        
        if choice == "1":
            # 测试DRL模型
            test_data = input("输入测试数据名称 (默认: 10x5+mix): ").strip() or "10x5+mix"
            model_path = f"./trained_network/{configs.model_source}/{test_data}.pth"
            
            if os.path.exists(model_path):
                data_set = pack_data_from_config(configs.data_source, [test_data])
                test_drl_with_gantt(data_set, model_path, "DRL")
            else:
                print(f"错误: 模型文件不存在: {model_path}")
        
        elif choice == "2":
            # 测试启发式算法
            test_data = input("输入测试数据名称 (默认: 10x5+mix): ").strip() or "10x5+mix"
            method = input("输入启发式方法 (FIFO/MOR/SPT/MWKR, 默认: SPT): ").strip().upper() or "SPT"
            
            if method in ["FIFO", "MOR", "SPT", "MWKR"]:
                data_set = pack_data_from_config(configs.data_source, [test_data])
                test_heuristic_with_gantt(data_set, method)
            else:
                print("错误: 不支持的启发式方法")
        
        elif choice == "3":
            # 对比所有方法
            test_data = input("输入测试数据名称 (默认: 10x5+mix): ").strip() or "10x5+mix"
            compare_methods_with_gantt(test_data)
        
        elif choice == "4":
            # 自定义测试
            print("自定义测试功能 - 请修改代码实现")
        
        else:
            print("无效选择")
            
    except KeyboardInterrupt:
        print("\n用户取消操作")
    except Exception as e:
        print(f"发生错误: {str(e)}")

if __name__ == "__main__":
    main()
