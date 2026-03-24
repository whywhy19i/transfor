"""
IQL (Independent Q-Learning) Baseline for FJSP-DR
三个独立的DQN agent分别处理任务选择、机器分配和资源分配
"""
import torch
import numpy as np
import time
import os
from pathlib import Path

from baselines.marl_agents import DQNAgent
from fjsp_env_dynamic import FJSPEnvWithDynamicResource
from params import parse_args


class IQL_FJSP:
    """IQL方法用于FJSP-DR问题"""

    def __init__(self, config):
        self.config = config
        self.n_jobs = config.n_j
        self.n_machines = config.n_m
        self.n_resources = config.num_dynamic_resources if config.enable_dynamic_resource else 0

        # 定义每个agent的状态和动作维度
        # Agent 1: Task Selector - 选择哪个job的哪个operation
        task_state_dim = self.n_jobs * 12  # job特征
        task_action_dim = self.n_jobs  # 选择job (operation隐式由candidate决定)

        # Agent 2: Machine Allocator - 为选定task选择机器
        machine_state_dim = self.n_machines * 10  # machine特征
        machine_action_dim = self.n_machines

        # Agent 3: Resource Manager - 为选定task分配资源
        resource_state_dim = self.n_resources * 5 if self.n_resources > 0 else 1
        resource_action_dim = max(self.n_resources, 1)

        # 创建三个独立的DQN agent
        self.task_agent = DQNAgent(
            state_dim=task_state_dim,
            action_dim=task_action_dim,
            hidden_dim=config.hidden_dim_marl,
            lr=config.lr_marl,
            gamma=config.gamma
        )

        self.machine_agent = DQNAgent(
            state_dim=machine_state_dim,
            action_dim=machine_action_dim,
            hidden_dim=config.hidden_dim_marl,
            lr=config.lr_marl,
            gamma=config.gamma
        )

        if self.n_resources > 0:
            self.resource_agent = DQNAgent(
                state_dim=resource_state_dim,
                action_dim=resource_action_dim,
                hidden_dim=config.hidden_dim_marl,
                lr=config.lr_marl,
                gamma=config.gamma
            )
        else:
            self.resource_agent = None

    def extract_task_state(self, state):
        """为task agent提取状态"""
        # 使用job特征
        fea_j = state.fea_j_tensor[0]  # [n_jobs, n_ops, D]
        # 对每个job的operations求平均，得到job级别特征
        job_features = fea_j.mean(dim=1)  # [n_jobs, D]
        return job_features.flatten().cpu().numpy()

    def extract_machine_state(self, state):
        """为machine agent提取状态"""
        fea_m = state.fea_m_tensor[0]  # [n_machines, D]
        return fea_m.flatten().cpu().numpy()

    def extract_resource_state(self, state):
        """为resource agent提取状态"""
        if self.n_resources == 0:
            return np.array([0.0])

        # 资源特征：位置、空闲时间等
        resource_features = []
        for r in range(self.n_resources):
            features = [
                float(state.resource_positions[0, r]) / self.n_machines,  # 归一化位置
                float(state.resource_free_time[0, r]) / 100.0,  # 归一化时间
                float(state.true_resource_free_time[0, r]) / 100.0,
                # 可以添加更多特征
                0.0, 0.0  # 占位
            ]
            resource_features.extend(features)

        return np.array(resource_features, dtype=np.float32)

    def get_available_jobs(self, state):
        """获取可调度的jobs"""
        candidate = state.candidate_tensor[0].cpu().numpy()  # [n_jobs]
        # candidate中非-1的是可调度的job
        available = [i for i in range(self.n_jobs) if candidate[i] >= 0]
        return available if available else [0]  # 至少返回一个

    def get_available_machines(self, state, job_idx):
        """获取对选定job当前operation可用的机器"""
        candidate = state.candidate_tensor[0, job_idx].item()
        if candidate < 0:
            return list(range(self.n_machines))

        # 从comp_idx获取可用机器
        comp_idx = state.comp_idx_tensor[0]  # [n_jobs, n_machines]
        eligible = comp_idx[job_idx].cpu().numpy()
        available = [i for i in range(self.n_machines) if eligible[i] > 0]
        return available if available else [0]

    def get_available_resources(self, state):
        """获取可用的资源"""
        if self.n_resources == 0:
            return [0]
        return list(range(self.n_resources))

    def select_action(self, state, epsilon=0.1):
        """
        三阶段动作选择
        返回: (job_idx, machine_idx, resource_idx)
        """
        # Stage 1: 选择job
        task_state = self.extract_task_state(state)
        available_jobs = self.get_available_jobs(state)
        job_idx = self.task_agent.select_action(task_state, epsilon, available_jobs)

        # Stage 2: 选择machine
        machine_state = self.extract_machine_state(state)
        available_machines = self.get_available_machines(state, job_idx)
        machine_idx = self.machine_agent.select_action(machine_state, epsilon, available_machines)

        # Stage 3: 选择resource (如果需要)
        if self.resource_agent is not None:
            resource_state = self.extract_resource_state(state)
            available_resources = self.get_available_resources(state)
            resource_idx = self.resource_agent.select_action(resource_state, epsilon, available_resources)
        else:
            resource_idx = 0

        # 组合动作: job * n_machines + machine
        combined_action = job_idx * self.n_machines + machine_idx

        return combined_action, job_idx, machine_idx, resource_idx

    def store_transition(self, state, job_idx, machine_idx, resource_idx,
                        reward, next_state, done):
        """存储每个agent的经验"""
        # Task agent
        task_state = self.extract_task_state(state)
        next_task_state = self.extract_task_state(next_state)
        self.task_agent.store_transition(task_state, job_idx, reward, next_task_state, done)

        # Machine agent
        machine_state = self.extract_machine_state(state)
        next_machine_state = self.extract_machine_state(next_state)
        self.machine_agent.store_transition(machine_state, machine_idx, reward,
                                           next_machine_state, done)

        # Resource agent
        if self.resource_agent is not None:
            resource_state = self.extract_resource_state(state)
            next_resource_state = self.extract_resource_state(next_state)
            self.resource_agent.store_transition(resource_state, resource_idx, reward,
                                                next_resource_state, done)

    def update(self, batch_size=32):
        """更新三个agent"""
        loss_task = self.task_agent.update(batch_size)
        loss_machine = self.machine_agent.update(batch_size)
        loss_resource = self.resource_agent.update(batch_size) if self.resource_agent else 0.0

        return loss_task + loss_machine + loss_resource

    def save(self, path):
        """保存模型"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.task_agent.save(f"{path}_task.pth")
        self.machine_agent.save(f"{path}_machine.pth")
        if self.resource_agent is not None:
            self.resource_agent.save(f"{path}_resource.pth")

    def load(self, path):
        """加载模型"""
        self.task_agent.load(f"{path}_task.pth")
        self.machine_agent.load(f"{path}_machine.pth")
        if self.resource_agent is not None:
            self.resource_agent.load(f"{path}_resource.pth")


def train_iql():
    """训练IQL baseline"""
    config = parse_args()

    # 添加IQL特定的超参数
    config.hidden_dim_marl = 128
    config.lr_marl = 3e-4
    config.batch_size_marl = 64
    config.epsilon_start = 1.0
    config.epsilon_end = 0.05
    config.epsilon_decay = 0.995
    config.num_episodes = 5000

    print("=" * 60)
    print("Training IQL Baseline for FJSP-DR")
    print("=" * 60)
    print(f"Jobs: {config.n_j}, Machines: {config.n_m}, Resources: {config.num_dynamic_resources}")
    print(f"Episodes: {config.num_episodes}")
    print("=" * 60)

    # 创建环境
    env = FJSPEnvWithDynamicResource(
        n_j=config.n_j,
        n_m=config.n_m,
        config=vars(config)
    )

    # 加载数据
    from data_utils import load_data_from_files
    data_path = f"data/{config.data_source}/{config.n_j}x{config.n_m}"

    if config.data_suffix:
        data_path += f"+{config.data_suffix}"

    train_data = load_data_from_files(
        file_path=f"{data_path}/train.npz",
        num_ins=config.num_ins or 200,
        config=vars(config)
    )

    # 创建IQL agent
    iql = IQL_FJSP(config)

    # 训练循环
    epsilon = config.epsilon_start
    episode_rewards = []
    episode_makespans = []

    for episode in range(config.num_episodes):
        # 随机选择一个训练实例
        idx = np.random.randint(len(train_data['job_lengths']))

        # 重置环境
        env.set_initial_data(
            [train_data['job_lengths'][idx]],
            [train_data['op_pt'][idx]],
            resource_info=train_data.get('resource_info'),
            job_move_info=train_data.get('job_move_info')
        )
        state = env.reset()

        done = False
        episode_reward = 0
        step_count = 0

        while not done:
            # 选择动作
            action, job_idx, machine_idx, resource_idx = iql.select_action(state, epsilon)

            # 执行动作
            next_state, reward, done = env.step(np.array([action]))

            # 存储经验
            iql.store_transition(state, job_idx, machine_idx, resource_idx,
                               reward[0], next_state, float(done[0]))

            episode_reward += reward[0]
            state = next_state
            step_count += 1

            # 更新网络
            if step_count % 4 == 0:  # 每4步更新一次
                loss = iql.update(config.batch_size_marl)

        # 记录结果
        makespan = env.current_makespan[0]
        episode_rewards.append(episode_reward)
        episode_makespans.append(makespan)

        # 衰减epsilon
        epsilon = max(config.epsilon_end, epsilon * config.epsilon_decay)

        # 打印进度
        if (episode + 1) % 100 == 0:
            avg_reward = np.mean(episode_rewards[-100:])
            avg_makespan = np.mean(episode_makespans[-100:])
            print(f"Episode {episode+1}/{config.num_episodes} | "
                  f"Avg Reward: {avg_reward:.2f} | "
                  f"Avg Makespan: {avg_makespan:.2f} | "
                  f"Epsilon: {epsilon:.3f}")

        # 保存模型
        if (episode + 1) % 500 == 0:
            save_path = f"trained_network/{config.data_source}/iql_baseline_ep{episode+1}"
            iql.save(save_path)
            print(f"Model saved to {save_path}")

    # 最终保存
    final_path = f"trained_network/{config.data_source}/iql_baseline_final"
    iql.save(final_path)
    print(f"\nTraining completed! Final model saved to {final_path}")

    return iql, episode_rewards, episode_makespans


if __name__ == "__main__":
    train_iql()
