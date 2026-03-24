"""
VDN (Value Decomposition Network) Baseline for FJSP-DR
使用值函数分解的多智能体强化学习方法
"""
import torch
import numpy as np
import time
import os
from pathlib import Path

from baselines.marl_agents import VDNAgent
from fjsp_env_dynamic import FJSPEnvWithDynamicResource
from params import parse_args


class VDN_FJSP:
    """VDN方法用于FJSP-DR问题"""

    def __init__(self, config):
        self.config = config
        self.n_jobs = config.n_j
        self.n_machines = config.n_m
        self.n_resources = config.num_dynamic_resources if config.enable_dynamic_resource else 0

        # 定义三个agent的状态和动作维度
        # Agent 1: Task Selector
        task_state_dim = self.n_jobs * 12
        task_action_dim = self.n_jobs

        # Agent 2: Machine Allocator
        machine_state_dim = self.n_machines * 10
        machine_action_dim = self.n_machines

        # Agent 3: Resource Manager
        resource_state_dim = self.n_resources * 5 if self.n_resources > 0 else 1
        resource_action_dim = max(self.n_resources, 1)

        # 创建VDN agent (协同训练)
        state_dims = [task_state_dim, machine_state_dim]
        action_dims = [task_action_dim, machine_action_dim]

        if self.n_resources > 0:
            state_dims.append(resource_state_dim)
            action_dims.append(resource_action_dim)
            self.n_agents = 3
        else:
            self.n_agents = 2

        self.vdn_agent = VDNAgent(
            state_dims=state_dims,
            action_dims=action_dims,
            hidden_dim=config.hidden_dim_marl,
            lr=config.lr_marl,
            gamma=config.gamma
        )

    def extract_states(self, state):
        """提取所有agent的状态"""
        states = []

        # Task agent state
        fea_j = state.fea_j_tensor[0]  # [n_jobs, n_ops, D]
        job_features = fea_j.mean(dim=1)  # [n_jobs, D]
        states.append(job_features.flatten().cpu().numpy())

        # Machine agent state
        fea_m = state.fea_m_tensor[0]  # [n_machines, D]
        states.append(fea_m.flatten().cpu().numpy())

        # Resource agent state (if applicable)
        if self.n_resources > 0:
            resource_features = []
            for r in range(self.n_resources):
                features = [
                    float(state.resource_positions[0, r]) / self.n_machines,
                    float(state.resource_free_time[0, r]) / 100.0,
                    float(state.true_resource_free_time[0, r]) / 100.0,
                    0.0, 0.0
                ]
                resource_features.extend(features)
            states.append(np.array(resource_features, dtype=np.float32))

        return states

    def get_available_actions(self, state, job_idx=None):
        """获取所有agent的可用动作"""
        available_actions = []

        # Task agent: 可调度的jobs
        candidate = state.candidate_tensor[0].cpu().numpy()
        available_jobs = [i for i in range(self.n_jobs) if candidate[i] >= 0]
        available_actions.append(available_jobs if available_jobs else [0])

        # Machine agent: 可用的机器
        if job_idx is not None:
            candidate_op = state.candidate_tensor[0, job_idx].item()
            if candidate_op >= 0:
                comp_idx = state.comp_idx_tensor[0]
                eligible = comp_idx[job_idx].cpu().numpy()
                available_machines = [i for i in range(self.n_machines) if eligible[i] > 0]
                available_actions.append(available_machines if available_machines else [0])
            else:
                available_actions.append(list(range(self.n_machines)))
        else:
            available_actions.append(list(range(self.n_machines)))

        # Resource agent
        if self.n_resources > 0:
            available_actions.append(list(range(self.n_resources)))

        return available_actions

    def select_action(self, state, epsilon=0.1):
        """
        使用VDN选择动作
        返回: (combined_action, job_idx, machine_idx, resource_idx)
        """
        # 提取状态
        states = self.extract_states(state)

        # 第一次：先选择job（不知道机器可用性）
        available_actions_temp = self.get_available_actions(state, job_idx=None)
        actions = self.vdn_agent.select_actions(states, epsilon, available_actions_temp)

        job_idx = actions[0]

        # 第二次：根据选定的job，重新获取可用机器
        available_actions = self.get_available_actions(state, job_idx=job_idx)
        actions = self.vdn_agent.select_actions(states, epsilon, available_actions)

        job_idx = actions[0]
        machine_idx = actions[1]
        resource_idx = actions[2] if self.n_agents == 3 else 0

        # 组合动作
        combined_action = job_idx * self.n_machines + machine_idx

        return combined_action, job_idx, machine_idx, resource_idx

    def store_transition(self, state, actions, reward, next_state, done):
        """存储transition (VDN使用全局奖励)"""
        states = self.extract_states(state)
        next_states = self.extract_states(next_state)
        job_idx, machine_idx, resource_idx = actions

        if self.n_agents == 3:
            action_list = [job_idx, machine_idx, resource_idx]
        else:
            action_list = [job_idx, machine_idx]

        self.vdn_agent.store_transition(states, action_list, reward, next_states, done)

    def update(self, batch_size=32):
        """更新VDN网络"""
        return self.vdn_agent.update(batch_size)

    def save(self, path):
        """保存模型"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.vdn_agent.save(f"{path}.pth")

    def load(self, path):
        """加载模型"""
        self.vdn_agent.load(f"{path}.pth")


def train_vdn():
    """训练VDN baseline"""
    config = parse_args()

    # VDN特定超参数
    config.hidden_dim_marl = 128
    config.lr_marl = 3e-4
    config.batch_size_marl = 64
    config.epsilon_start = 1.0
    config.epsilon_end = 0.05
    config.epsilon_decay = 0.995
    config.num_episodes = 5000

    print("=" * 60)
    print("Training VDN Baseline for FJSP-DR")
    print("=" * 60)
    print(f"Jobs: {config.n_j}, Machines: {config.n_m}, Resources: {config.num_dynamic_resources}")
    print(f"Episodes: {config.num_episodes}")
    print(f"Method: Value Decomposition Network (VDN)")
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

    # 创建VDN agent
    vdn = VDN_FJSP(config)

    # 训练循环
    epsilon = config.epsilon_start
    episode_rewards = []
    episode_makespans = []

    for episode in range(config.num_episodes):
        # 随机选择训练实例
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
            # 选择动作 (VDN协同决策)
            action, job_idx, machine_idx, resource_idx = vdn.select_action(state, epsilon)

            # 执行动作
            next_state, reward, done = env.step(np.array([action]))

            # 存储经验 (全局奖励)
            vdn.store_transition(
                state,
                (job_idx, machine_idx, resource_idx),
                reward[0],
                next_state,
                float(done[0])
            )

            episode_reward += reward[0]
            state = next_state
            step_count += 1

            # 更新网络
            if step_count % 4 == 0:
                loss = vdn.update(config.batch_size_marl)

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
            save_path = f"trained_network/{config.data_source}/vdn_baseline_ep{episode+1}"
            vdn.save(save_path)
            print(f"Model saved to {save_path}")

    # 最终保存
    final_path = f"trained_network/{config.data_source}/vdn_baseline_final"
    vdn.save(final_path)
    print(f"\nTraining completed! Final model saved to {final_path}")

    return vdn, episode_rewards, episode_makespans


if __name__ == "__main__":
    train_vdn()
