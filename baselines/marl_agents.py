"""
Multi-Agent Reinforcement Learning Agents
包含IQL和VDN的基础网络实现
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import deque
import random


class QNetwork(nn.Module):
    """Q网络，用于DQN/IQL"""
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super(QNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class DQNAgent:
    """单个DQN智能体"""
    def __init__(self, state_dim, action_dim, hidden_dim=128, lr=3e-4, gamma=0.99):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma

        # Q网络和目标网络
        self.q_network = QNetwork(state_dim, action_dim, hidden_dim)
        self.target_network = QNetwork(state_dim, action_dim, hidden_dim)
        self.target_network.load_state_dict(self.q_network.state_dict())

        self.optimizer = torch.optim.Adam(self.q_network.parameters(), lr=lr)
        self.memory = deque(maxlen=10000)
        self.update_counter = 0
        self.target_update_freq = 100

    def select_action(self, state, epsilon=0.1, available_actions=None):
        """选择动作（ε-greedy）"""
        if random.random() < epsilon:
            if available_actions is not None:
                return random.choice(available_actions)
            return random.randint(0, self.action_dim - 1)

        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            q_values = self.q_network(state_tensor).squeeze(0)

            # 如果有可用动作限制，mask不可用动作
            if available_actions is not None:
                mask = torch.full((self.action_dim,), float('-inf'))
                mask[available_actions] = 0
                q_values = q_values + mask

            return q_values.argmax().item()

    def store_transition(self, state, action, reward, next_state, done):
        """存储经验"""
        self.memory.append((state, action, reward, next_state, done))

    def update(self, batch_size=32):
        """更新Q网络"""
        if len(self.memory) < batch_size:
            return 0.0

        # 采样batch
        batch = random.sample(self.memory, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.FloatTensor(np.array(states))
        actions = torch.LongTensor(actions).unsqueeze(1)
        rewards = torch.FloatTensor(rewards)
        next_states = torch.FloatTensor(np.array(next_states))
        dones = torch.FloatTensor(dones)

        # 当前Q值
        current_q_values = self.q_network(states).gather(1, actions).squeeze()

        # 目标Q值
        with torch.no_grad():
            next_q_values = self.target_network(next_states).max(1)[0]
            target_q_values = rewards + self.gamma * next_q_values * (1 - dones)

        # 计算损失
        loss = F.mse_loss(current_q_values, target_q_values)

        # 反向传播
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)
        self.optimizer.step()

        # 定期更新目标网络
        self.update_counter += 1
        if self.update_counter % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())

        return loss.item()

    def save(self, path):
        """保存模型"""
        torch.save({
            'q_network': self.q_network.state_dict(),
            'target_network': self.target_network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
        }, path)

    def load(self, path):
        """加载模型"""
        checkpoint = torch.load(path)
        self.q_network.load_state_dict(checkpoint['q_network'])
        self.target_network.load_state_dict(checkpoint['target_network'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])


class VDNMixer(nn.Module):
    """VDN的混合网络（简单求和）"""
    def __init__(self, n_agents):
        super(VDNMixer, self).__init__()
        self.n_agents = n_agents

    def forward(self, agent_qs):
        """
        agent_qs: [batch_size, n_agents] - 每个agent的Q值
        返回: [batch_size] - 总Q值
        """
        return torch.sum(agent_qs, dim=1)


class VDNAgent:
    """VDN多智能体（值函数分解）"""
    def __init__(self, state_dims, action_dims, hidden_dim=128, lr=3e-4, gamma=0.99):
        """
        state_dims: list of int - 每个agent的状态维度
        action_dims: list of int - 每个agent的动作维度
        """
        self.n_agents = len(state_dims)
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.gamma = gamma

        # 每个agent的Q网络
        self.q_networks = nn.ModuleList([
            QNetwork(state_dims[i], action_dims[i], hidden_dim)
            for i in range(self.n_agents)
        ])

        self.target_networks = nn.ModuleList([
            QNetwork(state_dims[i], action_dims[i], hidden_dim)
            for i in range(self.n_agents)
        ])

        # 初始化目标网络
        for i in range(self.n_agents):
            self.target_networks[i].load_state_dict(self.q_networks[i].state_dict())

        # VDN混合器
        self.mixer = VDNMixer(self.n_agents)

        # 优化器（所有网络一起优化）
        all_params = []
        for net in self.q_networks:
            all_params.extend(list(net.parameters()))
        self.optimizer = torch.optim.Adam(all_params, lr=lr)

        self.memory = deque(maxlen=10000)
        self.update_counter = 0
        self.target_update_freq = 100

    def select_actions(self, states, epsilon=0.1, available_actions=None):
        """
        为所有agent选择动作
        states: list of numpy arrays - 每个agent的状态
        available_actions: list of lists - 每个agent的可用动作
        返回: list of int - 每个agent的动作
        """
        actions = []
        for i in range(self.n_agents):
            if random.random() < epsilon:
                if available_actions is not None and available_actions[i] is not None:
                    action = random.choice(available_actions[i])
                else:
                    action = random.randint(0, self.action_dims[i] - 1)
            else:
                with torch.no_grad():
                    state_tensor = torch.FloatTensor(states[i]).unsqueeze(0)
                    q_values = self.q_networks[i](state_tensor).squeeze(0)

                    # Mask不可用动作
                    if available_actions is not None and available_actions[i] is not None:
                        mask = torch.full((self.action_dims[i],), float('-inf'))
                        mask[available_actions[i]] = 0
                        q_values = q_values + mask

                    action = q_values.argmax().item()

            actions.append(action)

        return actions

    def store_transition(self, states, actions, reward, next_states, done):
        """存储经验（全局奖励）"""
        self.memory.append((states, actions, reward, next_states, done))

    def update(self, batch_size=32):
        """更新所有Q网络（VDN方式）"""
        if len(self.memory) < batch_size:
            return 0.0

        # 采样batch
        batch = random.sample(self.memory, batch_size)

        # 准备数据
        batch_states = [[] for _ in range(self.n_agents)]
        batch_actions = [[] for _ in range(self.n_agents)]
        batch_rewards = []
        batch_next_states = [[] for _ in range(self.n_agents)]
        batch_dones = []

        for states, actions, reward, next_states, done in batch:
            for i in range(self.n_agents):
                batch_states[i].append(states[i])
                batch_actions[i].append(actions[i])
                batch_next_states[i].append(next_states[i])
            batch_rewards.append(reward)
            batch_dones.append(done)

        # 转换为tensor
        batch_states = [torch.FloatTensor(np.array(batch_states[i]))
                       for i in range(self.n_agents)]
        batch_actions = [torch.LongTensor(batch_actions[i]).unsqueeze(1)
                        for i in range(self.n_agents)]
        batch_rewards = torch.FloatTensor(batch_rewards)
        batch_next_states = [torch.FloatTensor(np.array(batch_next_states[i]))
                            for i in range(self.n_agents)]
        batch_dones = torch.FloatTensor(batch_dones)

        # 计算每个agent的当前Q值
        agent_q_values = []
        for i in range(self.n_agents):
            q_values = self.q_networks[i](batch_states[i]).gather(1, batch_actions[i]).squeeze()
            agent_q_values.append(q_values)
        agent_q_values = torch.stack(agent_q_values, dim=1)  # [batch, n_agents]

        # VDN混合：求和
        current_total_q = self.mixer(agent_q_values)

        # 计算目标Q值
        with torch.no_grad():
            agent_next_q_values = []
            for i in range(self.n_agents):
                next_q = self.target_networks[i](batch_next_states[i]).max(1)[0]
                agent_next_q_values.append(next_q)
            agent_next_q_values = torch.stack(agent_next_q_values, dim=1)  # [batch, n_agents]

            # VDN混合
            next_total_q = self.mixer(agent_next_q_values)
            target_total_q = batch_rewards + self.gamma * next_total_q * (1 - batch_dones)

        # 计算损失
        loss = F.mse_loss(current_total_q, target_total_q)

        # 反向传播
        self.optimizer.zero_grad()
        loss.backward()
        for net in self.q_networks:
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        self.optimizer.step()

        # 定期更新目标网络
        self.update_counter += 1
        if self.update_counter % self.target_update_freq == 0:
            for i in range(self.n_agents):
                self.target_networks[i].load_state_dict(self.q_networks[i].state_dict())

        return loss.item()

    def save(self, path):
        """保存所有模型"""
        checkpoint = {
            'q_networks': [net.state_dict() for net in self.q_networks],
            'target_networks': [net.state_dict() for net in self.target_networks],
            'optimizer': self.optimizer.state_dict(),
        }
        torch.save(checkpoint, path)

    def load(self, path):
        """加载所有模型"""
        checkpoint = torch.load(path)
        for i in range(self.n_agents):
            self.q_networks[i].load_state_dict(checkpoint['q_networks'][i])
            self.target_networks[i].load_state_dict(checkpoint['target_networks'][i])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
