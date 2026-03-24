from model.main_model import *
from common_utils import eval_actions
import torch.nn as nn
import torch
from copy import deepcopy
from params import configs
import numpy as np
# Removed experimental Surrogate/Set-Critic features (kept CLI flags as no-op elsewhere)


class Memory:
    def __init__(self, gamma, gae_lambda):
        """
            the memory used for collect trajectories for PPO training
        :param gamma: discount factor
        :param gae_lambda: GAE parameter for PPO algorithm
        """
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        # input variables of DANIEL
        self.fea_j_seq = []  # [N, tensor[sz_b, N, 8]]
        self.op_mask_seq = []  # [N, tensor[sz_b, N, 3]]
        self.fea_m_seq = []  # [N, tensor[sz_b, M, 6]]
        self.mch_mask_seq = []  # [N, tensor[sz_b, M, M]]
        self.dynamic_pair_mask_seq = []  # [N, tensor[sz_b, J, M]]
        self.comp_idx_seq = []  # [N, tensor[sz_b, M, M, J]]
        self.candidate_seq = []  # [N, tensor[sz_b, J]]
        self.fea_pairs_seq = []  # [N, tensor[sz_b, J]]

        # other variables
        self.action_seq = []  # action index with shape [N, tensor[sz_b]]
        self.reward_seq = []  # reward value with shape [N, tensor[sz_b]]
        self.val_seq = []  # state value with shape [N, tensor[sz_b]]
        self.done_seq = []  # done flag with shape [N, tensor[sz_b]]
        self.log_probs = []  # log(p_{\theta_old}(a_t|s_t)) with shape [N, tensor[sz_b]]
        self.cf_seq = []  # heuristic counterfactual signals per transition [N, tensor[sz_b]]

    def clear_memory(self):
        self.clear_state()
        del self.action_seq[:]
        del self.reward_seq[:]
        del self.val_seq[:]
        del self.done_seq[:]
        del self.log_probs[:]
        del self.cf_seq[:]

    def clear_state(self):
        del self.fea_j_seq[:]
        del self.op_mask_seq[:]
        del self.fea_m_seq[:]
        del self.mch_mask_seq[:]
        del self.dynamic_pair_mask_seq[:]
        del self.comp_idx_seq[:]
        del self.candidate_seq[:]
        del self.fea_pairs_seq[:]

    def push(self, state):
        """
            push a state into the memory
        :param state: the MDP state
        :return:
        """
        self.fea_j_seq.append(state.fea_j_tensor)
        self.op_mask_seq.append(state.op_mask_tensor)
        self.fea_m_seq.append(state.fea_m_tensor)
        self.mch_mask_seq.append(state.mch_mask_tensor)
        self.dynamic_pair_mask_seq.append(state.dynamic_pair_mask_tensor)
        self.comp_idx_seq.append(state.comp_idx_tensor)
        self.candidate_seq.append(state.candidate_tensor)
        self.fea_pairs_seq.append(state.fea_pairs_tensor)

    def transpose_data(self):
        """
            transpose the first and second dimension of collected variables
        """
        # 14
        t_Fea_j_seq = torch.stack(self.fea_j_seq, dim=0).transpose(0, 1).flatten(0, 1)
        t_op_mask_seq = torch.stack(self.op_mask_seq, dim=0).transpose(0, 1).flatten(0, 1)
        t_Fea_m_seq = torch.stack(self.fea_m_seq, dim=0).transpose(0, 1).flatten(0, 1)
        t_mch_mask_seq = torch.stack(self.mch_mask_seq, dim=0).transpose(0, 1).flatten(0, 1)
        t_dynamicMask_seq = torch.stack(self.dynamic_pair_mask_seq, dim=0).transpose(0, 1).flatten(0, 1)
        t_Compete_m_seq = torch.stack(self.comp_idx_seq, dim=0).transpose(0, 1).flatten(0, 1)
        t_candidate_seq = torch.stack(self.candidate_seq, dim=0).transpose(0, 1).flatten(0, 1)
        t_pairMessage_seq = torch.stack(self.fea_pairs_seq, dim=0).transpose(0, 1).flatten(0, 1)
        t_action_seq = torch.stack(self.action_seq, dim=0).transpose(0, 1).flatten(0, 1)
        t_reward_seq = torch.stack(self.reward_seq, dim=0).transpose(0, 1).flatten(0, 1)
        self.t_old_val_seq = torch.stack(self.val_seq, dim=0).transpose(0, 1)
        t_val_seq = self.t_old_val_seq.flatten(0, 1)
        t_done_seq = torch.stack(self.done_seq, dim=0).transpose(0, 1).flatten(0, 1)
        t_logprobs_seq = torch.stack(self.log_probs, dim=0).transpose(0, 1).flatten(0, 1)
        if self.cf_seq:
            t_cf_seq = torch.stack(self.cf_seq, dim=0).transpose(0, 1)
        else:
            t_cf_seq = None

        return t_Fea_j_seq, t_op_mask_seq, t_Fea_m_seq, t_mch_mask_seq, t_dynamicMask_seq, \
               t_Compete_m_seq, t_candidate_seq, t_pairMessage_seq, \
               t_action_seq, t_reward_seq, t_val_seq, t_done_seq, t_logprobs_seq, t_cf_seq

    def get_gae_advantages(self, cf_mix_coef: float = 0.0, cf_min_std: float = 0.0):
        """
            Compute the generalized advantage estimates
        :return: advantage sequences, state value sequence
        """
        # Shapes: reward_arr/values/dones are [T, E]
        reward_arr = torch.stack(self.reward_seq, dim=0)
        values = self.t_old_val_seq.transpose(0, 1)
        dones = torch.stack(self.done_seq, dim=0).to(values.device).float()
        len_trajectory, len_envs = reward_arr.shape

        adv = torch.zeros(len_envs, device=values.device)
        advantage_seq = []
        for t in reversed(range(len_trajectory)):
            # If done at t, bootstrap is cut (mask=0)
            if t == len_trajectory - 1:
                next_value = torch.zeros_like(values[t])
                mask = 1.0 - dones[t]
            else:
                next_value = values[t + 1]
                mask = 1.0 - dones[t]

            delta_t = reward_arr[t] + self.gamma * next_value * mask - values[t]
            adv = delta_t + self.gamma * self.gae_lambda * mask * adv
            advantage_seq.insert(0, adv)

        # [E, T]
        t_advantage_seq = torch.stack(advantage_seq, dim=0).transpose(0, 1).to(torch.float32)

        # V-targets = Adv + V; shape flatten to [E*T]
        v_target_seq = (t_advantage_seq + self.t_old_val_seq).flatten(0, 1)

        # per-env normalization along time
        t_advantage_seq = (t_advantage_seq - t_advantage_seq.mean(dim=1, keepdim=True)) \
                          / (t_advantage_seq.std(dim=1, keepdim=True) + 1e-8)

        if cf_mix_coef > 1e-6 and self.cf_seq:
            cf_signals = torch.stack(self.cf_seq, dim=0).transpose(0, 1)
            cf_signals = cf_signals.to(t_advantage_seq.dtype).to(t_advantage_seq.device)
            cf_mean = cf_signals.mean(dim=1, keepdim=True)
            cf_std = cf_signals.std(dim=1, keepdim=True)
            cf_adv_norm = (cf_signals - cf_mean) / (cf_std + 1e-8)

            if cf_min_std > 0.0:
                valid = (cf_std > cf_min_std).float()
            else:
                valid = torch.ones_like(cf_std)

            mix_coeff = (cf_mix_coef * valid).expand(-1, t_advantage_seq.size(1))
            cf_blend = torch.where(valid.expand_as(cf_adv_norm) > 0.5, cf_adv_norm, t_advantage_seq)
            t_advantage_seq = (1.0 - mix_coeff) * t_advantage_seq + mix_coeff * cf_blend

        return t_advantage_seq.flatten(0, 1), v_target_seq


class PPO:
    def __init__(self, config):
        """
            The implementation of PPO algorithm
        :param config: a package of parameters
        """
        self.lr = config.lr
        self.gamma = config.gamma
        self.gae_lambda = config.gae_lambda
        self.eps_clip = config.eps_clip
        self.k_epochs = config.k_epochs
        self.tau = config.tau

        self.ploss_coef = config.ploss_coef
        self.vloss_coef = config.vloss_coef
        self.entloss_coef = config.entloss_coef
        self.minibatch_size = config.minibatch_size

        # 动态模型选择:根据配置决定使用传统DAN还是动态DAN
        enable_dynamic_attn = getattr(config, 'enable_dynamic_attention', False)
        enable_temporal_op = getattr(config, 'enable_temporal_op_attn', False)

        if enable_dynamic_attn or enable_temporal_op:
            self.policy = DynamicDANIEL(config)
        else:
            self.policy = DANIEL(config)

        self.policy_old = deepcopy(self.policy)

        self.policy_old.load_state_dict(self.policy.state_dict())

        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=self.lr)
        self.V_loss_2 = nn.MSELoss()
        self.device = torch.device(config.device)

        self.jm_cf_enable = bool(getattr(config, 'jm_cf_enable', False))
        self.jm_cf_mix_coef = float(getattr(config, 'jm_cf_mix_coef', 0.0))
        self.jm_cf_min_std = float(getattr(config, 'jm_cf_min_std', 0.0))

        # Note: Surrogate and Shapley-style critic removed; keep PPO baseline simple and stable.

    def update(self, memory):
        '''
        :param memory: data used for PPO training
        :return: total_loss and critic_loss
        '''

        t_data = memory.transpose_data()

        (t_Fea_j_seq, t_op_mask_seq, t_Fea_m_seq, t_mch_mask_seq, t_dynamicMask_seq,
         t_Compete_m_seq, t_candidate_seq, t_pairMessage_seq, t_action_seq, t_reward_seq,
         t_val_seq, t_done_seq, t_logprobs_seq, t_cf_seq) = t_data

        cf_mix = self.jm_cf_mix_coef if self.jm_cf_enable else 0.0
        cf_min_std = self.jm_cf_min_std if self.jm_cf_enable else 0.0
        t_advantage_seq, v_target_seq = memory.get_gae_advantages(
            cf_mix_coef=cf_mix,
            cf_min_std=cf_min_std,
        )

        full_batch_size = t_action_seq.size(0)
        num_batch = int(np.ceil(full_batch_size / self.minibatch_size))

        loss_epochs = 0
        v_loss_epochs = 0

        for _ in range(self.k_epochs):

            # Split into multiple batches of updates due to memory limitations
            for i in range(num_batch):
                if i + 1 < num_batch:
                    start_idx = i * self.minibatch_size
                    end_idx = (i + 1) * self.minibatch_size
                else:
                    # the last batch
                    start_idx = i * self.minibatch_size
                    end_idx = full_batch_size

                # Forward pass
                pis, vals = self.policy(fea_j=t_Fea_j_seq[start_idx:end_idx],
                                        op_mask=t_op_mask_seq[start_idx:end_idx],
                                        candidate=t_candidate_seq[start_idx:end_idx],
                                        fea_m=t_Fea_m_seq[start_idx:end_idx],
                                        mch_mask=t_mch_mask_seq[start_idx:end_idx],
                                        comp_idx=t_Compete_m_seq[start_idx:end_idx],
                                        dynamic_pair_mask=t_dynamicMask_seq[start_idx:end_idx],
                                        fea_pairs=t_pairMessage_seq[start_idx:end_idx])
                # Minimal numeric guard only; mask handling is centralized in policy forward
                pis = torch.nan_to_num(pis, nan=0.0, posinf=0.0, neginf=0.0)

                action_batch = t_action_seq[start_idx: end_idx]
                logprobs, ent_loss = eval_actions(pis, action_batch)
                old_logprobs = t_logprobs_seq[start_idx: end_idx].detach()
                ratios = torch.exp(logprobs - old_logprobs)

                advantages = t_advantage_seq[start_idx: end_idx]
                surr1 = ratios * advantages
                surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages

                v_loss = self.V_loss_2(vals.squeeze(1), v_target_seq[start_idx: end_idx])
                p_loss = - torch.min(surr1, surr2)
                ent_loss = - ent_loss.clone()
                loss = self.vloss_coef * v_loss + self.ploss_coef * p_loss + self.entloss_coef * ent_loss

                # Surrogate lookahead loss removed

                # do not add set-critic loss to policy loss; optimize critic separately

                # diagnostics (approx KL & clip fraction)
                with torch.no_grad():
                    approx_kl = (old_logprobs - logprobs).mean()
                    clip_frac = ((ratios - 1.0).abs() > self.eps_clip).float().mean()
                    # store as members for optional logging by caller
                    self._last_approx_kl = float(approx_kl.item())
                    self._last_clip_frac = float(clip_frac.item())

                self.optimizer.zero_grad(set_to_none=True)
                loss_mean = loss.mean()
                loss_epochs += loss_mean.detach()
                v_loss_epochs += v_loss.mean().detach()
                loss_mean.backward()
                # gradient clipping to stabilise updates
                try:
                    torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=0.5)
                except Exception:
                    pass
                self.optimizer.step()
        # soft update
        for policy_old_params, policy_params in zip(self.policy_old.parameters(), self.policy.parameters()):
            policy_old_params.data.copy_(self.tau * policy_old_params.data + (1 - self.tau) * policy_params.data)

        return loss_epochs.item() / self.k_epochs, v_loss_epochs.item() / self.k_epochs


def PPO_initialize():
    ppo = PPO(config=configs)
    return ppo
