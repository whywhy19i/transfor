from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn

from params import configs
from model.resource_policy import ResourcePolicy


class CentralCritic(nn.Module):
    """Centralized critic to estimate Q(s, a_res) from resource observation and action id.

    Input: concat([obs_res, action_norm]), where action_norm in [0,1].
    """
    def __init__(self, input_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def q(self, obs: torch.Tensor, actions: torch.Tensor, num_actions: int, *, onehot: bool = False) -> torch.Tensor:
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)
        actions = actions.to(obs.device)
        if onehot:
            a_enc = torch.nn.functional.one_hot(actions.long(), num_classes=max(1, num_actions)).float()
        else:
            actions = actions.float()
            denom = max(1, num_actions - 1)
            a_enc = (actions / denom).unsqueeze(-1)
        x = torch.cat([obs, a_enc], dim=-1)
        x = torch.nan_to_num(x, nan=0.0, posinf=1e6, neginf=-1e6)
        q = self.net(x).squeeze(-1)
        return q




@dataclass
class ResourceTransition:
    obs: torch.Tensor
    action: torch.Tensor
    reward: float
    done: bool
    log_prob: torch.Tensor
    value: torch.Tensor
    mask: Optional[torch.Tensor] = None  # 1 for feasible resources, shape [R]
    adv: Optional[torch.Tensor] = None   # counterfactual advantage (COMA-style)
    next_obs: Optional[torch.Tensor] = None
    next_mask: Optional[torch.Tensor] = None


class ResourceMemory:
    def __init__(self, gamma: float, gae_lambda: float, device: torch.device):
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.device = device
        self.clear()

    def push(self, obs, action, reward, done, log_prob, value,
             mask: Optional[torch.Tensor] = None,
             adv: Optional[float | torch.Tensor] = None,
             next_obs: Optional[torch.Tensor] = None,
             next_mask: Optional[torch.Tensor] = None) -> ResourceTransition:
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        action_tensor = torch.as_tensor(action, dtype=torch.long, device=self.device)
        mask_tensor = None
        if mask is not None:
            mask_tensor = torch.as_tensor(mask, dtype=torch.float32, device=self.device)
        adv_tensor = None
        if adv is not None:
            adv_tensor = torch.as_tensor(adv, dtype=torch.float32, device=self.device)
        next_obs_tensor = None
        if next_obs is not None:
            next_obs_tensor = torch.as_tensor(next_obs, dtype=torch.float32, device=self.device)
        next_mask_tensor = None
        if next_mask is not None:
            next_mask_tensor = torch.as_tensor(next_mask, dtype=torch.float32, device=self.device)

        tr = ResourceTransition(
            obs=obs_tensor,
            action=action_tensor,
            reward=float(reward),
            done=bool(done),
            log_prob=log_prob.to(self.device),
            value=value.to(self.device),
            mask=mask_tensor,
            adv=adv_tensor,
            next_obs=next_obs_tensor,
            next_mask=next_mask_tensor,
        )
        self.buffer.append(tr)
        return tr

    def clear(self):
        self.buffer: List[ResourceTransition] = []

    def __len__(self):
        return len(self.buffer)

    def batch(self):
        obs = torch.stack([t.obs for t in self.buffer])
        actions = torch.stack([t.action for t in self.buffer]).long()
        rewards = torch.as_tensor([t.reward for t in self.buffer], dtype=torch.float32, device=self.device)
        dones = torch.as_tensor([t.done for t in self.buffer], dtype=torch.float32, device=self.device)
        log_probs = torch.stack([t.log_prob for t in self.buffer])
        values = torch.stack([t.value for t in self.buffer])
        # Masks must be consistent across transitions if used
        any_mask = any(t.mask is not None for t in self.buffer)
        if any_mask:
            if not all(t.mask is not None for t in self.buffer):
                raise ValueError('Inconsistent resource masks in buffer: provide masks for all transitions or none.')
            masks = torch.stack([t.mask for t in self.buffer])
        else:
            masks = None
        # Collect optional counterfactual advantages
        any_adv = any(t.adv is not None for t in self.buffer)
        if any_adv:
            advs = []
            # Find a reference tensor shape for zeros
            ref_adv = next((x.adv for x in self.buffer if x.adv is not None), None)
            for t in self.buffer:
                if t.adv is None:
                    advs.append(torch.zeros_like(ref_adv))
                else:
                    advs.append(t.adv)
            advs = torch.stack(advs)
        else:
            advs = None
        # Next observations/masks for TD targets
        any_nobs = any(t.next_obs is not None for t in self.buffer)
        if any_nobs:
            next_obs = []
            any_next_mask = any(t.next_mask is not None for t in self.buffer)
            ref_next_obs = next((x.next_obs for x in self.buffer if x.next_obs is not None), None)
            for t in self.buffer:
                if t.next_obs is None:
                    next_obs.append(torch.zeros_like(ref_next_obs))
                else:
                    next_obs.append(t.next_obs)
            next_obs = torch.stack(next_obs)
            if any_next_mask:
                # Tolerate partially-missing next_masks by filling missing with ones
                ref_nm = next((x.next_mask for x in self.buffer if x.next_mask is not None), None)
                if ref_nm is not None and not all(t.next_mask is not None for t in self.buffer):
                    nm_list = []
                    for t in self.buffer:
                        if t.next_mask is None:
                            nm_list.append(torch.ones_like(ref_nm))
                        else:
                            nm_list.append(t.next_mask)
                    next_masks = torch.stack(nm_list)
                else:
                    next_masks = torch.stack([t.next_mask for t in self.buffer])
            else:
                next_masks = None
        else:
            next_obs = None
            next_masks = None

        return obs, actions, rewards, dones, log_probs, values, masks, advs, next_obs, next_masks

    def compute_returns_advantages(self):
        # batch() returns: obs, actions, rewards, dones, log_probs, values, masks, advs, next_obs, next_masks
        bat = self.batch()
        rewards = bat[2]
        dones = bat[3]
        values = bat[5]
        advantages = torch.zeros_like(rewards)
        gae = torch.zeros(1, device=self.device)
        next_value = torch.zeros(1, device=self.device)

        for t in reversed(range(len(rewards))):
            mask = 1.0 - dones[t]
            delta = rewards[t] + self.gamma * next_value * mask - values[t]
            gae = delta + self.gamma * self.gae_lambda * mask * gae
            advantages[t] = gae
            next_value = values[t].detach()

        returns = advantages + values
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        return returns.detach(), advantages.detach()


class ResourcePPO:
    def __init__(self, input_dim: int, num_resources: int):
        self.device = torch.device(configs.device)
        self.policy = ResourcePolicy(
            input_dim=input_dim,
            num_resources=num_resources,
            hidden_dim=configs.resource_agent_hidden_dim,
            num_layers=configs.resource_agent_num_layers
        ).to(self.device)
        self.policy_old = ResourcePolicy(
            input_dim=input_dim,
            num_resources=num_resources,
            hidden_dim=configs.resource_agent_hidden_dim,
            num_layers=configs.resource_agent_num_layers
        ).to(self.device)
        self.policy_old.load_state_dict(self.policy.state_dict())

        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=configs.resource_agent_lr)
        self.value_loss = nn.MSELoss()
        self.num_resources = num_resources

        # Optional centralized critic (COMA-style counterfactual advantage)
        self.use_central_critic = bool(getattr(configs, 'use_central_critic', False))
        if self.use_central_critic:
            # critic input: [obs_dim + action_encoding]
            self.cc_use_onehot = bool(getattr(configs, 'central_critic_action_onehot', True))
            action_enc_dim = (num_resources if self.cc_use_onehot else 1)
            self.central_critic = CentralCritic(input_dim=input_dim + action_enc_dim,
                                                hidden_dim=getattr(configs, 'central_critic_hidden_dim', 128)).to(self.device)
            self.cc_optimizer = torch.optim.Adam(self.central_critic.parameters(),
                                                 lr=getattr(configs, 'central_critic_lr', configs.resource_agent_lr))
            self.cc_coef = float(getattr(configs, 'central_critic_coef', 1.0))
            # logging controls
            self._update_step = 0
            self._log_every = int(getattr(configs, 'central_critic_log_every', 50))

    def act(self, obs: np.ndarray | torch.Tensor, mask: Optional[np.ndarray | torch.Tensor] = None):
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        mask_tensor = None
        if mask is not None:
            mask_tensor = torch.as_tensor(mask, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            action, log_prob, value = self.policy_old.act(obs_tensor, mask=mask_tensor)
        return action.cpu(), log_prob.cpu(), value.cpu()

    def greedy_act(self, obs: np.ndarray | torch.Tensor, mask: Optional[np.ndarray | torch.Tensor] = None) -> int:
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        mask_tensor = None
        if mask is not None:
            mask_tensor = torch.as_tensor(mask, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            logits, _ = self.policy.forward(obs_tensor, mask=mask_tensor)
            action = torch.argmax(logits, dim=-1)
        return int(action.item())

    def evaluate(self, obs: torch.Tensor, actions: torch.Tensor, mask: Optional[torch.Tensor] = None):
        return self.policy.evaluate(obs, actions, mask=mask)

    def update(self, memory: ResourceMemory):
        if len(memory) == 0:
            return 0.0, 0.0

        obs, actions, rewards, dones, old_log_probs, old_values, masks, cf_advs, next_obs, next_masks = memory.batch()
        returns, advantages = memory.compute_returns_advantages()
        # Blend counterfactual advantages if provided
        if cf_advs is not None:
            alpha = float(getattr(configs, 'resource_adv_mix_coef', 0.5))
            # Normalize cf_advs per batch similarly to advantages
            cf_advs_n = (cf_advs - cf_advs.mean()) / (cf_advs.std() + 1e-8)
            advantages = (1.0 - alpha) * advantages + alpha * cf_advs_n

        full_batch = len(actions)
        batch_size = min(configs.minibatch_size, full_batch)
        losses = []
        value_losses = []

        # Collect per-batch diagnostics for centralized critic
        cc_adv_means: List[float] = []
        cc_adv_stds: List[float] = []
        cc_td_mses: List[float] = []

        for _ in range(configs.k_epochs):
            idx = torch.randperm(full_batch)
            for start in range(0, full_batch, batch_size):
                end = min(start + batch_size, full_batch)
                batch_idx = idx[start:end]

                batch_obs = obs[batch_idx].to(self.device)
                batch_actions = actions[batch_idx].to(self.device)
                batch_returns = returns[batch_idx].to(self.device)
                batch_adv = advantages[batch_idx].to(self.device)
                batch_old_log_probs = old_log_probs[batch_idx].to(self.device)

                if masks is not None:
                    batch_masks = masks[batch_idx].to(self.device)
                else:
                    batch_masks = None
                log_probs, entropy, values = self.policy.evaluate(batch_obs, batch_actions, mask=batch_masks)
                ratios = torch.exp(log_probs - batch_old_log_probs)

                value_loss = self.value_loss(values, batch_returns)
                entropy_loss = -entropy.mean()

                # Default PPO policy loss with (mixed) advantages
                surr1 = ratios * batch_adv
                surr2 = torch.clamp(ratios, 1 - configs.eps_clip, 1 + configs.eps_clip) * batch_adv
                policy_loss = -torch.min(surr1, surr2).mean()

                total_loss = (configs.ploss_coef * policy_loss +
                              configs.vloss_coef * value_loss +
                              configs.entloss_coef * entropy_loss)

                # If centralized critic enabled: compute COMA-style advantage and train critic
                if self.use_central_critic:
                    with torch.no_grad():
                        logits, _ = self.policy.forward(batch_obs, mask=batch_masks)
                        probs = torch.softmax(logits, dim=-1)
                        # Apply feasibility mask and normalise
                        if batch_masks is not None:
                            probs = probs * batch_masks
                            probs = probs / (probs.sum(dim=-1, keepdim=True) + 1e-8)
                            # Epsilon-smoothing within feasible set to avoid degeneracy
                            eps = float(getattr(configs, 'central_critic_eps_baseline', 0.1))
                            if eps > 0.0:
                                feas_counts = batch_masks.sum(dim=-1, keepdim=True).clamp(min=1.0)
                                uniform = batch_masks / feas_counts
                                probs = (1.0 - eps) * probs + eps * uniform
                        else:
                            eps = float(getattr(configs, 'central_critic_eps_baseline', 0.1))
                            if eps > 0.0 and self.num_resources > 0:
                                uniform = torch.full_like(probs, 1.0 / float(self.num_resources))
                                probs = (1.0 - eps) * probs + eps * uniform

                    q_sel = self.central_critic.q(batch_obs, batch_actions, self.num_resources, onehot=self.cc_use_onehot)
                    q_exp = torch.zeros_like(q_sel)
                    for a_id in range(self.num_resources):
                        a_vec = torch.full_like(batch_actions, fill_value=a_id)
                        q_a = self.central_critic.q(batch_obs, a_vec, self.num_resources, onehot=self.cc_use_onehot)
                        q_exp = q_exp + probs[:, a_id] * q_a
                    adv_raw = q_sel - q_exp
                    adv_c = adv_raw
                    adv_c = (adv_c - adv_c.mean()) / (adv_c.std() + 1e-8)

                    surr1_c = ratios * adv_c.detach()
                    surr2_c = torch.clamp(ratios, 1 - configs.eps_clip, 1 + configs.eps_clip) * adv_c.detach()
                    policy_loss_c = -torch.min(surr1_c, surr2_c).mean()

                    # TD(0) target: r_t + gamma * (1 - done_t) * V_next, where V_next = E_a'[Q(s', a')]
                    if next_obs is not None:
                        batch_next_obs = next_obs[batch_idx].to(self.device)
                        if next_masks is not None:
                            batch_next_masks = next_masks[batch_idx].to(self.device)
                        else:
                            batch_next_masks = None
                        # Compute next policy over actions
                        logits_n, _ = self.policy.forward(batch_next_obs, mask=batch_next_masks)
                        probs_n = torch.softmax(logits_n, dim=-1)
                        if batch_next_masks is not None:
                            probs_n = probs_n * batch_next_masks
                            probs_n = probs_n / (probs_n.sum(dim=-1, keepdim=True) + 1e-8)
                            eps = float(getattr(configs, 'central_critic_eps_baseline', 0.1))
                            if eps > 0.0:
                                feas_counts_n = batch_next_masks.sum(dim=-1, keepdim=True).clamp(min=1.0)
                                uniform_n = batch_next_masks / feas_counts_n
                                probs_n = (1.0 - eps) * probs_n + eps * uniform_n
                        else:
                            eps = float(getattr(configs, 'central_critic_eps_baseline', 0.1))
                            if eps > 0.0 and self.num_resources > 0:
                                uniform_n = torch.full_like(probs_n, 1.0 / float(self.num_resources))
                                probs_n = (1.0 - eps) * probs_n + eps * uniform_n
                        # Expected Q at next state
                        v_next = torch.zeros_like(q_sel)
                        for a_id in range(self.num_resources):
                            a_vec_n = torch.full_like(batch_actions, fill_value=a_id)
                            q_a_n = self.central_critic.q(batch_next_obs, a_vec_n, self.num_resources, onehot=self.cc_use_onehot)
                            v_next = v_next + probs_n[:, a_id] * q_a_n
                    else:
                        v_next = torch.zeros_like(q_sel)

                    gamma = memory.gamma if hasattr(memory, 'gamma') else 0.95
                    td_target = batch_returns.detach()  # start from MC return as fallback
                    # Prefer TD(0) for critic training
                    td_target = rewards[batch_idx].to(self.device) + (gamma * (1.0 - dones[batch_idx].to(self.device)) * v_next.detach())

                    # TD diagnostics (MSE)
                    td_err = (q_sel - td_target).pow(2).mean()
                    cc_loss = td_err

                    # Blend PPO-advantage and COMA-advantage actor losses for stability
                    mix = float(getattr(configs, 'central_critic_actor_mix', 0.5))
                    # If COMA advantage variance is too small, reduce its weight
                    adv_var = float(adv_raw.detach().var().item())
                    min_var = float(getattr(configs, 'central_critic_min_adv_var', 1e-6))
                    if adv_var < min_var:
                        mix = 0.0

                    mixed_actor_loss = (mix * policy_loss_c + (1.0 - mix) * policy_loss)

                    total_loss = (configs.ploss_coef * mixed_actor_loss +
                                  configs.vloss_coef * value_loss +
                                  configs.entloss_coef * entropy_loss +
                                  self.cc_coef * cc_loss)

                self.optimizer.zero_grad()
                if self.use_central_critic:
                    self.cc_optimizer.zero_grad()
                total_loss.backward()
                self.optimizer.step()
                if self.use_central_critic:
                    self.cc_optimizer.step()

                losses.append(total_loss.item())
                value_losses.append(value_loss.item())
                if self.use_central_critic:
                    # Collect diagnostics per batch
                    cc_adv_means.append(float(adv_raw.detach().mean().item()))
                    cc_adv_stds.append(float(adv_raw.detach().std().item()))
                    cc_td_mses.append(float(td_err.detach().item()))

        self.policy_old.load_state_dict(self.policy.state_dict())
        memory.clear()
        mean_loss = float(np.mean(losses)) if losses else 0.0
        mean_value = float(np.mean(value_losses)) if value_losses else 0.0
        # Print centralized critic diagnostics periodically
        if self.use_central_critic:
            self._update_step += 1
            if self._update_step % max(1, self._log_every) == 0 and cc_adv_means:
                try:
                    adv_mean = float(np.mean(cc_adv_means))
                    adv_var = float(np.mean(np.array(cc_adv_stds) ** 2))
                    td_mse = float(np.mean(cc_td_mses))
                    print(f"[CentralCritic] step={self._update_step} adv_mean={adv_mean:.4f} adv_var={adv_var:.4f} td_mse={td_mse:.6f}")
                except Exception:
                    pass
        return mean_loss, mean_value
