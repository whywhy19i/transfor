import torch
import torch.nn as nn
import torch.nn.functional as F


class ResourcePolicy(nn.Module):
    """Simple MLP actor-critic for dynamic resource assignment.

    Supports action masking so the policy only considers feasible resources.
    """

    def __init__(self, input_dim: int, num_resources: int, hidden_dim: int = 64, num_layers: int = 2):
        super().__init__()
        if num_resources <= 0:
            raise ValueError('ResourcePolicy requires num_resources > 0.')

        layers = []
        last_dim = input_dim
        for _ in range(max(1, num_layers)):
            layers.append(nn.Linear(last_dim, hidden_dim))
            layers.append(nn.ReLU())
            last_dim = hidden_dim
        self.actor_body = nn.Sequential(*layers)
        self.actor_head = nn.Linear(last_dim, num_resources)

        critic_layers = []
        last_dim_v = input_dim
        for _ in range(max(1, num_layers)):
            critic_layers.append(nn.Linear(last_dim_v, hidden_dim))
            critic_layers.append(nn.ReLU())
            last_dim_v = hidden_dim
        self.critic_body = nn.Sequential(*critic_layers)
        self.value_head = nn.Linear(last_dim_v, 1)

    def forward(self, obs: torch.Tensor, mask: torch.Tensor | None = None):
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)
        obs = torch.nan_to_num(obs, nan=0.0, posinf=1e6, neginf=-1e6)
        x = self.actor_body(obs)
        logits = self.actor_head(x)
        # Apply action mask if provided: mask shape [B, R] or [R], 1 for feasible, 0 for infeasible
        if mask is not None:
            if mask.dim() == 1:
                mask = mask.unsqueeze(0)
            mask = mask.to(dtype=logits.dtype, device=logits.device)
            # Set infeasible logits to a very negative value to remove them from the support
            neg_inf = torch.finfo(logits.dtype).min / 2
            logits = torch.where(mask > 0.5, logits, torch.full_like(logits, neg_inf))
        logits = torch.nan_to_num(logits, nan=0.0, posinf=50.0, neginf=-50.0)
        logits = torch.clamp(logits, -50.0, 50.0)

        v = self.critic_body(obs)
        value = self.value_head(v)
        value = torch.nan_to_num(value, nan=0.0)
        return logits, value.squeeze(-1)

    def act(self, obs: torch.Tensor, mask: torch.Tensor | None = None):
        logits, value = self.forward(obs, mask)
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action.squeeze(-1), log_prob.squeeze(-1), value.squeeze(-1)

    def evaluate(self, obs: torch.Tensor, actions: torch.Tensor, mask: torch.Tensor | None = None):
        logits, value = self.forward(obs, mask)
        dist = torch.distributions.Categorical(logits=logits)
        log_prob = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_prob, entropy, value
