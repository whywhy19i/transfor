import torch
import numpy as np


def to_tensor_mask(mask) -> torch.Tensor:
    """Convert a feasibility mask to float tensor with shape [B, A] or [B, J, M].

    Semantics: 1.0 for feasible, 0.0 for infeasible.
    Accepts numpy arrays or torch tensors; bool means True=feasible.
    """
    if isinstance(mask, np.ndarray):
        t = torch.from_numpy(mask)
    else:
        t = torch.as_tensor(mask)
    if t.dtype == torch.bool:
        t = t.to(torch.float32)
    elif t.dtype not in (torch.float32, torch.float64):
        t = t.to(torch.float32)
    return t


def masked_softmax(logits: torch.Tensor, mask: torch.Tensor | None, dim: int = -1) -> torch.Tensor:
    """Apply feasibility mask to logits then softmax with a uniform-over-feasible fallback.

    - `mask` semantics: 1 for feasible, 0 for infeasible. Shape broadcastable to `logits`.
    - If every entry in a row is infeasible (all zeros), falls back to uniform over all entries.
    """
    if mask is None:
        return torch.softmax(logits, dim=dim)

    # Align dims
    if mask.dim() < logits.dim():
        # try to expand on the left if needed
        for _ in range(logits.dim() - mask.dim()):
            mask = mask.unsqueeze(0)
    mask = mask.to(dtype=logits.dtype, device=logits.device)

    neg_large = torch.finfo(logits.dtype).min / 4
    masked_logits = torch.where(mask > 0.5, logits, torch.full_like(logits, neg_large))
    probs = torch.softmax(masked_logits, dim=dim)
    probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
    row_sum = probs.sum(dim=dim, keepdim=True)

    # Fallback: if all masked or numerical underflow, use uniform over feasible actions
    feas = (mask > 0.5).to(dtype=probs.dtype)
    feas_sum = feas.sum(dim=dim, keepdim=True)
    # Avoid division by zero => uniform over all actions when feas_sum==0
    uniform_feas = torch.where(
        feas_sum > 0,
        feas / (feas_sum + 1e-8),
        torch.full_like(probs, 1.0 / probs.size(dim))
    )
    probs = torch.where(row_sum > 0, probs / (row_sum + 1e-8), uniform_feas)
    return probs


def build_flat_action_mask_from_dynamic(dynamic_pair_mask: torch.Tensor | np.ndarray) -> torch.Tensor:
    """Convert dynamic_pair_mask [B, J, M] (True=infeasible) to flat feasibility mask [B, J*M]."""
    if isinstance(dynamic_pair_mask, np.ndarray):
        t = torch.from_numpy(dynamic_pair_mask)
    else:
        t = torch.as_tensor(dynamic_pair_mask)
    feas = (~t).to(torch.float32)  # True -> infeasible, so invert
    if feas.dim() == 3:
        B, J, M = feas.shape
        feas = feas.reshape(B, J * M)
    return feas

