# RL Dataflow Refinement - Repository Scan

## Project Overview
FJSP-DRL is a Deep Reinforcement Learning framework for Flexible Job Shop Scheduling using Dual Attention Network (DAN) with PPO algorithm.

## Current RL Architecture

### Core Components

#### 1. **State Representation (EnvState)**
Located: `fjsp_env_*.py`

The complete state `s_t` is constructed with:
```
EnvState:
├── fea_j_tensor: [B, N_ops, 10]           # Operation features
├── op_mask_tensor: [B, N_ops, 3]          # Operation visibility masks
├── fea_m_tensor: [B, N_machines, 8]       # Machine features
├── mch_mask_tensor: [B, N_machines, N_machines]  # Machine attention masks
├── comp_idx_tensor: [B, N_machines, N_machines, N_jobs]  # Competition indicators
├── candidate_tensor: [B, N_jobs]          # Current candidate operations
├── dynamic_pair_mask_tensor: [B, N_jobs, N_machines]  # Valid (job, machine) pairs
└── fea_pairs_tensor: [B, N_jobs, N_machines, 13]  # Pair-wise features
```

#### 2. **Dual Attention Network (DAN)**
Located: `model/main_model.py:11-106`

**Components:**
- `DualAttentionNetwork` (standard) or `DynamicDualAttentionNetwork` (dynamic)
- Multi-layer Operation Attention Blocks (OAB)
- Multi-layer Machine Attention Blocks (MAB)

**Forward Pass:**
```
Input: fea_j, op_mask, fea_m, mch_mask, comp_idx, candidate
Process:
  For each layer:
    fea_j = OAB(fea_j, op_mask)  # Capture job-operation relationships
    fea_m = MAB(fea_m, mch_mask, comp_idx)  # Capture machine interactions
Output:
  fea_j: [B, N_ops, d_out]
  fea_m: [B, N_machines, d_out]
  fea_j_global: [B, d_out]      # Global job representation
  fea_m_global: [B, d_out]      # Global machine representation
```

#### 3. **Actor Network**
Located: `model/main_model.py:242-351 (DANIEL class)`

**Input Construction:**
```
candidate_feature = Cat(
    Fea_j_JC_serialized: [B, J*M, d],      # Job features for each (j,m) pair
    Fea_m_serialized: [B, J*M, d],         # Machine features for each (j,m) pair
    Fea_Gj_input: [B, J*M, d],             # Global job context (broadcast)
    Fea_Gm_input: [B, J*M, d],             # Global machine context (broadcast)
    fea_pairs: [B, J*M, 13]                # Pair-wise features (arrival, wait, etc.)
) → [B, J*M, 4*d + 13]
```

**Forward Pass:**
```
candidate_scores = Actor_MLP(candidate_feature)  # [B, J*M, 1]
logits = candidate_scores.squeeze(-1)            # [B, J*M]
π_θ = MaskedSoftmax(logits, action_mask)         # [B, J*M], feasible pairs only
```

#### 4. **Critic Network**
Located: `model/main_model.py:263-266`

**Input:**
```
global_feature = Cat(
    fea_j_global: [B, d],           # Job summary
    fea_m_global: [B, d],           # Machine summary
    critic_extras: [B, 3]  (optional)  # Feasibility ratio, ETA mean/std
) → [B, 2*d + 3]
```

**Output:**
```
V(s) = Critic_MLP(global_feature)  # [B, 1], scalar value estimate
```

#### 5. **PPO Algorithm**
Located: `model/PPO.py` and `train.py`

**Training Loop Sequence:**
```
Episode t:
  1. Reset environment → state_t
  2. Memory.push(state_t)  # Store state components
  3. π_old, V_old = policy_old(state_t)  # Old policy evaluation
  4. Sample action_t ~ π_old(·|state_t)
  5. Store: action_t, log_π_old(a_t|s_t)
  6. Execute: env.step(action_t) → reward_t, state_{t+1}, done_t
  7. Store: reward_t, done_t
  8. REPEAT until episode ends

Update:
  1. Compute GAE advantages from trajectory
  2. For k epochs:
    For each minibatch:
      π, V = policy(states)
      log_π(a|s) = eval_actions(π, actions)
      L_policy = PPO_loss(π, π_old)
      L_value = MSE(V, targets)
      L_total = L_policy + L_value + L_entropy
      Backward & update
  3. Soft update policy_old ← (1-τ)*policy_old + τ*policy
```

## Data Flow Timing

### **When is State `s_t` Sampled?**

**Timing:** At the beginning of each decision step

**Location:** `train.py:535-540`
```python
while True:
    # 1. STATE SAMPLING
    self._inject_expected_resource_delay(state, self.env)
    self.memory.push(state)  # ← state pushed to memory here

    # 2. POLICY EVALUATION
    with torch.no_grad():
        pi_envs, vals_envs = self.ppo.policy_old(
            fea_j=state.fea_j_tensor,
            ...
        )

    # 3. ACTION SELECTION
    action_envs = sample_action(pi_envs)  # or greedy/mixed

    # 4. ENVIRONMENT STEP
    state, reward_np, done = self.env.step(actions=actions_np)  # ← next state
```

### **Module Inputs/Outputs Summary**

| Module | Input | Output | Timing |
|--------|-------|--------|--------|
| **Environment** | action_t: [B] | state_{t+1}, reward_t, done_t | After each decision |
| **DAN (Feature Exact)** | state_t components | fea_j, fea_m, global_j, global_m | During policy forward |
| **Actor** | concatenated features [B, J*M, 4d+13] | π_θ: [B, J*M] | During policy forward |
| **Critic** | global_feature: [B, 2d+3] | V(s): [B, 1] | During policy forward |
| **Memory** | state_t, action_t, reward_t, log_π_old, done_t | trajectory tensors | During rollout |
| **PPO Update** | transposed memory | loss, gradients | After episode ends |

## Gradient Flow Architecture

### **Forward Pass Flow**
```
state_t
  ↓
DAN feature_exact()
  ├→ fea_j: [B, N, d] ─┐
  ├→ fea_m: [B, M, d] ─┼→ serialization & broadcast
  ├→ fea_j_global: [B, d]
  └→ fea_m_global: [B, d] ─┘
  ↓
candidate_feature: [B, J*M, 4d+13]
  ├→ Actor → π_θ: [B, J*M]
  └→ Critic input: [B, 2d+3] → V(s): [B, 1]
```

### **Backward Pass (Gradient Flow)**
```
Loss = L_policy + L_value + L_entropy

Backward:
  dL/d(π_θ) ← Policy gradient (PPO surrogate)
  dL/d(V) ← Value MSE gradient
  dL/d(entropy) ← Entropy regularization

Accumulated:
  dL/d(candidate_feature) ← Actor gradient
  dL/d(global_feature) ← Critic gradient

  dL/d(fea_j, fea_m, global_j, global_m) ← Via feature concatenation

  dL/d(DAN parameters) ← Via chain rule through OAB/MAB
```

## Key Issues & Gaps

1. **State Sampling Clarity**: State `s_t` is sampled at line 535 of train.py, pushed to memory, then used for policy evaluation
2. **Time Sequence**: Each timestep follows: sample s_t → push → evaluate π, V → select a_t → step env → get r_t, s_{t+1}
3. **Leader-Follower Not Clearly Documented**: Current code handles resource agent separately; not integrated into main DAN forward pass
4. **Gradient Flow Implicit**: No explicit documentation of gradient paths through attention blocks
5. **Missing: Counterfactual Advantage Computation**: How cf_adv for resource agent flows back

## File References
- `model/main_model.py`: DAN, DANIEL architecture
- `model/PPO.py`: Memory, GAE computation, PPO update
- `train.py`: Training loop, state flow orchestration
- `fjsp_env_*.py`: Environment state construction
