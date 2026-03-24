from common_utils import *
from params import configs
from tqdm import tqdm
from data_utils import load_data_from_files, CaseGenerator, SD2_instance_generator, \
    build_dynamic_resource_payload, assemble_metadata
from common_utils import strToSuffix, setup_seed
from fjsp_env_same_op_nums import FJSPEnvForSameOpNums
from fjsp_env_various_op_nums import FJSPEnvForVariousOpNums
from fjsp_env_dynamic import FJSPEnvWithDynamicResource
from copy import deepcopy
from typing import Optional
from pathlib import Path
import os
import random
import time
import sys
import shlex
import math
import numpy as np
import faulthandler
from model.PPO import PPO_initialize
from model.PPO import Memory
from model.resource_ppo import ResourcePPO, ResourceMemory

str_time = time.strftime("%Y%m%d_%H%M%S", time.localtime(time.time()))
os.environ["CUDA_VISIBLE_DEVICES"] = str(configs.device_id)
import torch
import torch.nn.functional as F

device = torch.device(configs.device)
faulthandler.enable()


def _should_use_dynamic_env(config):
    return (getattr(config, 'action_mode', 'jm') != 'jm' or
            getattr(config, 'enable_dynamic_resource', False) or
            getattr(config, 'enable_job_movement', False))


def _build_same_op_env(n_j, n_m, config):
    if not _should_use_dynamic_env(config):
        return FJSPEnvForSameOpNums(n_j, n_m)

    env_cfg = {
        'action_mode': getattr(config, 'action_mode', 'jm'),
        'enable_dynamic_resource': getattr(config, 'enable_dynamic_resource', True),
        'enable_job_movement': getattr(config, 'enable_job_movement', False),
        'num_dynamic_resources': getattr(config, 'num_dynamic_resources', 0),
        'resource_init_positions': getattr(config, 'resource_init_positions', []),
        'resource_move_base': getattr(config, 'resource_move_base', 0.0),
        'resource_move_linear': getattr(config, 'resource_move_linear', 0.0),
        'job_move_base': getattr(config, 'job_move_base', 0.0),
        'job_move_linear': getattr(config, 'job_move_linear', 0.0),
        'enable_resource_decision': getattr(config, 'enable_resource_decision', False),
        'resource_action_penalty': getattr(config, 'resource_action_penalty', 0.0),
        'disable_res_min_arrival_in_pairs': getattr(config, 'disable_res_min_arrival_in_pairs', False),
        # reward split
        'split_credit': getattr(config, 'split_credit', False),
        'split_res_delay_coef': getattr(config, 'split_res_delay_coef', 1.0),
    }
    return FJSPEnvWithDynamicResource(n_j, n_m, env_cfg)


def _set_env_initial_data(env, job_length_list, op_pt_list,
                          resource_info=None, job_move_info=None):
    if isinstance(env, FJSPEnvWithDynamicResource):
        return env.set_initial_data(job_length_list, op_pt_list,
                                    resource_info=resource_info,
                                    job_move_info=job_move_info)
    return env.set_initial_data(job_length_list, op_pt_list)


class Trainer:
    def __init__(self, config):

        self.n_j = config.n_j
        self.n_m = config.n_m
        self.low = config.low
        self.high = config.high
        self.op_per_job_min = int(0.8 * self.n_m)
        self.op_per_job_max = int(1.2 * self.n_m)
        self.data_source = config.data_source
        self.config = config
        self.max_updates = config.max_updates
        self.reset_env_timestep = config.reset_env_timestep
        self.validate_timestep = config.validate_timestep
        self.num_envs = config.num_envs

        if not os.path.exists(f'./trained_network/{self.data_source}'):
            os.makedirs(f'./trained_network/{self.data_source}')
        if not os.path.exists(f'./train_log/{self.data_source}'):
            os.makedirs(f'./train_log/{self.data_source}')

        # Use explicit `.to(device)` across the codebase; avoid setting default tensor type to CUDA
        # which can cause subtle crashes in some PyTorch/CUDA versions.
        torch.set_default_dtype(torch.float32)

        if self.data_source == 'SD1':
            self.data_name = f'{self.n_j}x{self.n_m}'
        elif self.data_source == 'SD2':
            self.data_name = f'{self.n_j}x{self.n_m}{strToSuffix(config.data_suffix)}'

        self.vali_data_path = f'./data/data_train_vali/{self.data_source}/{self.data_name}'
        self.test_data_path = f'./data/{self.data_source}/{self.data_name}'
        self.model_name = f'{self.data_name}{strToSuffix(config.model_suffix)}'

        # Capture invocation metadata for reproducibility when saving artifacts
        self.run_command = self._capture_run_command()
        self.run_invocation_time = time.time()

        # seed
        self.seed_train = config.seed_train
        self.seed_test = config.seed_test
        setup_seed(self.seed_train)

        self.env = _build_same_op_env(self.n_j, self.n_m, config)
        self.test_data = load_data_from_files(self.test_data_path)
        # validation data set
        vali_job_length, vali_op_pt, vali_meta = load_data_from_files(self.vali_data_path)

        if self.data_source == 'SD1':
            self.vali_env = FJSPEnvForVariousOpNums(self.n_j, self.n_m)
        elif self.data_source == 'SD2':
            self.vali_env = _build_same_op_env(self.n_j, self.n_m, config)

        resource_info, job_move_info = assemble_metadata(vali_meta)

        # 强制覆盖：如果配置中的资源数量与元数据中的不同，使用配置中的资源数量重新生成
        config_num_resources = getattr(config, 'num_dynamic_resources', 0)
        regen_resource = False
        if resource_info is not None and config_num_resources > 0:
            loaded_num_resources = resource_info.get('num_dynamic_resources', 0)
            if loaded_num_resources != config_num_resources:
                # 资源数量不匹配，使用配置中的资源数量重新生成
                resource_info = None
                regen_resource = True
        elif resource_info is None and getattr(config, 'enable_dynamic_resource', False):
            regen_resource = True

        regen_job_move = job_move_info is None and getattr(config, 'enable_job_movement', False)

        if regen_resource or regen_job_move:
            gen_res_info, gen_job_info = build_dynamic_resource_payload(
                vali_job_length, vali_op_pt, config,
                seed=getattr(config, 'seed_train', 0))
            if regen_resource and gen_res_info is not None:
                resource_info = gen_res_info
            if regen_job_move and gen_job_info is not None:
                job_move_info = gen_job_info

        _set_env_initial_data(self.vali_env, vali_job_length, vali_op_pt,
                              resource_info=resource_info,
                              job_move_info=job_move_info)

        self.ppo = PPO_initialize()
        self.memory = Memory(gamma=config.gamma, gae_lambda=config.gae_lambda)
        # Keep the starting entropy coefficient to support decay scheduling without breaking defaults
        try:
            self._ent_coef_start = float(getattr(self.ppo, 'entloss_coef', getattr(config, 'entloss_coef', 0.01)))
        except Exception:
            self._ent_coef_start = float(getattr(config, 'entloss_coef', 0.01))

        # ============================================================================
        # DEPRECATED: JM Counterfactual (jm_cf) module is disabled
        # ============================================================================
        # The old jm_cf module had circular dependency issues:
        # - Used resource_delay (from Resource Agent's unstable training policy) as "heuristic"
        # - Created feedback loop: JM CF depends on Resource policy, Resource policy depends on JM actions
        # - Caused performance degradation instead of improvement
        #
        # We now use TEMPORAL REWARD DECOMPOSITION instead:
        # - JM reward = negative change in ideal makespan (captures base scheduling quality)
        # - Resource reward = negative resource delay (captures additional cost from resource selection)
        # - Causally correct and temporally aligned with decision-making hierarchy
        #
        # Force disable jm_cf regardless of config to prevent accidental re-activation
        self.jm_cf_enable = False
        self.jm_cf_mix_coef = 0.0
        self.jm_cf_heuristic = 'disabled'
        self.jm_cf_clip = 0.0

        self.use_resource_agent = (getattr(self.config, 'hierarchical_mode', False) and
                                    getattr(self.config, 'enable_resource_decision', False) and
                                    getattr(self.config, 'enable_dynamic_resource', False) and
                                    getattr(self.config, 'num_dynamic_resources', 0) > 0)
        self.num_resources = getattr(self.env, 'num_resources', getattr(config, 'num_dynamic_resources', 0))
        if self.use_resource_agent and self.num_resources > 0:
            self.resource_obs_dim = self._compute_resource_obs_dim(self.num_resources)
            self.resource_ppo = ResourcePPO(self.resource_obs_dim, self.num_resources)
            res_gamma = getattr(config, 'resource_gamma', 0.95)
            res_gae_lambda = getattr(config, 'resource_gae_lambda', config.gae_lambda)
            self.resource_memory = ResourceMemory(res_gamma, res_gae_lambda,
                                                  torch.device(config.device))
            self.resource_bc_data: list[tuple[np.ndarray, int]] = []
            self.resource_bc_epochs = getattr(config, 'resource_bc_epochs', 10)
            self.resource_bc_batch_size = getattr(config, 'resource_bc_batch_size', 128)
            self.resource_bc_max_samples = getattr(config, 'resource_bc_max_samples', 50000)
            self.resource_bc_trained = False
        else:
            self.use_resource_agent = False
            self.resource_obs_dim = 0
            self.resource_ppo = None
            self.resource_memory = None
            self.resource_bc_data = []
            self.resource_bc_epochs = 0
            self.resource_bc_batch_size = 0
            self.resource_bc_max_samples = 0
            self.resource_bc_trained = True

    @staticmethod
    def _capture_run_command() -> str:
        """Return the exact command used to launch training for traceability."""
        try:
            parts = []
            if sys.executable:
                parts.append(sys.executable)
            parts.extend(sys.argv)
            return ' '.join(shlex.quote(str(p)) for p in parts if p is not None)
        except Exception:
            return ' '.join(str(p) for p in sys.argv)

    def _write_run_metadata(self, bundle_dir: Path) -> None:
        """Persist launch metadata alongside saved weights."""
        try:
            bundle_dir.mkdir(parents=True, exist_ok=True)
        except Exception:
            # If the directory cannot be created we silently skip metadata to avoid training crash.
            return

        command_str = getattr(self, 'run_command', self._capture_run_command())
        launch_ts = getattr(self, 'run_invocation_time', None)
        try:
            launch_time_str = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(launch_ts)) if launch_ts else 'unknown'
        except Exception:
            launch_time_str = 'unknown'
        save_time_str = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())

        metadata_lines = [
            f"launch_timestamp: {launch_time_str}",
            f"save_timestamp: {save_time_str}",
            f"working_directory: {os.getcwd()}",
            f"command: {command_str}",
        ]

        cfg_path = getattr(self.config, 'config_path', None)
        if cfg_path:
            metadata_lines.append(f"config_path: {cfg_path}")
        overrides = getattr(self.config, 'config_overrides', None)
        if overrides:
            metadata_lines.append(f"config_overrides: {' '.join(str(item) for item in overrides)}")

        metadata_path = bundle_dir / 'run_command.txt'
        try:
            metadata_path.write_text('\n'.join(metadata_lines) + '\n', encoding='utf-8')
        except Exception:
            pass

    @staticmethod
    def _compute_resource_obs_dim(num_resources: int) -> int:
        # Base features per resource: [res_free, move, arrival, wait] -> 4
        # Global tail: [job_ready, machine_ready, current_makespan] -> 3
        # Optional extra global features (heat / pt_true / feasible_res_ratio / local_queue, etc.)
        extra_global = int(getattr(configs, 'resource_extra_global_feats', 0))
        return int(max(1, num_resources) * 4 + 3 + extra_global)

    def _resource_control_active(self, update_idx: int) -> bool:
        if not self.use_resource_agent:
            return False
        if getattr(self.config, 'resource_curriculum', False):
            warmup = getattr(self.config, 'resource_curriculum_warmup', 0)
            return update_idx >= warmup
        return True

    def _build_resource_observation(self, env_ref, env_idx: int, job_idx: int, mch_idx: int) -> np.ndarray:
        job_ready = float(env_ref.true_candidate_free_time[env_idx, job_idx])
        machine_ready = float(env_ref.true_mch_free_time[env_idx, mch_idx])
        base_ready = max(job_ready, machine_ready)

        feats: list[float] = []
        num_resources = getattr(env_ref, 'num_resources', self.num_resources)
        move_base = float(getattr(env_ref, 'resource_move_base_true', 0.0))
        move_linear = float(getattr(env_ref, 'resource_move_linear_true', 0.0))
        for res_id in range(num_resources):
            res_free = float(env_ref.true_resource_free_time[env_idx, res_id])
            res_pos = int(env_ref.resource_positions[env_idx, res_id])
            move = float(move_base + move_linear * abs(res_pos - mch_idx))
            arrival = res_free + move
            wait = max(0.0, arrival - base_ready)
            feats.extend([res_free, move, arrival, wait])
        
        feats.extend([job_ready, machine_ready, float(env_ref.current_makespan[env_idx])])

        # Optional: add extra global features to aid centralized critic/actor
        extra_global = int(getattr(self.config, 'resource_extra_global_feats', 0))
        if extra_global > 0:
            try:
                num_m = int(getattr(env_ref, 'number_of_machines', self.n_m))
                num_j = int(getattr(env_ref, 'number_of_jobs', self.n_j))
                # heat over machines: count of ready ops that require resource and can run on machine m
                heat = np.zeros(num_m, dtype=np.float32)
                requires = getattr(env_ref, 'task_requires_resource', None)
                for j in range(num_j):
                    if env_ref.mask[env_idx, j] == 1:
                        continue
                    op_idx_j = int(env_ref.candidate[env_idx, j])
                    if requires is not None and not bool(requires[env_idx, op_idx_j]):
                        continue
                    for m in range(num_m):
                        if env_ref.process_relation[env_idx, op_idx_j, m]:
                            heat[m] += 1.0

                sum_h = float(heat.sum())
                hm_cur = float(heat[mch_idx] / max(1.0, sum_h)) if sum_h > 0 else 0.0
                center_idx = int(np.argmax(heat)) if sum_h > 0 else 0
                center_norm = float(center_idx / max(1, num_m - 1))

                # pt_true normalized for current op-machine
                op_idx_here = int(env_ref.candidate[env_idx, job_idx])
                denom = float(getattr(env_ref, 'pt_upper_bound', 1.0) - getattr(env_ref, 'pt_lower_bound', 0.0) + 1e-8)
                pt_true = 0.0
                try:
                    pt_true = float(env_ref.true_op_pt[env_idx, op_idx_here, mch_idx]) / denom
                except Exception:
                    pt_true = 0.0

                # feasible resources ratio for this op
                feas_ratio = 0.0
                domains = getattr(env_ref, 'resource_domains', None)
                if domains is not None and domains.shape[-1] > 0:
                    feas_cnt = float(domains[env_idx, op_idx_here].sum())
                    feas_ratio = feas_cnt / max(1.0, float(getattr(env_ref, 'num_resources', self.num_resources)))

                # local queue length at current machine normalized by jobs
                rq_at_m = float(heat[mch_idx] / max(1.0, float(num_j)))

                extra_list = [hm_cur, center_norm, pt_true, feas_ratio, rq_at_m]
                feats.extend(extra_list[:extra_global])
            except Exception:
                feats.extend([0.0] * extra_global)
        return np.array(feats, dtype=np.float32)

    def _compute_expected_resource_delay(self, env_ref) -> Optional[np.ndarray]:
        if (not self.use_resource_agent or self.resource_ppo is None or
                getattr(env_ref, 'num_resources', 0) <= 0):
            return None

        num_envs = getattr(env_ref, 'number_of_envs', self.num_envs)
        num_jobs = getattr(env_ref, 'number_of_jobs', self.n_j)
        num_machines = getattr(env_ref, 'number_of_machines', self.n_m)
        num_resources = getattr(env_ref, 'num_resources', self.num_resources)
        if num_envs <= 0 or num_jobs <= 0 or num_machines <= 0 or num_resources <= 0:
            return None

        candidate = getattr(env_ref, 'candidate', None)
        requires = getattr(env_ref, 'task_requires_resource', None)
        process_relation = getattr(env_ref, 'process_relation', None)
        if candidate is None or process_relation is None:
            return None

        domains = getattr(env_ref, 'resource_domains', None)
        resource_positions = getattr(env_ref, 'resource_positions', None)
        true_res_free = getattr(env_ref, 'true_resource_free_time', None)
        true_mch_free = getattr(env_ref, 'true_mch_free_time', None)
        true_job_ready = getattr(env_ref, 'true_candidate_free_time', None)
        mask_jobs = getattr(env_ref, 'mask', None)
        if (resource_positions is None or true_res_free is None or true_mch_free is None or
                true_job_ready is None):
            return None

        move_base = float(getattr(env_ref, 'resource_move_base_true', 0.0))
        move_linear = float(getattr(env_ref, 'resource_move_linear_true', 0.0))
        norm_denom = float(getattr(env_ref, 'pt_upper_bound', 1.0) -
                           getattr(env_ref, 'pt_lower_bound', 0.0) + 1e-8)

        obs_buf: list[np.ndarray] = []
        mask_buf: list[np.ndarray] = []
        arrival_buf: list[np.ndarray] = []
        base_ready_buf: list[float] = []
        index_buf: list[tuple[int, int, int]] = []

        for env_idx in range(num_envs):
            for job_idx in range(num_jobs):
                if mask_jobs is not None and mask_jobs[env_idx, job_idx]:
                    continue
                op_idx = int(candidate[env_idx, job_idx])
                if op_idx < 0:
                    continue
                if requires is not None and not requires[env_idx, op_idx]:
                    continue

                feasible_machines = np.where(process_relation[env_idx, op_idx])[0]
                if feasible_machines.size == 0:
                    continue

                if domains is not None and domains.shape[-1] > 0:
                    feasible_res = np.where(domains[env_idx, op_idx])[0]
                else:
                    feasible_res = np.arange(num_resources)
                if feasible_res.size == 0:
                    continue

                job_ready_true = float(true_job_ready[env_idx, job_idx])

                for mch_idx in feasible_machines:
                    obs_vec = self._build_resource_observation(env_ref, env_idx, job_idx, mch_idx)
                    mask_np = np.zeros(num_resources, dtype=np.float32)
                    mask_np[feasible_res] = 1.0

                    arrivals = np.zeros(num_resources, dtype=np.float32)
                    for res_id in feasible_res:
                        move_true = move_base + move_linear * abs(int(resource_positions[env_idx, res_id]) - mch_idx)
                        arrival_true = true_res_free[env_idx, res_id] + move_true
                        arrivals[res_id] = float(arrival_true)

                    machine_ready_true = float(true_mch_free[env_idx, mch_idx])
                    base_ready_true = max(job_ready_true, machine_ready_true)

                    obs_buf.append(obs_vec)
                    mask_buf.append(mask_np)
                    arrival_buf.append(arrivals)
                    base_ready_buf.append(base_ready_true)
                    index_buf.append((env_idx, job_idx, mch_idx))

        if not obs_buf:
            zeros = np.zeros((num_envs, num_jobs, num_machines), dtype=np.float32)
            return {'delay': zeros, 'value': zeros}

        device = self.resource_ppo.device
        obs_tensor = torch.as_tensor(np.stack(obs_buf), dtype=torch.float32, device=device)
        mask_tensor = torch.as_tensor(np.stack(mask_buf), dtype=torch.float32, device=device)

        with torch.no_grad():
            logits, values = self.resource_ppo.policy.forward(obs_tensor, mask=mask_tensor)
            probs = torch.softmax(logits, dim=-1)
            probs = probs * mask_tensor
            sums = probs.sum(dim=-1, keepdim=True)
            fallback = mask_tensor / (mask_tensor.sum(dim=-1, keepdim=True) + 1e-8)
            probs = torch.where(sums <= 1e-8, fallback, probs / (sums + 1e-8))

        probs_np = probs.detach().cpu().numpy()
        values_np = np.tanh(values.detach().cpu().numpy())  # squash to [-1, 1]
        arrivals_np = np.stack(arrival_buf)
        base_ready_np = np.asarray(base_ready_buf, dtype=np.float32)

        exp_arrivals = (probs_np * arrivals_np).sum(axis=-1)
        delays = np.maximum(0.0, exp_arrivals - base_ready_np) / norm_denom

        delay_tensor = np.zeros((num_envs, num_jobs, num_machines), dtype=np.float32)
        value_tensor = np.zeros((num_envs, num_jobs, num_machines), dtype=np.float32)
        for idx, (env_idx, job_idx, mch_idx) in enumerate(index_buf):
            delay_tensor[env_idx, job_idx, mch_idx] = float(delays[idx])
            value_tensor[env_idx, job_idx, mch_idx] = float(values_np[idx])

        return {
            'delay': delay_tensor,
            'value': value_tensor,
        }

    def _inject_expected_resource_delay(self, state, env_ref) -> None:
        if state is None or getattr(state, 'fea_pairs_tensor', None) is None:
            return
        expected = self._compute_expected_resource_delay(env_ref)
        if expected is None:
            return
        delay = expected.get('delay') if isinstance(expected, dict) else expected
        values = expected.get('value') if isinstance(expected, dict) else None
        try:
            tensor_delay = torch.as_tensor(delay, dtype=state.fea_pairs_tensor.dtype,
                                           device=state.fea_pairs_tensor.device)
            state.fea_pairs_tensor[..., 3] = tensor_delay
            # Cache tensors for downstream counterfactual computation.
            state.expected_resource_delay = tensor_delay
            if values is not None:
                tensor_value = torch.as_tensor(values, dtype=state.fea_pairs_tensor.dtype,
                                               device=state.fea_pairs_tensor.device)
                state.fea_pairs_tensor[..., 4] = tensor_value
                state.expected_resource_value = tensor_value
        except Exception:
            pass

    def _compute_jm_counterfactual(self, state, action_selected: torch.Tensor,
                                   action_mask: torch.Tensor | None,
                                   *, log_debug: bool = False) -> torch.Tensor:
        if action_selected is None:
            raise ValueError("action_selected cannot be None when computing JM counterfactual signal")

        batch_size = action_selected.size(0)
        device_local = action_selected.device
        zero_signal = torch.zeros(batch_size, dtype=torch.float32, device=device_local)

        if (not self.jm_cf_enable) or self.jm_cf_mix_coef < 1e-6:
            return zero_signal
        heuristic = str(getattr(self, 'jm_cf_heuristic', 'wait_time')).lower()

        pair_feats = getattr(state, 'fea_pairs_tensor', None)
        if pair_feats is None or pair_feats.numel() == 0:
            return zero_signal
        if pair_feats.dim() < 4:
            return zero_signal

        metric_tensor: torch.Tensor | None = None
        if heuristic == 'wait_time':
            if pair_feats.size(-1) <= 7:
                return zero_signal
            try:
                metric_tensor = pair_feats[..., 7]
            except Exception:
                return zero_signal
        elif heuristic in ('resource_delay', 'resource_policy', 'resource'):
            metric_tensor = getattr(state, 'expected_resource_delay', None)
            if metric_tensor is None:
                if pair_feats.size(-1) <= 3:
                    return zero_signal
                metric_tensor = pair_feats[..., 3]
        else:
            return zero_signal

        try:
            metric_flat = metric_tensor.reshape(metric_tensor.size(0), -1)
        except Exception:
            return zero_signal

        if metric_flat.size(0) != batch_size:
            return zero_signal

        if action_mask is None:
            mask_float = torch.ones_like(metric_flat, dtype=metric_flat.dtype, device=metric_flat.device)
        else:
            mask_float = action_mask.to(metric_flat.device)
            if mask_float.dim() != 2:
                mask_float = mask_float.view(batch_size, -1)
            mask_float = mask_float.to(metric_flat.dtype)

        large_penalty = torch.full_like(metric_flat, 1e9)
        masked_wait = torch.where(mask_float > 0.5, metric_flat, large_penalty)

        heuristic_best = torch.argmin(masked_wait, dim=-1)

        gather_indices_sel = action_selected.view(-1, 1)
        gather_indices_best = heuristic_best.view(-1, 1)
        if gather_indices_sel.dtype != torch.long:
            gather_indices_sel = gather_indices_sel.long()
        if gather_indices_best.dtype != torch.long:
            gather_indices_best = gather_indices_best.long()

        selected_wait = metric_flat.gather(1, gather_indices_sel).squeeze(1)
        optimal_wait = metric_flat.gather(1, gather_indices_best).squeeze(1)
        cf_signal = -(selected_wait - optimal_wait)

        feasible_selected = mask_float.gather(1, gather_indices_sel).squeeze(1)
        cf_signal = torch.where(feasible_selected > 0.5, cf_signal, torch.zeros_like(cf_signal))

        if log_debug:
            sample_sz = min(3, batch_size)
            idx = slice(0, sample_sz)
            try:
                tqdm.write(
                    f"[JM CF Debug] heuristic={heuristic} selected={action_selected[idx].tolist()} "
                    f"best={heuristic_best[idx].tolist()} metric_sel={selected_wait[idx].detach().cpu().tolist()} "
                    f"metric_best={optimal_wait[idx].detach().cpu().tolist()} cf={cf_signal[idx].detach().cpu().tolist()}"
                )
            except Exception:
                pass

        clip_val = float(getattr(self, 'jm_cf_clip', 0.0))
        if clip_val > 0.0 and math.isfinite(clip_val):
            cf_signal = torch.clamp(cf_signal, -clip_val, clip_val)

        return cf_signal.to(torch.float32)

    def _collect_bc_candidates(self, state, actions_np) -> list[tuple[int, np.ndarray]]:
        samples = []
        env_size = getattr(self.env, 'number_of_envs', actions_np.shape[0])
        candidate_np = state.candidate_tensor.cpu().numpy()
        chosen_job = actions_np // self.n_m
        chosen_mch = actions_np % self.n_m

        for env_idx in range(env_size):
            job_idx = int(chosen_job[env_idx])
            mch_idx = int(chosen_mch[env_idx])
            op_idx = int(candidate_np[env_idx, job_idx])

            requires = False
            if getattr(self.env, 'task_requires_resource', None) is not None:
                requires = bool(self.env.task_requires_resource[env_idx, op_idx])
            if not requires:
                continue

            domains = getattr(self.env, 'resource_domains', None)
            if domains is not None and not domains[env_idx, op_idx].any():
                continue

            obs_vec = self._build_resource_observation(self.env, env_idx, job_idx, mch_idx)
            samples.append((env_idx, obs_vec))

        return samples

    def _train_resource_agent_bc(self):
        # Allow disabling BC explicitly via config
        if (not self.use_resource_agent) or (self.resource_bc_epochs <= 0):
            # Clear any accumulated samples to avoid memory growth
            self.resource_bc_data.clear()
            return
        if not self.resource_bc_data:
            return

        device = self.resource_ppo.device
        obs = torch.as_tensor(np.stack([item[0] for item in self.resource_bc_data]),
                              dtype=torch.float32, device=device)
        targets = torch.as_tensor([item[1] for item in self.resource_bc_data],
                                  dtype=torch.long, device=device)

        dataset_size = obs.size(0)
        batch_size = min(self.resource_bc_batch_size, dataset_size)

        self.resource_ppo.policy.train()
        for epoch in range(self.resource_bc_epochs):
            perm = torch.randperm(dataset_size, device=device)
            for start in range(0, dataset_size, batch_size):
                idx = perm[start:start + batch_size]
                logits, _ = self.resource_ppo.policy.forward(obs[idx])
                loss = F.cross_entropy(logits, targets[idx])

                self.resource_ppo.optimizer.zero_grad()
                loss.backward()
                self.resource_ppo.optimizer.step()

        self.resource_ppo.policy_old.load_state_dict(self.resource_ppo.policy.state_dict())
        self.resource_ppo.policy.eval()
        self.resource_ppo.policy_old.eval()
        self.resource_bc_trained = True
        tqdm.write(f"[Resource BC] Pretrained on {dataset_size} samples.")
        self.resource_bc_data.clear()

    def train(self):
        """
            train the model following the config
        """
        setup_seed(self.seed_train)
        self.log = []
        self.validation_log = []
        self.record = float('inf')

        # print the setting
        print("-" * 25 + "Training Setting" + "-" * 25)
        print(f"source : {self.data_source}")
        print(f"model name :{self.model_name}")
        print(f"vali data :{self.vali_data_path}")
        print("\n")

        # Debug: print key training knobs to verify overrides take effect
        try:
            print("Key Knobs →",
                  f"hierarchical_mode={getattr(self.config, 'hierarchical_mode', None)}",
                  f"enable_resource_decision={getattr(self.config, 'enable_resource_decision', None)}",
                  f"use_central_critic={getattr(self.config, 'use_central_critic', False)}",
                  f"central_critic_log_every={getattr(self.config, 'central_critic_log_every', 'n/a')}")
            print("Resource Knobs →",
                  f"resource_gamma={getattr(self.config, 'resource_gamma', 'n/a')}",
                  f"resource_gae_lambda={getattr(self.config, 'resource_gae_lambda', 'n/a')}",
                  f"resource_reward_coef={getattr(self.config, 'resource_reward_coef', 'n/a')}",
                  f"resource_adv_mix_coef={getattr(self.config, 'resource_adv_mix_coef', 'n/a')}",
                  f"resource_extra_global_feats={getattr(self.config, 'resource_extra_global_feats', 0)}")
            print("PPO Knobs →",
                  f"lr={getattr(self.config, 'lr', 'n/a')}",
                  f"resource_agent_lr={getattr(self.config, 'resource_agent_lr', 'n/a')}",
                  f"k_epochs={getattr(self.config, 'k_epochs', 'n/a')}",
                  f"minibatch_size={getattr(self.config, 'minibatch_size', 'n/a')}",
                  f"gamma={getattr(self.config, 'gamma', 'n/a')}",
                  f"entloss_coef={getattr(self.config, 'entloss_coef', 'n/a')}",
                  f"entropy_decay_enable={getattr(self.config, 'entropy_decay_enable', 'n/a')}",
                  f"entropy_decay_target={getattr(self.config, 'entropy_decay_target', 'n/a')}",
                  f"entropy_decay_steps={getattr(self.config, 'entropy_decay_steps', 'n/a')}")
        except Exception:
            pass

        self.train_st = time.time()

        for i_update in tqdm(range(self.max_updates), file=sys.stdout, desc="progress", colour='blue'):
            ep_st = time.time()

            # Entropy decay schedule (optional)
            try:
                if bool(getattr(self.config, 'entropy_decay_enable', False)):
                    target = float(getattr(self.config, 'entropy_decay_target', self._ent_coef_start))
                    steps = int(max(1, getattr(self.config, 'entropy_decay_steps', 1)))
                    ratio = min(1.0, float(i_update + 1) / float(steps))
                    new_coef = self._ent_coef_start + ratio * (target - self._ent_coef_start)
                    # apply to main PPO only; resource agent can keep its own schedule if desired
                    self.ppo.entloss_coef = float(new_coef)
            except Exception:
                pass

            # Surrogate tau schedule (optional)
            try:
                if bool(getattr(self.config, 'surrogate_enable', False)):
                    tau_s = float(getattr(self.config, 'surrogate_tau_start', 2.0))
                    tau_e = float(getattr(self.config, 'surrogate_tau_end', 0.2))
                    steps = int(max(1, getattr(self.config, 'surrogate_tau_steps', 600)))
                    ratio = min(1.0, float(i_update + 1) / float(steps))
                    new_tau = tau_s + ratio * (tau_e - tau_s)
                    if hasattr(self.ppo, 'set_surrogate_tau'):
                        self.ppo.set_surrogate_tau(new_tau)
            except Exception:
                pass

            # resampling the training data
            if i_update % self.reset_env_timestep == 0:
                dataset_job_length, dataset_op_pt = self.sample_training_instances()
                res_info, job_info = build_dynamic_resource_payload(
                    dataset_job_length, dataset_op_pt, self.config,
                    seed=getattr(self.config, 'seed_train', 0) + i_update)
                state = _set_env_initial_data(self.env, dataset_job_length, dataset_op_pt,
                                               resource_info=res_info,
                                               job_move_info=job_info)
            else:
                state = self.env.reset()

            ep_rewards = - deepcopy(self.env.init_quality)

            while True:

                # state store
                self._inject_expected_resource_delay(state, self.env)
                self.memory.push(state)
                with torch.no_grad():
                    pi_envs, vals_envs = self.ppo.policy_old(
                        fea_j=state.fea_j_tensor,
                        op_mask=state.op_mask_tensor,
                        candidate=state.candidate_tensor,
                        fea_m=state.fea_m_tensor,
                        mch_mask=state.mch_mask_tensor,
                        comp_idx=state.comp_idx_tensor,
                        dynamic_pair_mask=state.dynamic_pair_mask_tensor,
                        fea_pairs=state.fea_pairs_tensor,
                    )

                # Action selection policy during training rollouts
                act_mode = getattr(self.config, 'train_action_policy', 'sample').lower()
                action_mask = getattr(state, 'action_mask_tensor', None)
                if act_mode == 'greedy':
                    action_envs = greedy_select_action(pi_envs)
                    action_logprob_envs, _ = eval_actions(pi_envs, action_envs)
                elif act_mode == 'mixed':
                    # epsilon-greedy over feasible actions: with prob eps, sample; else greedy
                    eps_s = float(getattr(self.config, 'eps_start', 1.0))
                    eps_e = float(getattr(self.config, 'eps_end', 0.05))
                    eps_T = int(max(1, getattr(self.config, 'eps_steps', 300)))
                    ratio = min(1.0, float(i_update + 1) / float(eps_T))
                    eps = eps_s + ratio * (eps_e - eps_s)
                    greedy_actions = greedy_select_action(pi_envs)
                    greedy_logprob, _ = eval_actions(pi_envs, greedy_actions)
                    sample_actions, sample_logprob = sample_action(pi_envs, mask=action_mask)
                    B = greedy_actions.size(0)
                    sel = (torch.rand(B, device=pi_envs.device) < eps)
                    action_envs = torch.where(sel, sample_actions, greedy_actions)
                    action_logprob_envs = torch.where(sel, sample_logprob, greedy_logprob)
                elif act_mode == 'mixed_idle':
                    # epsilon-mix between sampling and an idle-aware greedy tiebreaker
                    eps_s = float(getattr(self.config, 'eps_start', 1.0))
                    eps_e = float(getattr(self.config, 'eps_end', 0.05))
                    eps_T = int(max(1, getattr(self.config, 'eps_steps', 300)))
                    ratio = min(1.0, float(i_update + 1) / float(eps_T))
                    eps = eps_s + ratio * (eps_e - eps_s)

                    # Heuristic exploitation: among feasible (optionally top-K by pi), pick argmin pair_wait_time
                    B, A = pi_envs.size(0), pi_envs.size(1)
                    # fea_pairs: [B, J, M, dim]; pair_wait_time at base idx 7
                    fp = state.fea_pairs_tensor
                    try:
                        pair_wait = fp[..., 7]  # [B, J, M]
                        J, M = pair_wait.size(1), pair_wait.size(2)
                        pair_wait = pair_wait.reshape(B, J * M)
                    except Exception:
                        # Fallback to greedy if unexpected feature shape
                        pair_wait = None

                    if pair_wait is not None:
                        mask_float = action_mask if action_mask is not None else None
                        if mask_float is None:
                            mask_float = torch.ones_like(pi_envs)
                        # Mask infeasible with large cost
                        large = torch.tensor(1e9, dtype=pair_wait.dtype, device=pair_wait.device)
                        masked_wait = torch.where(mask_float > 0.5, pair_wait, large)

                        topk = int(getattr(self.config, 'idle_tiebreak_topk', 0))
                        if topk is not None and topk > 0 and topk < A:
                            vals, idxs = torch.topk(pi_envs, k=topk, dim=-1)
                            # Build a mask for top-K indices
                            topk_mask = torch.zeros_like(pi_envs)
                            topk_mask.scatter_(1, idxs, 1.0)
                            masked_wait = torch.where(topk_mask > 0.5, masked_wait, large)

                        idle_actions = torch.argmin(masked_wait, dim=-1)
                        idle_logprob, _ = eval_actions(pi_envs, idle_actions)
                    else:
                        idle_actions = greedy_select_action(pi_envs)
                        idle_logprob, _ = eval_actions(pi_envs, idle_actions)

                    sample_actions, sample_logprob = sample_action(pi_envs, mask=action_mask)
                    sel = (torch.rand(B, device=pi_envs.device) < eps)
                    action_envs = torch.where(sel, sample_actions, idle_actions)
                    action_logprob_envs = torch.where(sel, sample_logprob, idle_logprob)
                else:  # sample
                    action_envs, action_logprob_envs = sample_action(pi_envs, mask=action_mask)
                actions_np = action_envs.cpu().numpy()

                cf_signal = None
                if self.jm_cf_enable:
                    try:
                        log_debug = ((i_update + 1) % 30 == 0)
                        cf_signal = self._compute_jm_counterfactual(
                            state,
                            action_envs,
                            action_mask,
                            log_debug=log_debug,
                        )
                    except Exception as exc:
                        tqdm.write(f'[JM CF] Failed to compute counterfactual signal: {exc}')
                        cf_signal = torch.zeros(action_envs.size(0), dtype=torch.float32, device=action_envs.device)

                bc_candidates = []
                if self.use_resource_agent and not self._resource_control_active(i_update):
                    bc_candidates = self._collect_bc_candidates(state, actions_np)

                pending_resource = []
                if self._resource_control_active(i_update):
                    env_size = getattr(self.env, 'number_of_envs', self.num_envs)
                    resource_assignments = np.full(env_size, -1, dtype=int)
                    candidate_np = state.candidate_tensor.cpu().numpy()
                    chosen_job = actions_np // self.n_m
                    chosen_mch = actions_np % self.n_m
                    # For TD(0): keep last transition handle per env to fill next_obs when available
                    if not hasattr(self, '_last_res_tr'):
                        self._last_res_tr = {}

                    for env_idx in range(env_size):
                        job_idx = int(chosen_job[env_idx])
                        mch_idx = int(chosen_mch[env_idx])
                        op_idx = int(candidate_np[env_idx, job_idx])

                        requires = False
                        if (self.env.enable_dynamic_resource and self.num_resources > 0 and
                                self.env.resource_domains is not None):
                            requires = bool(self.env.task_requires_resource[env_idx, op_idx])

                        if not requires or not self.env.resource_domains[env_idx, op_idx].any():
                            continue

                        obs_vec = self._build_resource_observation(self.env, env_idx, job_idx, mch_idx)
                        # Build action mask: 1 for feasible resources, 0 for infeasible
                        res_mask = self.env.resource_domains[env_idx, op_idx].astype(np.float32)
                        act_res, log_prob_res, val_res = self.resource_ppo.act(obs_vec, mask=res_mask)
                        # TD(0): if previous transition for this env exists, set its next_obs/next_mask
                        prev_tr = self._last_res_tr.get(env_idx)
                        if prev_tr is not None:
                            try:
                                prev_tr.next_obs = torch.as_tensor(obs_vec, dtype=torch.float32, device=self.resource_ppo.device)
                                prev_tr.next_mask = torch.as_tensor(res_mask, dtype=torch.float32, device=self.resource_ppo.device)
                            except Exception:
                                pass
                        action_int = int(act_res.item())
                        resource_assignments[env_idx] = action_int
                        # --------- Precompute counterfactual terms (pre-step snapshot) ---------
                        move_base = float(getattr(self.env, 'resource_move_base_true', 0.0))
                        move_linear = float(getattr(self.env, 'resource_move_linear_true', 0.0))
                        denom = float(getattr(self.env, 'pt_upper_bound', 1.0) - getattr(self.env, 'pt_lower_bound', 0.0) + 1e-8)
                        true_free = getattr(self.env, 'true_resource_free_time')
                        positions = getattr(self.env, 'resource_positions')
                        feasible_ids = np.where(res_mask > 0.5)[0]
                        arrivals = []
                        for r in feasible_ids:
                            move_true_r = move_base + move_linear * abs(int(positions[env_idx, r]) - mch_idx)
                            arrivals.append(float(true_free[env_idx, r]) + move_true_r)
                        best_arrival = min(arrivals) if arrivals else 0.0
                        sel_r = int(action_int)
                        sel_arrival = float(true_free[env_idx, sel_r]) + (move_base + move_linear * abs(int(positions[env_idx, sel_r]) - mch_idx))
                        delta_arrival = max(0.0, sel_arrival - best_arrival)
                        delta_arrival_norm = delta_arrival / denom

                        job_ready_true = float(self.env.true_candidate_free_time[env_idx, job_idx])
                        machine_ready_true = float(self.env.true_mch_free_time[env_idx, mch_idx])
                        base_ready_true = max(job_ready_true, machine_ready_true)
                        wait_sel = max(0.0, sel_arrival - base_ready_true)
                        wait_best = max(0.0, best_arrival - base_ready_true)
                        delta_wait_norm = max(0.0, wait_sel - wait_best) / denom

                        pt_true = float(self.env.true_op_pt[env_idx, op_idx, mch_idx])
                        end_sel = max(job_ready_true, machine_ready_true, sel_arrival) + pt_true
                        end_best = max(job_ready_true, machine_ready_true, best_arrival) + pt_true
                        delta_ms_norm = max(0.0, end_sel - end_best) / denom

                        w1 = float(getattr(self.config, 'resource_cf_w1', 1.0))
                        w2 = float(getattr(self.config, 'resource_cf_w2', 1.0))
                        w3 = float(getattr(self.config, 'resource_cf_w3', 1.0))
                        cf_adv = -(w1 * delta_arrival_norm + w2 * delta_wait_norm + w3 * delta_ms_norm)

                        pending_resource.append((env_idx, obs_vec, action_int, log_prob_res, val_res,
                                                 res_mask, job_idx, mch_idx, op_idx,
                                                 delta_arrival_norm, delta_wait_norm, delta_ms_norm, cf_adv))

                    if pending_resource:
                        self.env.set_external_resource_assignment(resource_assignments)

                # state transition
                state, reward_np, done = self.env.step(actions=actions_np)
                ep_rewards += reward_np

                # ============================================================================
                # TEMPORAL CREDIT ASSIGNMENT: Use separated rewards for JM and Resource agents
                # ============================================================================
                # Get separated rewards from environment (fallback to original reward if not available)
                jm_rewards_np = getattr(self.env, 'last_jm_rewards', reward_np)
                res_rewards_np = getattr(self.env, 'last_res_rewards', np.zeros_like(reward_np))

                # JM agent uses its own reward signal
                reward = torch.from_numpy(jm_rewards_np).to(device)

                if pending_resource:
                    for (env_idx, obs_vec, action_int, log_prob_res, val_res,
                         res_mask, job_idx, mch_idx, op_idx,
                         delta_arrival_norm, delta_wait_norm, delta_ms_norm, cf_adv) in pending_resource:
                        # Resource agent uses its own separated reward signal from environment
                        # (negative resource delay, already normalized in environment)
                        res_reward = float(res_rewards_np[env_idx])

                        tr = self.resource_memory.push(
                            obs_vec,
                            action_int,
                            res_reward,
                            bool(done[env_idx]),
                            log_prob_res,
                            val_res,
                            res_mask,
                            cf_adv,
                        )
                        # Remember handle for TD(0) next fill-in
                        self._last_res_tr[env_idx] = tr

                if bc_candidates:
                    actual_res = getattr(self.env, 'last_selected_resources', None)
                    if actual_res is not None:
                        for env_idx, obs_vec in bc_candidates:
                            res_id = int(actual_res[env_idx])
                            if res_id >= 0:
                                self.resource_bc_data.append((obs_vec, res_id))
                                if len(self.resource_bc_data) > self.resource_bc_max_samples:
                                    self.resource_bc_data.pop(0)

                # collect the transition
                self.memory.done_seq.append(torch.from_numpy(done).to(device))
                self.memory.reward_seq.append(reward)
                self.memory.action_seq.append(action_envs)
                self.memory.log_probs.append(action_logprob_envs)
                self.memory.val_seq.append(vals_envs.squeeze(1))

                if self.jm_cf_enable and cf_signal is not None:
                    self.memory.cf_seq.append(cf_signal.detach())

                if done.all():
                    # Clear last handles at episode end
                    if hasattr(self, '_last_res_tr'):
                        self._last_res_tr.clear()
                    break

            loss, v_loss = self.ppo.update(self.memory)
            self.memory.clear_memory()

            if self.use_resource_agent:
                res_loss, res_v_loss = self.resource_ppo.update(self.resource_memory)
            else:
                res_loss = res_v_loss = 0.0

            if (self.use_resource_agent and not self.resource_bc_trained and self.resource_bc_data and
                    self._resource_control_active(i_update + 1)):
                self._train_resource_agent_bc()

            mean_rewards_all_env = np.mean(ep_rewards)
            mean_makespan_all_env = np.mean(self.env.current_makespan)

            # save the mean rewards of all instances in current training data
            self.log.append([i_update, mean_rewards_all_env])

            # validate the trained model
            if (i_update + 1) % self.validate_timestep == 0:
                if self.data_source == "SD1":
                    vali_result = self.validate_envs_with_various_op_nums().mean()
                else:
                    vali_result = self.validate_envs_with_same_op_nums().mean()

                if vali_result < self.record:
                    self.save_model()
                    self.record = vali_result

                self.validation_log.append(vali_result)
                self.save_validation_log()
                tqdm.write(f'The validation quality is: {vali_result} (best : {self.record})')
                # Print diagnostics if available
                diag = getattr(self, 'last_vali_diag', None)
                if isinstance(diag, dict) and diag:
                    rd = diag.get('res_delay_ratio', 0.0)
                    md = diag.get('mch_wait_ratio', 0.0)
                    rtot = diag.get('res_delay_total', 0.0)
                    mtot = diag.get('mch_wait_total', 0.0)
                    tqdm.write(f"Validation diagnostics → res_delay_ratio: {rd:.3f}, mch_wait_ratio: {md:.3f}, totals (norm): res={rtot:.2f}, mch={mtot:.2f}")

            ep_et = time.time()
            
            # print the reward, makespan, loss and training time of the current episode
            tqdm.write(
                'Episode {}\t reward: {:.2f}\t makespan: {:.2f}\t Mean_loss: {:.8f},  training time: {:.2f}'.format(
                    i_update + 1, mean_rewards_all_env, mean_makespan_all_env, loss, ep_et - ep_st))

        self.train_et = time.time()

        # log results
        self.save_training_log()

    def save_training_log(self):
        """
            save reward data & validation makespan data (during training) and the entire training time
        """
        file_writing_obj = open(f'./train_log/{self.data_source}/' + 'reward_' + self.model_name + '.txt', 'w')
        file_writing_obj.write(str(self.log))

        file_writing_obj1 = open(f'./train_log/{self.data_source}/' + 'valiquality_' + self.model_name + '.txt', 'w')
        file_writing_obj1.write(str(self.validation_log))

        file_writing_obj3 = open(f'./train_time.txt', 'a')
        file_writing_obj3.write(
            f'model path: ./DANIEL_FJSP/trained_network/{self.data_source}/{self.model_name}\t\ttraining time: '
            f'{round((self.train_et - self.train_st), 2)}\t\t local time: {str_time}\n')

    def save_validation_log(self):
        """
            save the results of validation
        """
        file_writing_obj1 = open(f'./train_log/{self.data_source}/' + 'valiquality_' + self.model_name + '.txt', 'w')
        file_writing_obj1.write(str(self.validation_log))

    def sample_training_instances(self):
        """
            sample training instances following the config, 
            the sampling process of SD1 data is imported from "songwenas12/fjsp-drl" 
        :return: new training instances
        """
        prepare_JobLength = [random.randint(self.op_per_job_min, self.op_per_job_max) for _ in range(self.n_j)]
        dataset_JobLength = []
        dataset_OpPT = []
        for i in range(self.num_envs):
            if self.data_source == 'SD1':
                case = CaseGenerator(self.n_j, self.n_m, self.op_per_job_min, self.op_per_job_max,
                                     nums_ope=prepare_JobLength, path='./test', flag_doc=False)
                JobLength, OpPT, _ = case.get_case(i)

            else:
                JobLength, OpPT, _ = SD2_instance_generator(config=self.config)
            dataset_JobLength.append(JobLength)
            dataset_OpPT.append(OpPT)

        return dataset_JobLength, dataset_OpPT

    def validate_envs_with_same_op_nums(self):
        """
            validate the policy using the greedy strategy
            where the validation instances have the same number of operations
        :return: the makespan of the validation set
        """
        self.ppo.policy.eval()
        state = self.vali_env.reset()
        res_delay_sum = 0.0
        mch_wait_sum = 0.0

        while True:

            self._inject_expected_resource_delay(state, self.vali_env)
            with torch.no_grad():
                pi, _ = self.ppo.policy(fea_j=state.fea_j_tensor,
                                        op_mask=state.op_mask_tensor,
                                        candidate=state.candidate_tensor,
                                        fea_m=state.fea_m_tensor,
                                        mch_mask=state.mch_mask_tensor,
                                        comp_idx=state.comp_idx_tensor,
                                        dynamic_pair_mask=state.dynamic_pair_mask_tensor,
                                        fea_pairs=state.fea_pairs_tensor)

            action = greedy_select_action(pi)
            actions_np = action.cpu().numpy()

            if self.use_resource_agent and getattr(self.vali_env, 'num_resources', 0) > 0:
                env_size = getattr(self.vali_env, 'number_of_envs', actions_np.shape[0])
                resource_assignments = np.full(env_size, -1, dtype=int)
                assignments_applied = False
                candidate_np = state.candidate_tensor.cpu().numpy()
                chosen_job = actions_np // self.n_m
                chosen_mch = actions_np % self.n_m

                for env_idx in range(env_size):
                    job_idx = int(chosen_job[env_idx])
                    mch_idx = int(chosen_mch[env_idx])
                    op_idx = int(candidate_np[env_idx, job_idx])

                    requires = False
                    if getattr(self.vali_env, 'task_requires_resource', None) is not None:
                        requires = bool(self.vali_env.task_requires_resource[env_idx, op_idx])
                    if not requires:
                        continue

                    domains = getattr(self.vali_env, 'resource_domains', None)
                    if domains is not None and not domains[env_idx, op_idx].any():
                        continue

                    obs_vec = self._build_resource_observation(self.vali_env, env_idx, job_idx, mch_idx)
                    res_mask = self.vali_env.resource_domains[env_idx, op_idx].astype(np.float32)
                    action_int = self.resource_ppo.greedy_act(obs_vec, mask=res_mask)
                    resource_assignments[env_idx] = action_int
                    assignments_applied = True

                if assignments_applied:
                    self.vali_env.set_external_resource_assignment(resource_assignments)

            state, _, done = self.vali_env.step(actions_np)
            try:
                if hasattr(self.vali_env, 'last_res_delay_norm') and self.vali_env.last_res_delay_norm is not None:
                    res_delay_sum += float(np.sum(self.vali_env.last_res_delay_norm))
            except Exception:
                pass
            try:
                if hasattr(self.vali_env, 'mch_waiting_time') and self.vali_env.mch_waiting_time is not None:
                    # Only accumulate waiting for envs that still have any feasible pairs to schedule.
                    feas_env = None
                    try:
                        feas_env = np.any(~self.vali_env.dynamic_pair_mask, axis=(1, 2))
                    except Exception:
                        pass
                    wait_mat = self.vali_env.mch_waiting_time
                    wait_mat = np.where(np.isfinite(wait_mat), wait_mat, 0.0)
                    if feas_env is not None:
                        wait_mat = wait_mat * feas_env[:, np.newaxis]
                    mch_wait_sum += float(np.sum(np.clip(wait_mat, a_min=0.0, a_max=None)))
            except Exception:
                pass

            if done.all():
                break

        self.ppo.policy.train()
        denom = max(1e-8, res_delay_sum + mch_wait_sum)
        self.last_vali_diag = {
            'res_delay_total': float(res_delay_sum),
            'mch_wait_total': float(mch_wait_sum),
            'res_delay_ratio': float(res_delay_sum / denom),
            'mch_wait_ratio': float(mch_wait_sum / denom),
        }
        return self.vali_env.current_makespan

    def validate_envs_with_various_op_nums(self):
        """
            validate the policy using the greedy strategy
            where the validation instances have various number of operations
        :return: the makespan of the validation set
        """
        self.ppo.policy.eval()
        state = self.vali_env.reset()
        res_delay_sum = 0.0
        mch_wait_sum = 0.0

        while True:

            self._inject_expected_resource_delay(state, self.vali_env)
            with torch.no_grad():
                batch_idx = ~torch.from_numpy(self.vali_env.done_flag)
                pi, _ = self.ppo.policy(fea_j=state.fea_j_tensor[batch_idx],  # [sz_b, N, 8]
                                        op_mask=state.op_mask_tensor[batch_idx],
                                        candidate=state.candidate_tensor[batch_idx],  # [sz_b, J]
                                        fea_m=state.fea_m_tensor[batch_idx],  # [sz_b, M, 6]
                                        mch_mask=state.mch_mask_tensor[batch_idx],  # [sz_b, M, M]
                                        comp_idx=state.comp_idx_tensor[batch_idx],  # [sz_b, M, M, J]
                                        dynamic_pair_mask=state.dynamic_pair_mask_tensor[batch_idx],  # [sz_b, J, M]
                                        fea_pairs=state.fea_pairs_tensor[batch_idx])  # [sz_b, J, M]

            action = greedy_select_action(pi)
            actions_np = action.cpu().numpy()

            if self.use_resource_agent and getattr(self.vali_env, 'num_resources', 0) > 0:
                env_size = getattr(self.vali_env, 'number_of_envs', actions_np.shape[0])
                resource_assignments = np.full(env_size, -1, dtype=int)
                assignments_applied = False
                candidate_np = state.candidate_tensor.cpu().numpy()
                chosen_job = actions_np // self.n_m
                chosen_mch = actions_np % self.n_m

                for env_idx in range(env_size):
                    job_idx = int(chosen_job[env_idx])
                    mch_idx = int(chosen_mch[env_idx])
                    op_idx = int(candidate_np[env_idx, job_idx])

                    requires = False
                    if getattr(self.vali_env, 'task_requires_resource', None) is not None:
                        requires = bool(self.vali_env.task_requires_resource[env_idx, op_idx])
                    if not requires:
                        continue

                    domains = getattr(self.vali_env, 'resource_domains', None)
                    if domains is not None and not domains[env_idx, op_idx].any():
                        continue

                    obs_vec = self._build_resource_observation(self.vali_env, env_idx, job_idx, mch_idx)
                    res_mask = self.vali_env.resource_domains[env_idx, op_idx].astype(np.float32)
                    action_int = self.resource_ppo.greedy_act(obs_vec, mask=res_mask)
                    resource_assignments[env_idx] = action_int
                    assignments_applied = True

                if assignments_applied:
                    self.vali_env.set_external_resource_assignment(resource_assignments)

            state, _, done = self.vali_env.step(actions_np)
            try:
                if hasattr(self.vali_env, 'last_res_delay_norm') and self.vali_env.last_res_delay_norm is not None:
                    res_delay_sum += float(np.sum(self.vali_env.last_res_delay_norm))
            except Exception:
                pass
            try:
                if hasattr(self.vali_env, 'mch_waiting_time') and self.vali_env.mch_waiting_time is not None:
                    feas_env = None
                    try:
                        feas_env = np.any(~self.vali_env.dynamic_pair_mask, axis=(1, 2))
                    except Exception:
                        pass
                    wait_mat = self.vali_env.mch_waiting_time
                    wait_mat = np.where(np.isfinite(wait_mat), wait_mat, 0.0)
                    if feas_env is not None:
                        wait_mat = wait_mat * feas_env[:, np.newaxis]
                    mch_wait_sum += float(np.sum(np.clip(wait_mat, a_min=0.0, a_max=None)))
            except Exception:
                pass

            if done.all():
                break

        self.ppo.policy.train()
        denom = max(1e-8, res_delay_sum + mch_wait_sum)
        self.last_vali_diag = {
            'res_delay_total': float(res_delay_sum),
            'mch_wait_total': float(mch_wait_sum),
            'res_delay_ratio': float(res_delay_sum / denom),
            'mch_wait_ratio': float(mch_wait_sum / denom),
        }
        return self.vali_env.current_makespan

    def save_model(self):
        """
            save the model
        """
        base_dir = Path('./trained_network') / self.data_source
        bundle_dir = base_dir / self.model_name

        # Ensure directories exist before writing.
        base_dir.mkdir(parents=True, exist_ok=True)
        bundle_dir.mkdir(parents=True, exist_ok=True)

        policy_state = self.ppo.policy.state_dict()
        # Store canonical copy inside the bundle as well as legacy flat path for backwards compatibility.
        torch.save(policy_state, bundle_dir / 'policy.pth')
        torch.save(policy_state, base_dir / f'{self.model_name}.pth')

        if self.use_resource_agent and self.resource_ppo is not None:
            resource_state = self.resource_ppo.policy.state_dict()
            torch.save(resource_state, bundle_dir / 'resource_policy.pth')
            torch.save(resource_state, base_dir / f'{self.model_name}_resource.pth')

        self._write_run_metadata(bundle_dir)

    def load_model(self):
        """
            load the trained model
        """
        model_path = f'./trained_network/{self.data_source}/{self.model_name}.pth'
        self.ppo.policy.load_state_dict(torch.load(model_path, map_location='cuda'))
        if self.use_resource_agent and self.resource_ppo is not None:
            resource_path = f'./trained_network/{self.data_source}/{self.model_name}_resource.pth'
            if os.path.exists(resource_path):
                self.resource_ppo.policy.load_state_dict(torch.load(resource_path, map_location='cuda'))
                self.resource_ppo.policy_old.load_state_dict(self.resource_ppo.policy.state_dict())


def main():
    trainer = Trainer(configs)
    trainer.train()


if __name__ == '__main__':
    main()
