import copy
from typing import Any, Dict, Optional

import numpy as np

from fjsp_env_same_op_nums import FJSPEnvForSameOpNums


class FJSPEnvWithDynamicResource(FJSPEnvForSameOpNums):
    """Flexible job-shop environment with optional dynamic resources (jm_auto_res mode).

    This environment extends :class:`FJSPEnvForSameOpNums` with job-movement and
    dynamic-resource constraints. It keeps the original action interface by
    automatically assigning resources whenever required. Only the
    ``jm_auto_res`` action mode is implemented at this stage.
    """

    def __init__(self, n_j: int, n_m: int, config: Optional[Dict[str, Any]] = None):
        super().__init__(n_j=n_j, n_m=n_m)
        cfg = config or {}
        self.action_mode: str = cfg.get('action_mode', 'jm')
        self.enable_dynamic_resource: bool = cfg.get('enable_dynamic_resource', False)
        self.enable_job_movement: bool = cfg.get('enable_job_movement', False)
        # split-credit (optional)
        self.split_credit: bool = bool(cfg.get('split_credit', False))
        self.split_res_delay_coef: float = float(cfg.get('split_res_delay_coef', 1.0))
        self.use_external_resource_decision: bool = cfg.get('enable_resource_decision', False)
        self.resource_action_penalty: float = float(cfg.get('resource_action_penalty', 0.0))
        self.disable_res_min_arrival_in_pairs: bool = bool(cfg.get('disable_res_min_arrival_in_pairs', False))
        # Strict env mode: invalid (job,machine) action raises; if False, project to nearest feasible machine
        self.env_strict_mode: bool = bool(cfg.get('env_strict_mode', True))

        self.resource_move_base_true: float = cfg.get('resource_move_base', 0.0)
        self.resource_move_linear_true: float = cfg.get('resource_move_linear', 0.0)
        self.job_move_base_true: float = cfg.get('job_move_base', 0.0)
        self.job_move_linear_true: float = cfg.get('job_move_linear', 0.0)

        self.reward_mode: str = cfg.get('reward_mode', 'dense_lb')
        self.reward_step_penalty: float = float(cfg.get('reward_step_penalty', 0.01))
        self.reward_finish_bonus: float = float(cfg.get('reward_finish_bonus', 1.0))
        self.reward_scale: float = float(cfg.get('reward_scale', 1.0))

        self.num_resources: int = cfg.get('num_dynamic_resources', 0)
        init_positions = cfg.get('resource_init_positions', [])
        self.initial_resource_positions = None
        if self.num_resources > 0 and init_positions:
            init_arr = np.array(init_positions, dtype=int)
            if init_arr.ndim == 1:
                self.initial_resource_positions = init_arr[None, :]
            else:
                self.initial_resource_positions = init_arr
        self.task_requires_resource = None
        self.resource_domains = None

        self.resource_positions = np.zeros((1, 0), dtype=int)
        self.resource_free_time = np.zeros((1, 0), dtype=np.float32)
        self.true_resource_free_time = np.zeros((1, 0), dtype=np.float32)
        self.job_last_machine = None
        self.last_selected_resources = None
        self.external_resource_assignment = None

        # Keep a shallow copy of the base config to use defaults later.
        self._base_config = copy.deepcopy(cfg)

    # ------------------------------------------------------------------
    # Initialisation helpers
    # ------------------------------------------------------------------
    def set_initial_data(self, job_length_list, op_pt_list,
                         resource_info: Optional[Dict[str, Any]] = None,
                         job_move_info: Optional[Dict[str, Any]] = None):
        resource_info = resource_info or {}
        job_move_info = job_move_info or {}

        envs = len(job_length_list)
        num_ops = op_pt_list[0].shape[0]

        # Dynamic resource switches
        self.enable_dynamic_resource = resource_info.get(
            'enable_dynamic_resource',
            self._base_config.get('enable_dynamic_resource', self.enable_dynamic_resource)
        )
        self.enable_job_movement = job_move_info.get(
            'enable_job_movement',
            self._base_config.get('enable_job_movement', self.enable_job_movement)
        )

        # Resource counts and static metadata
        self.num_resources = resource_info.get(
            'num_dynamic_resources',
            resource_info.get('num_resources', self._base_config.get('num_dynamic_resources', self.num_resources))
        )

        init_pos = resource_info.get('resource_init_positions',
                                     self._base_config.get('resource_init_positions'))
        if init_pos is not None and len(init_pos) > 0:
            init_arr = np.array(init_pos, dtype=int)
            if init_arr.ndim == 1:
                if self.num_resources == 0:
                    self.num_resources = init_arr.shape[0]
                init_arr = np.tile(init_arr, (envs, 1))
            elif init_arr.ndim >= 2:
                if self.num_resources == 0:
                    self.num_resources = init_arr.shape[1]
                init_arr = init_arr.reshape(envs, self.num_resources)
            self.initial_resource_positions = init_arr.astype(int)
        elif self.num_resources > 0:
            self.initial_resource_positions = np.zeros((envs, self.num_resources), dtype=int)
        else:
            self.initial_resource_positions = np.zeros((envs, 0), dtype=int)

        if self.num_resources <= 0:
            self.enable_dynamic_resource = False
            self.num_resources = 0

        requires = resource_info.get('requires_resource')
        if requires is None:
            requires = np.zeros((envs, num_ops), dtype=bool)
        else:
            requires = np.asarray(requires, dtype=bool).reshape(envs, num_ops)
        self.task_requires_resource = requires

        if self.enable_dynamic_resource and self.num_resources > 0:
            domains = resource_info.get('resource_domains')
            if domains is None:
                domains = np.ones((envs, num_ops, self.num_resources), dtype=bool)
            else:
                domains = np.asarray(domains, dtype=bool).reshape(envs, num_ops, self.num_resources)
            self.resource_domains = domains
        else:
            self.resource_domains = None

        # Movement coefficients (actual time units)
        self.resource_move_base_true = resource_info.get(
            'resource_move_base',
            self._base_config.get('resource_move_base', self.resource_move_base_true)
        )
        self.resource_move_linear_true = resource_info.get(
            'resource_move_linear',
            self._base_config.get('resource_move_linear', self.resource_move_linear_true)
        )
        self.job_move_base_true = job_move_info.get(
            'job_move_base',
            self._base_config.get('job_move_base', self.job_move_base_true)
        )
        self.job_move_linear_true = job_move_info.get(
            'job_move_linear',
            self._base_config.get('job_move_linear', self.job_move_linear_true)
        )

        state = super().set_initial_data(job_length_list, op_pt_list)

        true_pt_array = np.array(self.true_op_pt, copy=True)
        mask_invalid = true_pt_array <= 0
        pt_masked = np.ma.array(true_pt_array, mask=mask_invalid)
        lb_sum = pt_masked.min(axis=2).filled(0.0).sum(axis=1)
        ub_sum = pt_masked.max(axis=2).filled(0.0).sum(axis=1)
        self.lb_makespan_env = np.asarray(lb_sum, dtype=np.float32)
        self.ub_makespan_env = np.asarray(ub_sum, dtype=np.float32)
        self.ub_makespan_env = np.maximum(self.ub_makespan_env, self.lb_makespan_env + 1.0)

        # Normalised resource structures are prepared in ``initial_vars``.
        self.old_resource_positions = np.copy(self.resource_positions)
        self.old_resource_free_time = np.copy(self.resource_free_time)
        self.old_true_resource_free_time = np.copy(self.true_resource_free_time)
        self.old_job_last_machine = np.copy(self.job_last_machine)

        if self.external_resource_assignment is None or self.external_resource_assignment.shape[0] != envs:
            self.external_resource_assignment = np.full(envs, -1, dtype=int)

        return state

    def initial_vars(self):
        super().initial_vars()
        envs = self.number_of_envs if hasattr(self, 'number_of_envs') else 0
        if self.enable_dynamic_resource and self.num_resources > 0:
            self.resource_free_time = np.zeros((envs, self.num_resources), dtype=np.float32)
            self.true_resource_free_time = np.zeros((envs, self.num_resources), dtype=np.float32)
            if self.initial_resource_positions is None or self.initial_resource_positions.shape[0] != envs:
                self.initial_resource_positions = np.zeros((envs, self.num_resources), dtype=int)
            self.resource_positions = np.copy(self.initial_resource_positions)
        else:
            self.resource_free_time = np.zeros((envs, 0), dtype=np.float32)
            self.true_resource_free_time = np.zeros((envs, 0), dtype=np.float32)
            self.resource_positions = np.zeros((envs, 0), dtype=int)

        self.job_last_machine = np.full((envs, self.number_of_jobs), -1, dtype=int)
        self.last_selected_resources = np.full(envs, -1, dtype=int)
        self.external_resource_assignment = np.full(envs, -1, dtype=int)

        # Temporal credit assignment: track ideal makespan (without resource delays)
        self.ideal_makespan = np.zeros((envs,), dtype=np.float32)

    def reset(self):
        state = super().reset()
        envs = self.number_of_envs
        if self.enable_dynamic_resource and self.num_resources > 0:
            self.resource_free_time = np.zeros((envs, self.num_resources), dtype=np.float32)
            self.true_resource_free_time = np.zeros((envs, self.num_resources), dtype=np.float32)
            self.resource_positions = np.copy(self.initial_resource_positions)
        else:
            self.resource_free_time = np.zeros((envs, 0), dtype=np.float32)
            self.true_resource_free_time = np.zeros((envs, 0), dtype=np.float32)
            self.resource_positions = np.zeros((envs, 0), dtype=int)
        self.job_last_machine = np.full((envs, self.number_of_jobs), -1, dtype=int)
        self.last_selected_resources = np.full(envs, -1, dtype=int)
        self.external_resource_assignment = np.full(envs, -1, dtype=int)
        self.ideal_makespan = np.zeros((envs,), dtype=np.float32)
        return state

    # ------------------------------------------------------------------
    # Core step logic
    # ------------------------------------------------------------------
    def step(self, actions):
        if self.action_mode != 'jm_auto_res' and (self.enable_dynamic_resource or self.enable_job_movement):
            raise NotImplementedError('Only jm_auto_res mode is implemented for dynamic resource environment.')
        if not (self.enable_dynamic_resource or self.enable_job_movement):
            return super().step(actions)

        # Synchronous mode: no proactive repositioning before scheduling

        actions = np.asarray(actions, dtype=int)
        chosen_job = actions // self.number_of_machines
        chosen_mch = actions % self.number_of_machines
        chosen_op = self.candidate[self.env_idxs, chosen_job]

        prev_lb_max = np.array(self.max_endTime, copy=True)
        if getattr(self, '_prev_lb_sum', None) is None:
            prev_lb_sum = np.sum(self.op_ct_lb, axis=1)
        else:
            prev_lb_sum = np.array(self._prev_lb_sum, copy=True)
        if getattr(self, '_prev_true_makespan', None) is None:
            prev_true_ms = np.array(self.current_makespan, copy=True)
        else:
            prev_true_ms = np.array(self._prev_true_makespan, copy=True)

        invalid = (self.reverse_process_relation[self.env_idxs, chosen_op, chosen_mch]).astype(bool)
        if invalid.any():
            if bool(getattr(self, 'env_strict_mode', True)):
                raise ValueError('Invalid action: selected machine cannot process the operation.')
            # Fallback projection: for each invalid env, pick a feasible machine (min normalized PT)
            for k, e in enumerate(self.env_idxs):
                if not invalid[k]:
                    continue
                op_k = int(chosen_op[k])
                feas = np.where(self.process_relation[e, op_k])[0]
                if feas.size == 0:
                    raise ValueError('No feasible machine exists for the selected operation.')
                # choose the feasible machine with minimal normalized processing time
                pt_row = self.op_pt[e, op_k, feas]
                m_sel = int(feas[int(np.argmin(pt_row))])
                chosen_mch[k] = m_sel

        self.step_count += 1

        candidate_add_flag = (chosen_op != self.job_last_op_id[self.env_idxs, chosen_job])
        self.candidate[self.env_idxs, chosen_job] += candidate_add_flag
        self.mask[self.env_idxs, chosen_job] = (1 - candidate_add_flag)

        # --- job movement cost ---
        prev_machine = self.job_last_machine[self.env_idxs, chosen_job]
        job_transfer_true = np.zeros_like(prev_machine, dtype=np.float32)
        if self.enable_job_movement:
            job_transfer_true = np.where(
                prev_machine == -1,
                0.0,
                self.job_move_base_true + self.job_move_linear_true * np.abs(prev_machine - chosen_mch)
            )
        job_transfer_norm = self._normalize_duration(job_transfer_true)

        job_ready = self.candidate_free_time[self.env_idxs, chosen_job] + job_transfer_norm
        job_ready_true = self.true_candidate_free_time[self.env_idxs, chosen_job] + job_transfer_true

        # --- resource assignment ---
        resource_ids = np.full(self.number_of_envs, -1, dtype=int)
        resource_arrival_norm = np.zeros(self.number_of_envs, dtype=np.float32)
        resource_arrival_true = np.zeros(self.number_of_envs, dtype=np.float32)

        resource_penalty = np.zeros(self.number_of_envs, dtype=np.float32)

        if self.enable_dynamic_resource and self.num_resources > 0:
            requires_resource = self.task_requires_resource[self.env_idxs, chosen_op]
            for env_idx in range(self.number_of_envs):
                if not requires_resource[env_idx]:
                    continue
                allowed = self.resource_domains[env_idx, chosen_op[env_idx]]
                feasible = np.where(allowed)[0]
                if feasible.size == 0:
                    raise ValueError('No feasible resource for required operation.')

                assigned_res = -1
                use_external = self.use_external_resource_decision and self.external_resource_assignment is not None
                if use_external:
                    assigned_res = int(self.external_resource_assignment[env_idx])

                if use_external and assigned_res in feasible:
                    res_id = assigned_res
                    move_true = self.resource_move_base_true + \
                        self.resource_move_linear_true * abs(self.resource_positions[env_idx, res_id] - chosen_mch[env_idx])
                    arrival_true = self.true_resource_free_time[env_idx, res_id] + move_true
                    resource_ids[env_idx] = res_id
                    resource_arrival_true[env_idx] = arrival_true
                    resource_arrival_norm[env_idx] = self._normalize_duration(arrival_true)
                else:
                    if use_external and assigned_res >= 0 and self.resource_action_penalty > 0:
                        resource_penalty[env_idx] = self.resource_action_penalty

                    best_res = -1
                    best_arrival_true = np.inf
                    for res_id in feasible:
                        move_true = self.resource_move_base_true + \
                            self.resource_move_linear_true * abs(self.resource_positions[env_idx, res_id] - chosen_mch[env_idx])
                        arrival_true = self.true_resource_free_time[env_idx, res_id] + move_true
                        if arrival_true < best_arrival_true:
                            best_arrival_true = arrival_true
                            best_res = res_id

                    resource_ids[env_idx] = best_res
                    resource_arrival_true[env_idx] = best_arrival_true
                    resource_arrival_norm[env_idx] = self._normalize_duration(best_arrival_true)
        else:
            requires_resource = np.zeros(self.number_of_envs, dtype=bool)

        machine_ready = self.mch_free_time[self.env_idxs, chosen_mch]
        machine_ready_true = self.true_mch_free_time[self.env_idxs, chosen_mch]

        chosen_op_st = np.maximum(job_ready, machine_ready)
        chosen_op_st = np.maximum(chosen_op_st, resource_arrival_norm)

        true_chosen_op_st = np.maximum(job_ready_true, machine_ready_true)
        true_chosen_op_st = np.maximum(true_chosen_op_st, resource_arrival_true)

        # resource-only delay (normalized) for split-credit
        try:
            base_ready_norm = np.maximum(job_ready, machine_ready)
            res_delay_norm = np.maximum(0.0, resource_arrival_norm - base_ready_norm)
            self.last_res_delay_norm = np.asarray(res_delay_norm, dtype=np.float32)
        except Exception:
            self.last_res_delay_norm = np.zeros(self.number_of_envs, dtype=np.float32)

        proc_time_norm = self.op_pt[self.env_idxs, chosen_op, chosen_mch]
        self.op_ct[self.env_idxs, chosen_op] = chosen_op_st + proc_time_norm
        self.candidate_free_time[self.env_idxs, chosen_job] = self.op_ct[self.env_idxs, chosen_op]
        self.mch_free_time[self.env_idxs, chosen_mch] = self.op_ct[self.env_idxs, chosen_op]

        proc_time_true = self.true_op_pt[self.env_idxs, chosen_op, chosen_mch]
        self.true_op_ct[self.env_idxs, chosen_op] = true_chosen_op_st + proc_time_true
        self.true_candidate_free_time[self.env_idxs, chosen_job] = self.true_op_ct[self.env_idxs, chosen_op]
        self.true_mch_free_time[self.env_idxs, chosen_mch] = self.true_op_ct[self.env_idxs, chosen_op]

        self.current_makespan = np.maximum(self.current_makespan, self.true_op_ct[self.env_idxs, chosen_op])

        # ============================================================================
        # TEMPORAL CREDIT ASSIGNMENT: Decompose reward into JM and Resource components
        # ============================================================================

        # Track previous ideal makespan
        prev_ideal_makespan = np.copy(self.ideal_makespan)

        # Compute base completions (ideal scenario: no resource delay)
        base_completions = np.zeros(self.number_of_envs, dtype=np.float32)
        for env_idx in range(self.number_of_envs):
            job_ready_true = self.true_candidate_free_time[env_idx, chosen_job[env_idx]]
            mch_ready_true = self.true_mch_free_time[env_idx, chosen_mch[env_idx]]
            # Include job movement cost (part of JM's decision)
            if self.enable_job_movement:
                job_ready_true += job_transfer_true[env_idx]
            pt_true = self.true_op_pt[env_idx, chosen_op[env_idx], chosen_mch[env_idx]]
            base_completions[env_idx] = max(job_ready_true, mch_ready_true) + pt_true

        # Update ideal makespan
        self.ideal_makespan = np.maximum(self.ideal_makespan, base_completions)

        # 1. JM immediate reward: negative change in ideal makespan (normalized)
        jm_immediate_rewards = (prev_ideal_makespan - self.ideal_makespan) / self.pt_upper_bound

        # 2. Resource immediate reward: negative resource delay (already normalized)
        res_immediate_rewards = -self.last_res_delay_norm

        # Store separated rewards for training loop access
        self.last_jm_rewards = jm_immediate_rewards
        self.last_res_rewards = res_immediate_rewards

        # Update resource state for environments where resource is used
        if self.enable_dynamic_resource and self.num_resources > 0:
            for env_idx in range(self.number_of_envs):
                res_id = resource_ids[env_idx]
                if res_id < 0:
                    continue
                self.resource_positions[env_idx, res_id] = int(chosen_mch[env_idx])
                self.resource_free_time[env_idx, res_id] = self.op_ct[self.env_idxs[env_idx], chosen_op[env_idx]]
                self.true_resource_free_time[env_idx, res_id] = self.true_op_ct[self.env_idxs[env_idx], chosen_op[env_idx]]

        self.last_selected_resources = resource_ids
        if self.external_resource_assignment is not None:
            self.external_resource_assignment.fill(-1)
        self.job_last_machine[self.env_idxs, chosen_job] = chosen_mch

        # ------ original pipeline continues ------
        mask_temp = candidate_add_flag
        if self.number_of_machines > 0:
            self.candidate_pt[mask_temp, chosen_job[mask_temp]] = self.unmasked_op_pt[mask_temp, chosen_op[mask_temp] + 1]
            self.candidate_process_relation[mask_temp, chosen_job[mask_temp]] = \
                self.reverse_process_relation[mask_temp, chosen_op[mask_temp] + 1]
        self.candidate_process_relation[~mask_temp, chosen_job[~mask_temp]] = 1

        candidateFT_for_compare = np.expand_dims(self.candidate_free_time, axis=2)
        mchFT_for_compare = np.expand_dims(self.mch_free_time, axis=1)
        self.pair_free_time = np.maximum(candidateFT_for_compare, mchFT_for_compare)

        schedule_matrix = np.ma.array(self.pair_free_time, mask=self.candidate_process_relation)
        self.next_schedule_time = np.min(
            schedule_matrix.reshape(self.number_of_envs, -1), axis=1).data

        # Keep previous machine-compatibility vector for chosen op
        _prev_vec = np.copy(self.remain_process_relation[self.env_idxs, chosen_op])
        self.remain_process_relation[self.env_idxs, chosen_op] = 0
        self.op_scheduled_flag[self.env_idxs, chosen_op] = 1

        self.deleted_op_nodes = \
            np.logical_and((self.op_ct <= self.next_schedule_time[:, np.newaxis]),
                           self.op_scheduled_flag)
        self.delete_mask_fea_j = np.tile(self.deleted_op_nodes[:, :, np.newaxis],
                                         (1, 1, self.op_fea_dim))

        self.update_op_mask()

        diff = self.op_ct[self.env_idxs, chosen_op] - self.op_ct_lb[self.env_idxs, chosen_op]

        mask1 = (self.op_idx >= chosen_op[:, np.newaxis]) & \
                (self.op_idx < (self.job_last_op_id[self.env_idxs, chosen_job] + 1)[:,
                               np.newaxis])
        self.op_ct_lb[mask1] += np.tile(diff[:, np.newaxis], (1, self.number_of_ops))[mask1]

        mask2 = (self.op_idx >= (self.job_first_op_id[self.env_idxs, chosen_job])[:,
                                np.newaxis]) & \
                (self.op_idx < (self.job_last_op_id[self.env_idxs, chosen_job] + 1)[:,
                               np.newaxis])
        self.op_match_job_left_op_nums[mask2] -= 1
        self.op_match_job_remain_work[mask2] -= \
            np.tile(self.op_mean_pt[self.env_idxs, chosen_op][:, np.newaxis], (1, self.number_of_ops))[mask2]

        self.op_waiting_time = np.zeros((self.number_of_envs, self.number_of_ops))
        self.op_waiting_time[self.env_job_idx, self.candidate] = \
            (1 - self.mask) * np.maximum(np.expand_dims(self.next_schedule_time, axis=1)
                                         - self.candidate_free_time, 0) + self.mask * self.op_waiting_time[
                self.env_job_idx, self.candidate]

        self.op_remain_work = np.maximum(self.op_ct -
                                         np.expand_dims(self.next_schedule_time, axis=1), 0)

        self.construct_op_features()

        self.dynamic_pair_mask = np.copy(self.candidate_process_relation)

        self.unavailable_pairs = self.pair_free_time > self.next_schedule_time[:, np.newaxis, np.newaxis]
        self.dynamic_pair_mask = np.logical_or(self.dynamic_pair_mask, self.unavailable_pairs)

        self.comp_idx = self.logic_operator(x=~self.dynamic_pair_mask)

        # Fast-path: update competition counts and remain-PT maxima incrementally
        try:
            if getattr(self, '_mch_compete_count', None) is not None:
                for k, e in enumerate(self.env_idxs):
                    v = _prev_vec[k].astype(np.int32)
                    if v.any():
                        self._mch_compete_count[e] -= np.outer(v, v)
                        self._mch_compete_count[e] = np.maximum(self._mch_compete_count[e], 0)
            if getattr(self, '_mch_max_remain_op_pt', None) is not None:
                p_row = self.op_pt[self.env_idxs, chosen_op]  # [E, M]
                for k, e in enumerate(self.env_idxs):
                    vmask = _prev_vec[k].astype(bool)
                    if not np.any(vmask):
                        continue
                    curr = self._mch_max_remain_op_pt[e, 0, vmask]
                    cand = p_row[k, vmask]
                    need = np.where(cand >= (curr - 1e-12))[0]
                    if need.size > 0:
                        m_idx_all = np.where(vmask)[0]
                        for off in need:
                            m = int(m_idx_all[off])
                            valid_ops = self.remain_process_relation[e, :, m]
                            if np.any(valid_ops):
                                new_max = np.max(self.op_pt[e, valid_ops, m])
                            else:
                                new_max = 0.0
                            self._mch_max_remain_op_pt[e, 0, m] = new_max
                        self._global_max_remain_op_pt[e, 0, 0] = np.max(self._mch_max_remain_op_pt[e, 0])
        except Exception:
            pass

        self.update_mch_mask()

        self.mch_current_available_jc_nums = np.sum(~self.dynamic_pair_mask, axis=1)
        self.mch_current_available_op_nums -= self.process_relation[
            self.env_idxs, chosen_op]

        mch_free_duration = np.expand_dims(self.next_schedule_time, axis=1) - self.mch_free_time
        mch_free_flag = mch_free_duration < 0
        self.mch_working_flag = mch_free_flag + 0
        self.mch_waiting_time = (1 - mch_free_flag) * mch_free_duration

        self.mch_remain_work = np.maximum(-mch_free_duration, 0)

        self.construct_mch_features()

        self.construct_pair_features()

        curr_lb_max = np.max(self.op_ct_lb, axis=1)
        curr_lb_sum = np.sum(self.op_ct_lb, axis=1)
        curr_true_ms = np.array(self.current_makespan, copy=True)

        reward = self.max_endTime - np.max(self.op_ct_lb, axis=1)
        # optional split-credit: cancel resource-induced delay from main reward
        try:
            if bool(getattr(self, 'split_credit', getattr(self, '_base_config', {}).get('split_credit', False))):
                coef = float(getattr(self, 'split_res_delay_coef', getattr(self, '_base_config', {}).get('split_res_delay_coef', 1.0)))
                reward = reward + coef * self.last_res_delay_norm
        except Exception:
            pass
        self.max_endTime = np.max(self.op_ct_lb, axis=1)

        self.max_endTime = curr_lb_max
        self._prev_lb_sum = curr_lb_sum
        self._prev_true_makespan = curr_true_ms

        self.state.update(self.fea_j, self.op_mask, self.fea_m, self.mch_mask,
                          self.dynamic_pair_mask, self.comp_idx, self.candidate,
                          self.fea_pairs)

        dense_reward = np.array(reward) - resource_penalty

        done_flags = np.asarray(self.done(), dtype=bool)

        if getattr(self, 'reward_mode', 'dense_lb') == 'sparse_completion':
            reward_vec = np.full(self.number_of_envs, -self.reward_step_penalty, dtype=np.float32)
            reward_vec -= resource_penalty
            if np.any(done_flags):
                ub = getattr(self, 'ub_makespan_env', None)
                if ub is None:
                    ub = np.maximum(self.current_makespan, 1.0)
                bonus = self.reward_finish_bonus * (
                    np.maximum(ub - self.current_makespan, 0.0)
                    / np.maximum(ub, 1.0)
                )
                reward_vec[done_flags] += bonus if np.isscalar(bonus) else bonus[done_flags]
        else:
            reward_vec = dense_reward

        reward_vec = reward_vec * getattr(self, 'reward_scale', 1.0)

        return self.state, reward_vec, done_flags

    # (async resource controller removed; synchronous only)

    # ------------------------------------------------------------------
    # Dynamic feature hooks
    # ------------------------------------------------------------------
    def _operation_dynamic_features(self):
        features = super()._operation_dynamic_features()

        if features.shape[-1] != self.extra_op_fea_dim:
            raise ValueError('Unexpected operation dynamic feature dimension in dynamic env.')

        if self.number_of_envs == 0 or self.number_of_ops == 0:
            return features

        requires = getattr(self, 'task_requires_resource', None)
        if requires is not None:
            features[..., 0] = requires.astype(np.float32)

        if not self.enable_job_movement:
            return features

        transfer_cost = np.zeros((self.number_of_envs, self.number_of_ops), dtype=np.float32)
        for env_idx in range(self.number_of_envs):
            for job_idx in range(self.number_of_jobs):
                if self.mask[env_idx, job_idx] == 1:
                    continue
                op_idx = self.candidate[env_idx, job_idx]
                prev_machine = self.job_last_machine[env_idx, job_idx]
                if prev_machine < 0:
                    continue

                compatible = self.process_relation[env_idx, op_idx]
                machine_indices = np.where(compatible)[0]
                if machine_indices.size == 0:
                    continue
                move_true = self.job_move_base_true + self.job_move_linear_true * np.abs(prev_machine - machine_indices)
                transfer_cost[env_idx, op_idx] = self._normalize_duration(move_true.min())

        features[..., 1] = transfer_cost
        return features

    def _machine_dynamic_features(self):
        features = super()._machine_dynamic_features()

        if features.shape[-1] != self.extra_mch_fea_dim:
            raise ValueError('Unexpected machine dynamic feature dimension in dynamic env.')

        if (not self.enable_dynamic_resource) or self.num_resources <= 0 or self.number_of_envs == 0:
            return features

        for env_idx in range(self.number_of_envs):
            for mch_idx in range(self.number_of_machines):
                min_arrival_true = np.inf
                min_move_true = 0.0
                for res_id in range(self.num_resources):
                    move_true = self.resource_move_base_true + \
                        self.resource_move_linear_true * abs(self.resource_positions[env_idx, res_id] - mch_idx)
                    arrival_true = self.true_resource_free_time[env_idx, res_id] + move_true
                    if arrival_true < min_arrival_true:
                        min_arrival_true = arrival_true
                        min_move_true = move_true

                if np.isfinite(min_arrival_true):
                    features[env_idx, mch_idx, 0] = self._normalize_duration(min_arrival_true)
                    features[env_idx, mch_idx, 1] = self._normalize_duration(min_move_true)

        return features

    def _pair_dynamic_features(self):
        features = super()._pair_dynamic_features()

        if features.shape[-1] != self.extra_pair_fea_dim:
            raise ValueError('Unexpected pair dynamic feature dimension in dynamic env.')

        if self.number_of_envs == 0 or self.number_of_jobs == 0 or self.number_of_machines == 0:
            return features

        # job transfer cost per job-machine pair (normalized time scale)
        if self.enable_job_movement:
            for env_idx in range(self.number_of_envs):
                for job_idx in range(self.number_of_jobs):
                    prev_machine = self.job_last_machine[env_idx, job_idx]
                    if prev_machine < 0:
                        continue

                    machine_indices = np.arange(self.number_of_machines)
                    move_true = self.job_move_base_true + \
                        self.job_move_linear_true * np.abs(prev_machine - machine_indices)
                    # store normalized movement time
                    features[env_idx, job_idx, :, 2] = self._normalize_duration(move_true).astype(np.float32)

        # machine-level waiting time (same for all jobs at machine)
        try:
            norm_wait = self._normalize_duration(self.mch_waiting_time)
            if norm_wait.ndim == 2:
                features[:, :, :, 4] = norm_wait[:, np.newaxis, :]
        except Exception:
            pass

        if not (self.enable_dynamic_resource and self.num_resources > 0):
            return features

        # opt-out: avoid injecting min-arrival/move into pair features
        if getattr(self, 'disable_res_min_arrival_in_pairs', False):
            return features

        requires = getattr(self, 'task_requires_resource', None)
        domains = getattr(self, 'resource_domains', None)
        if requires is None:
            return features

        for env_idx in range(self.number_of_envs):
            for job_idx in range(self.number_of_jobs):
                if self.mask[env_idx, job_idx] == 1:
                    continue

                op_idx = self.candidate[env_idx, job_idx]
                if not requires[env_idx, op_idx]:
                    continue

                if domains is not None:
                    feasible_resources = np.where(domains[env_idx, op_idx])[0]
                else:
                    feasible_resources = np.arange(self.num_resources)

                if feasible_resources.size == 0:
                    continue

                for mch_idx in range(self.number_of_machines):
                    if not self.process_relation[env_idx, op_idx, mch_idx]:
                        continue

                    min_arrival_true = np.inf
                    min_move_true = 0.0

                    for res_id in feasible_resources:
                        move_true = self.resource_move_base_true + \
                            self.resource_move_linear_true * abs(self.resource_positions[env_idx, res_id] - mch_idx)
                        arrival_true = self.true_resource_free_time[env_idx, res_id] + move_true
                        if arrival_true < min_arrival_true:
                            min_arrival_true = arrival_true
                            min_move_true = move_true

                    if not np.isfinite(min_arrival_true):
                        continue

                    # store normalized arrival and movement times
                    features[env_idx, job_idx, mch_idx, 0] = float(self._normalize_duration(min_arrival_true))
                    features[env_idx, job_idx, mch_idx, 1] = float(self._normalize_duration(min_move_true))

        return features

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------
    def set_external_resource_assignment(self, assignments):
        """Set resource IDs chosen by external controller for current step.

        assignments: iterable of length `number_of_envs` with resource indices or -1.
        """
        if not self.use_external_resource_decision:
            return
        arr = np.asarray(assignments, dtype=int)
        if arr.shape[0] != self.number_of_envs:
            raise ValueError('External resource assignment shape mismatch.')
        self.external_resource_assignment = arr.copy()

    def _normalize_duration(self, value):
        denom = (self.pt_upper_bound - self.pt_lower_bound + 1e-8)
        return np.asarray(value, dtype=np.float32) / denom
