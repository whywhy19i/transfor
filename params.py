import argparse
import os
from pathlib import Path
from typing import Any, Dict

import yaml


def str2bool(v):
    """
        transform string value to bool value
    :param v: a string input
    :return: the bool value
    """
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Unsupported value encountered.')


config_parser = argparse.ArgumentParser(add_help=False)
config_parser.add_argument('--config_path', type=str, default=None,
                           help='Path to a YAML config file with parameter presets')
config_parser.add_argument('--config_overrides', nargs='*', default=[],
                           help='List of key=value overrides applied after loading config file')


parser = argparse.ArgumentParser(description='Arguments for DANIEL_FJSP',
                                 parents=[config_parser])
# args for device
parser.add_argument('--device', type=str, default='cuda', help='Device name')
parser.add_argument('--device_id', type=str, default='0', help='Device id')

# args for file_name

parser.add_argument('--model_suffix', type=str, default='', help='Suffix of the model')
parser.add_argument('--data_suffix', type=str, default='mix', help='Suffix of the data')

# args for AutoExperiment
parser.add_argument('--cover_flag', type=str2bool, default=True, help='Whether covering test results of the model')
parser.add_argument('--cover_data_flag', type=str2bool, default=False, help='Whether covering the generated data')
parser.add_argument('--cover_heu_flag', type=str2bool, default=False,
                    help='Whether covering test results of heuristics')
parser.add_argument('--cover_train_flag', type=str2bool, default=True, help='Whether covering the trained model')

# args for data load
parser.add_argument('--model_source', type=str, default='SD2', help='Suffix of the data that model trained on')
parser.add_argument('--data_source', type=str, default='SD2', help='Suffix of test data')

# args for SD2 data generation
parser.add_argument('--op_per_job', type=float, default=0,
                    help='Number of operations per job, default 0, means the number equals m')
parser.add_argument('--op_per_mch_min', type=int, default=1,
                    help='Minimum number of compatible machines for each operation')
parser.add_argument('--op_per_mch_max', type=int, default=5,
                    help='Maximum number of compatible machines for each operation')
parser.add_argument('--data_size', type=int, default=100, help='The number of instances for data generation')
parser.add_argument('--data_type', type=str, default="test", help='Generated data type (test/vali)')

# args for testData to excel
parser.add_argument('--sort_flag', type=str2bool, default=True,
                    help='Whether sorting the printed results by the makespan')

# args for or-tools
parser.add_argument('--max_solve_time', type=int, default=1800, help='The maximum solving time of OR-Tools')
parser.add_argument('--or_tools_workers', type=int, default=1,
                    help='Maximum CP-SAT worker threads (set >1 only when hardware can sustain it)')
parser.add_argument('--or_tools_conflict_cap', type=int, default=500000,
                    help='CP-SAT conflict budget (0 keeps the default unlimited search)')

# args for seed
parser.add_argument('--seed_datagen', type=int, default=200, help='Seed for data generation')
parser.add_argument('--seed_train_vali_datagen', type=int, default=100, help='Seed for generate validation data')
parser.add_argument('--seed_train', type=int, default=300, help='Seed for training')
parser.add_argument('--seed_test', type=int, default=50, help='Seed for testing heuristics')
# args for tricks

# args for env
parser.add_argument('--n_j', type=int, default=10, help='Number of jobs of the instance')
parser.add_argument('--n_m', type=int, default=5, help='Number of machines of the instance')
parser.add_argument('--n_op', type=int, default=50, help='Number of operations of the instance')
parser.add_argument('--low', type=int, default=1, help='Lower Bound of processing time(PT)')
parser.add_argument('--high', type=int, default=99, help='Upper Bound of processing time')
parser.add_argument('--action_mode', type=str, default='jm_auto_res',
                    help='Action interpretation mode (jm/jm_auto_res/jm_res/dual_agent)')
parser.add_argument('--enable_dynamic_resource', type=str2bool, default=True,
                    help='Whether to enable dynamic resource constraints in the environment')
parser.add_argument('--enable_job_movement', type=str2bool, default=True,
                    help='Whether to enable job movement constraints')
parser.add_argument('--num_dynamic_resources', type=int, default=3,
                    help='Number of dynamic resources available in the environment')
parser.add_argument('--resource_init_positions', nargs='+', type=int, default=[1, 3, 5],
                    help='Initial machine indices (0-based) for each dynamic resource')
parser.add_argument('--resource_move_base', type=float, default=5.0,
                    help='Base travel time for dynamic resources')
parser.add_argument('--resource_move_linear', type=float, default=2.0,
                    help='Linear travel cost coefficient for dynamic resources')
parser.add_argument('--job_move_base', type=float, default=2.0,
                    help='Base transfer time when a job switches machines')
parser.add_argument('--job_move_linear', type=float, default=1.0,
                    help='Linear transfer cost coefficient when a job switches machines')

# args for worker constraint (used by dual-resource baselines)
parser.add_argument('--enable_worker_constraint', type=str2bool, default=False,
                    help='Enable explicit worker-machine assignment constraints')
parser.add_argument('--num_workers', type=int, default=0,
                    help='Total available workers when worker constraints are enabled (0 uses machine count)')
parser.add_argument('--worker_skill_density', type=float, default=0.4,
                    help='Average fraction of machines each worker can operate (0-1 range)')
parser.add_argument('--worker_random_seed', type=int, default=1234,
                    help='Seed used when sampling worker capability matrices')
parser.add_argument('--objective_alpha', type=float, default=1.0,
                    help='Weight for makespan component when aggregating HGSA objectives')
parser.add_argument('--objective_gamma', type=float, default=0.0,
                    help='Weight for worker load balancing component when aggregating HGSA objectives')

# args for network
parser.add_argument('--fea_j_input_dim', type=int, default=12, help='Dimension of operation raw feature vectors')
parser.add_argument('--fea_m_input_dim', type=int, default=10, help='Dimension of machine raw feature vectors')

parser.add_argument('--dropout_prob', type=float, default=0.0, help='Dropout rate (1 - keep probability).')
parser.add_argument('--enable_dynamic_attention', type=str2bool, default=False,
                    help='Enable dynamic machine attention (DynamicDAN feature extractor)')
parser.add_argument('--enable_temporal_op_attn', type=str2bool, default=False,
                    help='Enable temporal-aware operation attention in DynamicDAN')

parser.add_argument('--num_heads_OAB', nargs='+', type=int, default=[4, 4],
                    help='Number of attention head of operation message attention block')
parser.add_argument('--num_heads_MAB', nargs='+', type=int, default=[4, 4],
                    help='Number of attention head of machine message attention block')
parser.add_argument('--layer_fea_output_dim', nargs='+', type=int, default=[32, 8],
                    help='Output dimension of the DAN layers')

parser.add_argument('--num_mlp_layers_actor', type=int, default=3, help='Number of layers in Actor network')
parser.add_argument('--hidden_dim_actor', type=int, default=64, help='Hidden dimension of Actor network')
parser.add_argument('--num_mlp_layers_critic', type=int, default=3, help='Number of layers in Critic network')
parser.add_argument('--hidden_dim_critic', type=int, default=64, help='Hidden dimension of Critic network')

# args for PPO Algorithm
parser.add_argument('--num_envs', type=int, default=20, help='Batch size for training environments')
parser.add_argument('--max_updates', type=int, default=1000, help='No. of episodes of each env for training')
parser.add_argument('--lr', type=float, default=3e-4, help='Learning rate')

parser.add_argument('--gamma', type=float, default=1, help='Discount factor used in training')
parser.add_argument('--k_epochs', type=int, default=4, help='Update frequency of each episode')
parser.add_argument('--eps_clip', type=float, default=0.2, help='Clip parameter')
parser.add_argument('--vloss_coef', type=float, default=0.5, help='Critic loss coefficient')
parser.add_argument('--ploss_coef', type=float, default=1, help='Policy loss coefficient')
parser.add_argument('--entloss_coef', type=float, default=0.01, help='Entropy loss coefficient')
parser.add_argument('--tau', type=float, default=0, help='Policy soft update coefficient')
parser.add_argument('--gae_lambda', type=float, default=0.98, help='GAE parameter')

# args for training
parser.add_argument('--train_size', type=str, default="10x5", help='Size of training instances')
parser.add_argument('--validate_timestep', type=int, default=10, help='Interval for validation and data log')
parser.add_argument('--reset_env_timestep', type=int, default=20, help='Interval for reseting the environment')
parser.add_argument('--minibatch_size', type=int, default=1024, help='Batch size for computing the gradient')

# reward shaping
parser.add_argument('--split_credit', type=str2bool, default=False,
                    help='Enable split credit: cancel resource-induced delay from main reward')
parser.add_argument('--split_res_delay_coef', type=float, default=1.0,
                    help='Coefficient applied to resource delay cancellation in main reward')

# args for test
parser.add_argument('--test_data', nargs='+', default=['10x5+mix'], help='List of data for testing')
parser.add_argument('--test_mode', type=str2bool, default=False, help='Whether using the sampling strategy in testing')
parser.add_argument('--sample_times', type=int, default=100, help='Sampling times for the sampling strategy')
parser.add_argument('--test_model', nargs='+', default=['10x5+mix'], help='List of model for testing')
parser.add_argument('--test_instance_limit', type=int, default=-1,
                    help='Optional cap on the number of test instances evaluated per dataset')
parser.add_argument('--test_method', nargs='+', default=[], help='List of heuristic methods for testing')
parser.add_argument('--generate_gantt', type=str2bool, default=False,
                    help='Whether to export Gantt charts during testing runs')
parser.add_argument('--gantt_instances', type=int, default=1,
                    help='Number of test instances to export when generating Gantt charts')
parser.add_argument('--gantt_output_dir', type=str, default='./gantt_results/testing',
                    help='Output directory for test-time Gantt charts')
parser.add_argument('--gantt_show', type=str2bool, default=False,
                    help='Whether to display figures interactively when exporting Gantt charts')
parser.add_argument('--export_first_rollout', type=str2bool, default=False,
                    help='Whether to export the first greedy rollout as a UI JSON schedule')
parser.add_argument('--first_rollout_json_path', type=str, default='./ui/data/first_greedy_rollout.json',
                    help='Output path for the exported first greedy rollout JSON payload')
parser.add_argument('--enable_resource_decision', type=str2bool, default=False,
                    help='Enable joint decision making on dynamic resources during scheduling')
parser.add_argument('--resource_policy', type=str, default='auto',
                    help='Resource scheduling policy variant (auto/joint/etc.)')
parser.add_argument('--resource_reward_coef', type=float, default=0.0,
                    help='Coefficient for resource-specific shaping rewards')
parser.add_argument('--resource_null_option', type=str2bool, default=True,
                    help='Whether to allow a null option when choosing resources')
parser.add_argument('--resource_curriculum', type=str2bool, default=False,
                    help='Gradually enable resource decisions after warm-up iterations')
parser.add_argument('--resource_curriculum_warmup', type=int, default=0,
                    help='Number of updates before activating resource decisions')
parser.add_argument('--entropy_decay_enable', type=str2bool, default=False,
                    help='Whether to enable entropy coefficient decay during training')
parser.add_argument('--entropy_decay_target', type=float, default=0.005,
                    help='Target entropy coefficient after decay if enabled')
parser.add_argument('--entropy_decay_steps', type=int, default=500,
                    help='Number of updates over which entropy coefficient decays to target')
                    
# Training action selection policy: how to pick actions during rollouts
parser.add_argument('--train_action_policy', type=str, default='sample',
                    help='Action selection during training rollouts (sample/greedy/mixed)')
parser.add_argument('--eps_start', type=float, default=1.0,
                    help='Epsilon start for mixed epsilon-greedy (probability of sampling)')
parser.add_argument('--eps_end', type=float, default=0.05,
                    help='Epsilon end for mixed epsilon-greedy')
parser.add_argument('--eps_steps', type=int, default=300,
                    help='Steps to anneal epsilon from start to end')
parser.add_argument('--idle_tiebreak_topk', type=int, default=0,
                    help='If >0, restrict idle-aware greedy to top-K actions by pi during exploitation')
parser.add_argument('--hierarchical_mode', type=str2bool, default=False,
                    help='Use hierarchical multi-agent scheduling (job-machine agent + resource agent)')
parser.add_argument('--resource_agent_hidden_dim', type=int, default=64,
                    help='Hidden dimension for resource agent policy network')
parser.add_argument('--resource_agent_num_layers', type=int, default=2,
                    help='Number of MLP layers for resource agent policy')
parser.add_argument('--resource_agent_lr', type=float, default=3e-4,
                    help='Learning rate for resource agent optimizer')
parser.add_argument('--resource_action_penalty', type=float, default=0.0,
                    help='Penalty applied when resource agent selects infeasible assignments')
parser.add_argument('--resource_bc_epochs', type=int, default=10,
                    help='Number of epochs for resource agent behaviour cloning pretraining')
parser.add_argument('--resource_bc_batch_size', type=int, default=128,
                    help='Batch size used during behaviour cloning pretraining')
parser.add_argument('--resource_bc_max_samples', type=int, default=50000,
                    help='Maximum number of behaviour cloning samples to retain')

# Async resource control (proactive repositioning)
        
 

# -----------------------------------------------------------------------------
# Central critic and resource-agent specific knobs (enabled via config/CLI)
# -----------------------------------------------------------------------------
parser.add_argument('--use_central_critic', type=str2bool, default=False,
                    help='Enable centralized critic for resource agent (COMA-style)')
parser.add_argument('--central_critic_hidden_dim', type=int, default=128,
                    help='Hidden size for centralized critic MLP')
parser.add_argument('--central_critic_lr', type=float, default=3e-4,
                    help='Learning rate for centralized critic')
parser.add_argument('--central_critic_coef', type=float, default=1.0,
                    help='Loss coefficient for centralized critic TD error')
parser.add_argument('--central_critic_log_every', type=int, default=50,
                    help='Logging period (updates) for centralized critic diagnostics')
parser.add_argument('--central_critic_action_onehot', type=str2bool, default=True,
                    help='If true, encode resource action for central critic as one-hot (more expressive than scalar).')
parser.add_argument('--central_critic_actor_mix', type=float, default=0.5,
                    help='Blend between PPO-advantage actor loss and COMA actor loss (0→PPO only, 1→COMA only).')
parser.add_argument('--central_critic_min_adv_var', type=float, default=1e-6,
                    help='If estimated COMA advantage variance below this, fall back more to PPO actor loss.')
parser.add_argument('--central_critic_eps_baseline', type=float, default=0.1,
                    help='Epsilon-smoothing for COMA baseline: blend current policy with uniform over feasible actions.')

parser.add_argument('--resource_adv_mix_coef', type=float, default=0.5,
                    help='Blend factor between GAE advantages and counterfactual advantages')
parser.add_argument('--resource_extra_global_feats', type=int, default=0,
                    help='Extra global features appended to resource observation (e.g., heat signals)')
parser.add_argument('--resource_gamma', type=float, default=0.95,
                    help='Discount factor for resource agent returns')
parser.add_argument('--resource_gae_lambda', type=float, default=0.9,
                    help='GAE lambda for resource agent')

# Heuristic counterfactual for JM agent
parser.add_argument('--jm_cf_enable', type=str2bool, default=False,
                    help='Enable heuristic counterfactual advantage mixing for JM agent')
parser.add_argument('--jm_cf_mix_coef', type=float, default=0.2,
                    help='Blend coefficient between GAE and heuristic counterfactual advantages')
parser.add_argument('--jm_cf_heuristic', type=str, default='wait_time',
                    help='Heuristic used for JM counterfactual signal (wait_time/resource_delay)')
parser.add_argument('--jm_cf_clip', type=float, default=5.0,
                    help='Absolute clip value applied to JM counterfactual signals (0 disables clipping)')
parser.add_argument('--jm_cf_min_std', type=float, default=1e-3,
                    help='Minimum std per environment required before mixing counterfactual advantages')

# Critic global stats for JM (structure-aware value)
parser.add_argument('--critic_use_pair_stats', type=str2bool, default=False,
                    help='Append aggregate feasible-pair stats to JM critic input')

# Feature/behavior toggles
parser.add_argument('--disable_res_min_arrival_in_pairs', type=str2bool, default=False,
                    help='If true, do not inject min resource arrival/move features into pair features (avoid leakage).')
parser.add_argument('--resource_no_fallback_when_external', type=str2bool, default=False,
                    help='If true, avoid falling back to greedy resource selection when external decision is invalid (may raise penalties/errors).')

# -----------------------------------------------------------------------------
# Surrogate differentiable scheduler (soft-makespan) knobs
# -----------------------------------------------------------------------------
parser.add_argument('--surrogate_enable', type=str2bool, default=False,
                    help='[deprecated no-op] Differentiable surrogate scheduler was removed.')
parser.add_argument('--surrogate_alpha', type=float, default=0.1,
                    help='[deprecated no-op] Weight for removed surrogate loss term.')
parser.add_argument('--surrogate_tau_start', type=float, default=2.0,
                    help='[deprecated no-op] Initial temperature for removed surrogate objective.')
parser.add_argument('--surrogate_tau_end', type=float, default=0.2,
                    help='[deprecated no-op] Final temperature for removed surrogate objective.')
parser.add_argument('--surrogate_tau_steps', type=int, default=600,
                    help='[deprecated no-op] Anneal steps for removed surrogate objective.')

# -----------------------------------------------------------------------------
# Shapley-style set critic knobs
# -----------------------------------------------------------------------------
parser.add_argument('--shapcritic_enable', type=str2bool, default=False,
                    help='[deprecated no-op] Shapley-style set critic was removed.')
parser.add_argument('--shapcritic_beta', type=float, default=0.3,
                    help='[deprecated no-op] Blend factor for removed set-critic.')
parser.add_argument('--shapcritic_coef', type=float, default=0.1,
                    help='[deprecated no-op] Loss weight for removed set-critic.')
parser.add_argument('--shapcritic_hidden', type=int, default=128,
                    help='[deprecated no-op] Hidden dimension for removed set-critic.')


def _deep_update(dst: Dict[str, Any], src: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in src.items():
        if isinstance(value, dict) and isinstance(dst.get(key), dict):
            dst[key] = _deep_update(dst[key], value)
        else:
            dst[key] = value
    return dst


def _load_config_file(path: Path, visited: set | None = None) -> Dict[str, Any]:
    visited = visited or set()
    real_path = path.resolve()
    if real_path in visited:
        raise ValueError(f'Circular config include detected: {real_path}')
    visited.add(real_path)

    if not real_path.exists():
        raise FileNotFoundError(f'Config file not found: {real_path}')

    with real_path.open('r', encoding='utf-8') as f:
        data = yaml.safe_load(f) or {}

    includes = data.pop('include', []) or []
    if not isinstance(includes, list):
        raise TypeError(f'"include" must be a list in config: {real_path}')

    merged: Dict[str, Any] = {}
    for inc in includes:
        inc_path = (real_path.parent / inc).resolve()
        inc_data = _load_config_file(inc_path, visited)
        merged = _deep_update(merged, inc_data)

    merged = _deep_update(merged, data)
    return merged


def _apply_overrides(base: Dict[str, Any], overrides: list[str]) -> Dict[str, Any]:
    if not overrides:
        return base
    updated = dict(base)
    for item in overrides:
        if '=' not in item:
            raise ValueError(f'Invalid override "{item}"; expected format key=value')
        key, value = item.split('=', 1)
        key = key.strip()
        value = yaml.safe_load(value)
        updated[key] = value
    return updated


config_args, _ = config_parser.parse_known_args()

config_defaults: Dict[str, Any] = {}
if config_args.config_path:
    config_path = Path(config_args.config_path)
    config_defaults = _load_config_file(config_path)
    config_defaults['_config_path'] = str(config_path)

config_defaults = _apply_overrides(config_defaults, config_args.config_overrides)

if config_defaults:
    # Only set defaults for recognised arguments
    valid_keys = {action.dest for action in parser._actions}
    filtered = {k: v for k, v in config_defaults.items() if k in valid_keys}
    parser.set_defaults(**filtered)

configs = parser.parse_args()
configs.config_path = config_args.config_path
configs.config_overrides = config_args.config_overrides
configs.config_loaded_path = config_defaults.get('_config_path')
