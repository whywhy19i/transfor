import numpy as np
import re
from params import configs
import random
import time
import os
import sys

from common_utils import strToSuffix


def _extract_scalar(value, dtype=float):
    if isinstance(value, np.ndarray):
        if value.shape == ():
            return dtype(value.item())
        return dtype(value)
    return dtype(value)


def _save_instance_metadata(meta_path, resource_info=None, job_move_info=None, worker_info=None):
    payload = {}

    if resource_info is not None:
        payload['enable_dynamic_resource'] = int(resource_info.get('enable_dynamic_resource', False))
        payload['num_dynamic_resources'] = int(resource_info.get('num_dynamic_resources', 0))
        payload['resource_init_positions'] = np.asarray(resource_info.get('resource_init_positions', []), dtype=int)
        payload['requires_resource'] = np.asarray(resource_info.get('requires_resource', []), dtype=bool)
        payload['resource_domains'] = np.asarray(resource_info.get('resource_domains', []), dtype=bool)
        payload['resource_move_base'] = float(resource_info.get('resource_move_base', 0.0))
        payload['resource_move_linear'] = float(resource_info.get('resource_move_linear', 0.0))
    else:
        payload['enable_dynamic_resource'] = 0
        payload['num_dynamic_resources'] = 0
        payload['resource_init_positions'] = np.asarray([], dtype=int)
        payload['requires_resource'] = np.asarray([], dtype=bool)
        payload['resource_domains'] = np.asarray([], dtype=bool)
        payload['resource_move_base'] = 0.0
        payload['resource_move_linear'] = 0.0

    if job_move_info is not None:
        payload['enable_job_movement'] = int(job_move_info.get('enable_job_movement', False))
        payload['job_move_base'] = float(job_move_info.get('job_move_base', 0.0))
        payload['job_move_linear'] = float(job_move_info.get('job_move_linear', 0.0))
    else:
        payload['enable_job_movement'] = 0
        payload['job_move_base'] = 0.0
        payload['job_move_linear'] = 0.0

    if worker_info is not None:
        payload['enable_worker_constraint'] = int(worker_info.get('enable_worker_constraint', False))
        payload['num_workers'] = int(worker_info.get('num_workers', 0))
        payload['worker_capability_matrix'] = np.asarray(
            worker_info.get('worker_capability_matrix', []), dtype=bool
        )
    else:
        payload['enable_worker_constraint'] = 0
        payload['num_workers'] = 0
        payload['worker_capability_matrix'] = np.asarray([], dtype=bool)

    np.savez(meta_path, **payload)


def _load_instance_metadata(meta_path):
    if not os.path.exists(meta_path):
        return {'resource_info': None, 'job_move_info': None}

    with np.load(meta_path, allow_pickle=True) as meta_npz:
        enable_dynamic = bool(int(meta_npz['enable_dynamic_resource']))

        resource_info = None
        if enable_dynamic:
            resource_info = {
                'enable_dynamic_resource': True,
                'num_dynamic_resources': int(meta_npz['num_dynamic_resources']),
                'resource_init_positions': np.asarray(meta_npz['resource_init_positions'], dtype=int),
                'requires_resource': np.asarray(meta_npz['requires_resource'], dtype=bool),
                'resource_domains': np.asarray(meta_npz['resource_domains'], dtype=bool),
                'resource_move_base': _extract_scalar(meta_npz['resource_move_base'], float),
                'resource_move_linear': _extract_scalar(meta_npz['resource_move_linear'], float),
            }

        enable_job_move = bool(int(meta_npz['enable_job_movement']))
        job_move_info = None
        if enable_job_move:
            job_move_info = {
                'enable_job_movement': True,
                'job_move_base': _extract_scalar(meta_npz['job_move_base'], float),
                'job_move_linear': _extract_scalar(meta_npz['job_move_linear'], float),
            }

        worker_info = None
        if 'enable_worker_constraint' in meta_npz and bool(int(meta_npz['enable_worker_constraint'])):
            worker_cap = np.asarray(meta_npz['worker_capability_matrix'], dtype=bool)
            worker_info = {
                'enable_worker_constraint': True,
                'num_workers': int(meta_npz['num_workers']) if 'num_workers' in meta_npz else worker_cap.shape[-2] if worker_cap.ndim >= 2 else worker_cap.shape[0],
                'worker_capability_matrix': worker_cap,
            }

    return {'resource_info': resource_info, 'job_move_info': job_move_info, 'worker_info': worker_info}


def assemble_metadata(meta_list):
    if not meta_list:
        return None, None

    resource_infos = []
    for meta in meta_list:
        if not meta or meta.get('resource_info') is None:
            resource_infos = None
            break
        resource_infos.append(meta['resource_info'])

    resource_payload = None
    if resource_infos:
        num_resources = resource_infos[0].get('num_dynamic_resources', 0)
        enable_dynamic = resource_infos[0].get('enable_dynamic_resource', False)
        resource_move_base = resource_infos[0].get('resource_move_base', 0.0)
        resource_move_linear = resource_infos[0].get('resource_move_linear', 0.0)

        init_positions = []
        requires_flags = []
        domains = []
        for info in resource_infos:
            init_positions.append(np.asarray(info.get('resource_init_positions', []), dtype=int))
            requires_flags.append(np.asarray(info.get('requires_resource', []), dtype=bool))
            domains.append(np.asarray(info.get('resource_domains', []), dtype=bool))

        if init_positions:
            try:
                resource_payload = {
                    'enable_dynamic_resource': enable_dynamic,
                    'num_dynamic_resources': num_resources,
                    'resource_init_positions': np.stack(init_positions, axis=0),
                    'requires_resource': np.stack(requires_flags, axis=0),
                    'resource_domains': np.stack(domains, axis=0),
                    'resource_move_base': resource_move_base,
                    'resource_move_linear': resource_move_linear,
                }
            except ValueError:
                resource_payload = None

    job_infos = []
    for meta in meta_list:
        if not meta:
            continue
        if meta.get('job_move_info') is not None:
            job_infos.append(meta['job_move_info'])

    job_move_payload = None
    if job_infos:
        job_move_payload = {
            'enable_job_movement': True,
            'job_move_base': job_infos[0].get('job_move_base', 0.0),
            'job_move_linear': job_infos[0].get('job_move_linear', 0.0),
        }

    return resource_payload, job_move_payload


def assemble_worker_metadata(meta_list):
    if not meta_list:
        return None

    worker_infos = []
    for meta in meta_list:
        info = meta.get('worker_info') if meta else None
        if info is None:
            worker_infos = None
            break
        worker_infos.append(info)

    if not worker_infos:
        return None

    num_workers = worker_infos[0].get('num_workers', 0)
    enable_worker = worker_infos[0].get('enable_worker_constraint', False)

    capability_stack = []
    for info in worker_infos:
        capability_stack.append(np.asarray(info.get('worker_capability_matrix', []), dtype=bool))

    try:
        capability_matrix = np.stack(capability_stack, axis=0)
    except ValueError:
        capability_matrix = None

    if capability_matrix is None:
        return None

    return {
        'enable_worker_constraint': enable_worker,
        'num_workers': num_workers,
        'worker_capability_matrix': capability_matrix,
    }


def SD2_instance_generator(config):
    """
    :param config: a package of parameters
    :return: a fjsp instance generated by SD2, with
        job_length : the number of operations in each job (shape [J])
        op_pt: the processing time matrix with shape [N, M],
                where op_pt[i,j] is the processing time of the ith operation
                on the jth machine or 0 if $O_i$ can not process on $M_j$
        op_per_mch : the average number of compatible machines of each operation
    """
    n_j = config.n_j
    n_m = config.n_m
    if config.op_per_job == 0:
        op_per_job = n_m
    else:
        op_per_job = config.op_per_job

    low = config.low
    high = config.high
    data_suffix = config.data_suffix

    op_per_mch_min = 1
    if data_suffix == "nf":
        op_per_mch_max = 1
    elif data_suffix == "mix":
        op_per_mch_max = n_m
    else:
        op_per_mch_min = config.op_per_mch_min
        op_per_mch_max = config.op_per_mch_max
    if op_per_mch_min < 1 or op_per_mch_max > n_m:
        print(f'Error from Instance Generation: [{op_per_mch_min},{op_per_mch_max}] '
              f'with num_mch : {n_m}')
        sys.exit()

    n_op = int(n_j * op_per_job)
    job_length = np.full(shape=(n_j,), fill_value=op_per_job, dtype=int)
    op_use_mch = np.random.randint(low=op_per_mch_min, high=op_per_mch_max + 1,
                                   size=n_op)

    op_per_mch = np.mean(op_use_mch)
    op_pt = np.random.randint(low=low, high=high + 1, size=(n_op, n_m))

    for row in range(op_pt.shape[0]):
        mch_num = int(op_use_mch[row])
        if mch_num < n_m:
            inf_pos = np.random.choice(np.arange(0, n_m), n_m - mch_num, replace=False)
            op_pt[row][inf_pos] = 0

    return job_length, op_pt, op_per_mch


def matrix_to_text(job_length, op_pt, op_per_mch):
    """
        Convert matrix form of the data into test form
    :param job_length: the number of operations in each job (shape [J])
    :param op_pt: the processing time matrix with shape [N, M],
                where op_pt[i,j] is the processing time of the ith operation
                on the jth machine or 0 if $O_i$ can not process on $M_j$
    :param op_per_mch: the average number of compatible machines of each operation
    :return: the standard text form of the instance
    """
    n_j = job_length.shape[0]
    n_op, n_m = op_pt.shape
    text = [f'{n_j}\t{n_m}\t{op_per_mch}']

    op_idx = 0
    for j in range(n_j):
        line = f'{job_length[j]}'
        for _ in range(job_length[j]):
            use_mch = np.where(op_pt[op_idx] != 0)[0]
            line = line + ' ' + str(use_mch.shape[0])
            for k in use_mch:
                line = line + ' ' + str(k + 1) + ' ' + str(op_pt[op_idx][k])
            op_idx += 1

        text.append(line)

    return text


def text_to_matrix(text):
    """
            Convert text form of the data into matrix form
    :param text: the standard text form of the instance
    :return:  the matrix form of the instance
            job_length: the number of operations in each job (shape [J])
            op_pt: the processing time matrix with shape [N, M],
                where op_pt[i,j] is the processing time of the ith operation
                on the jth machine or 0 if $O_i$ can not process on $M_j$
    """
    n_j = int(re.findall(r'\d+\.?\d*', text[0])[0])
    n_m = int(re.findall(r'\d+\.?\d*', text[0])[1])

    job_length = np.zeros(n_j, dtype='int32')
    op_pt = []

    for i in range(n_j):
        content = np.array([int(s) for s in re.findall(r'\d+\.?\d*', text[i + 1])])
        job_length[i] = content[0]

        idx = 1
        for j in range(content[0]):
            op_pt_row = np.zeros(n_m, dtype='int32')
            mch_num = content[idx]
            next_idx = idx + 2 * mch_num + 1
            for k in range(mch_num):
                mch_idx = content[idx + 2 * k + 1]
                pt = content[idx + 2 * k + 2]
                op_pt_row[mch_idx - 1] = pt

            idx = next_idx
            op_pt.append(op_pt_row)

    op_pt = np.array(op_pt)

    return job_length, op_pt


def load_data_from_files(directory):
    """Load all instance files within *directory* along with optional metadata."""

    if not os.path.exists(directory):
        return [], [], []

    dataset_job_length = []
    dataset_op_pt = []
    dataset_meta = []

    for root, dirs, files in os.walk(directory):
        fj_files = [f for f in files if f.lower().endswith('.fjs')]
        fj_files.sort(key=lambda s: int(re.findall("\d+", s)[0]))
        fj_files.sort(key=lambda s: int(re.findall("\d+", s)[-1]))
        for f in fj_files:
            file_path = os.path.join(root, f)
            with open(file_path, 'r') as fh:
                g = fh.readlines()

            job_length, op_pt = text_to_matrix(g)
            dataset_job_length.append(job_length)
            dataset_op_pt.append(op_pt)

            base_name, _ = os.path.splitext(file_path)
            meta_path = base_name + '.meta.npz'
            dataset_meta.append(_load_instance_metadata(meta_path))

    return dataset_job_length, dataset_op_pt, dataset_meta


def pack_data_from_config(data_source, test_data):
    """
        load multiple data (specified by the variable 'test_data')
        of the specified data source.
    :param data_source: the source of data (SD1/SD2/BenchData)
    :param test_data: the list of data's name
    :return: a list of data (matrix form) and its name
    """
    data_list = []
    for data_name in test_data:
        data_path = f'./data/{data_source}/{data_name}'
        data_list.append((load_data_from_files(data_path), data_name))
    return data_list


def build_dynamic_resource_payload(job_length_list, op_pt_list, config, seed=None):
    """Generate dynamic-resource metadata for a batch of instances.

    Roughly 40%-50% of operations will require a resource. Randomness is
    controlled via ``seed`` for reproducibility across runs.
    """

    enable_resource = (getattr(config, 'enable_dynamic_resource', False) or
                       getattr(config, 'action_mode', 'jm') != 'jm')
    enable_job_move = getattr(config, 'enable_job_movement', False)

    if not (enable_resource or enable_job_move):
        return None, None

    rng = np.random.default_rng(seed)
    envs = len(job_length_list)
    if envs == 0:
        return None, None

    # Determine resource settings
    num_resources = getattr(config, 'num_dynamic_resources', 0)
    num_machines = op_pt_list[0].shape[1]
    if enable_resource and num_resources <= 0:
        num_resources = min(3, max(1, num_machines // 2))

    base_positions = getattr(config, 'resource_init_positions', [])
    base_positions = np.asarray(base_positions, dtype=int) if len(base_positions) > 0 else None

    resource_init_positions = np.zeros((envs, num_resources), dtype=int) if num_resources > 0 else np.zeros((envs, 0), dtype=int)
    if num_resources > 0:
        if base_positions is not None and base_positions.size > 0:
            tiled = np.resize(base_positions, num_resources)
            for env_idx in range(envs):
                resource_init_positions[env_idx] = tiled % max(1, num_machines)
        else:
            for env_idx in range(envs):
                for res_id in range(num_resources):
                    resource_init_positions[env_idx, res_id] = int(res_id * num_machines / max(1, num_resources))

    requires_resource = []
    resource_domains = []
    for env_idx in range(envs):
        num_ops = op_pt_list[env_idx].shape[0]
        mask = np.zeros(num_ops, dtype=bool)
        if enable_resource and num_ops > 0:
            target_ratio = rng.uniform(0.4, 0.5)
            count = max(1, int(round(target_ratio * num_ops)))
            chosen = rng.choice(num_ops, size=count, replace=False)
            mask[chosen] = True
        requires_resource.append(mask)

        if num_resources > 0:
            domains = np.ones((num_ops, num_resources), dtype=bool)
        else:
            domains = np.zeros((num_ops, 0), dtype=bool)
        resource_domains.append(domains)

    requires_resource = np.stack(requires_resource, axis=0)
    resource_domains = np.stack(resource_domains, axis=0)

    resource_info = None
    if enable_resource:
        resource_info = {
            'enable_dynamic_resource': True,
            'num_dynamic_resources': num_resources,
            'resource_init_positions': resource_init_positions,
            'requires_resource': requires_resource,
            'resource_domains': resource_domains,
            'resource_move_base': getattr(config, 'resource_move_base', 0.0),
            'resource_move_linear': getattr(config, 'resource_move_linear', 0.0),
        }

    job_move_info = None
    if enable_job_move:
        job_move_info = {
            'enable_job_movement': True,
            'job_move_base': getattr(config, 'job_move_base', 0.0),
            'job_move_linear': getattr(config, 'job_move_linear', 0.0),
        }

    return resource_info, job_move_info


def build_worker_payload(job_length_list, op_pt_list, config, seed=None):
    """Generate worker capability metadata compatible with the dual-resource baseline."""

    if not getattr(config, 'enable_worker_constraint', False):
        return None

    envs = len(job_length_list)
    if envs == 0:
        return None

    num_machines = op_pt_list[0].shape[1]
    num_workers = getattr(config, 'num_workers', 0)
    if num_workers <= 0:
        num_workers = num_machines

    density = getattr(config, 'worker_skill_density', 0.4)
    density = max(0.0, min(1.0, density))
    machines_per_worker = int(round(density * num_machines))
    machines_per_worker = max(1, min(num_machines, machines_per_worker))

    rng_seed = seed if seed is not None else getattr(config, 'worker_random_seed', 0)
    rng = np.random.default_rng(rng_seed)

    capability = np.zeros((envs, num_workers, num_machines), dtype=bool)
    for env_idx in range(envs):
        for worker_idx in range(num_workers):
            if machines_per_worker >= num_machines:
                machines = np.arange(num_machines)
            else:
                machines = rng.choice(num_machines, size=machines_per_worker, replace=False)
            capability[env_idx, worker_idx, machines] = True

        # Ensure each worker can operate at least one machine
        for worker_idx in range(num_workers):
            if not capability[env_idx, worker_idx].any():
                machine = rng.integers(0, num_machines)
                capability[env_idx, worker_idx, machine] = True

        # Ensure each machine has at least one capable worker
        for machine_idx in range(num_machines):
            if not capability[env_idx, :, machine_idx].any():
                worker_idx = rng.integers(0, num_workers)
                capability[env_idx, worker_idx, machine_idx] = True

    return {
        'enable_worker_constraint': True,
        'num_workers': num_workers,
        'worker_capability_matrix': capability,
    }


def generate_data_to_files(seed, directory, config):
    """
        Generate data and save it to the specified directory
    :param seed: seed for data generation
    :param directory: the directory for saving files
    :param config: other parameters related to data generation
    """
    n_j = config.n_j
    n_m = config.n_m
    source = config.data_source
    batch_size = config.data_size
    data_suffix = config.data_suffix

    suffix = strToSuffix(data_suffix)
    low = config.low
    high = config.high

    filename = '{}x{}{}'.format(n_j, n_m, suffix)
    np.random.seed(seed)
    random.seed(seed)

    print("-" * 25 + "Data Setting" + "-" * 25)
    print(f"seed : {seed}")
    print(f"data size : {batch_size}")
    print(f"data source: {source}")
    print(f"filename : {filename}")
    print(f"processing time : [{low},{high}]")
    print(f"mode : {data_suffix}")
    print("-" * 50)

    path = directory + filename

    if (not os.path.exists(path)) or config.cover_data_flag:
        if not os.path.exists(path):
            os.makedirs(path)

        for idx in range(batch_size):
            if source == 'SD2':
                job_length, op_pt, op_per_mch = SD2_instance_generator(config=config)

                lines_doc = matrix_to_text(job_length, op_pt, op_per_mch)

                instance_name = filename + '_{}'.format(str.zfill(str(idx + 1), 3))
                instance_path = os.path.join(path, instance_name + '.fjs')

                with open(instance_path, 'w') as doc:
                    for line in lines_doc:
                        print(line, file=doc)

                resource_meta = None
                job_move_meta = None

                should_record = (getattr(config, 'enable_dynamic_resource', False) or
                                  getattr(config, 'enable_job_movement', False) or
                                  getattr(config, 'action_mode', 'jm') != 'jm')

                if should_record:
                    seed_offset = getattr(config, 'seed_datagen', seed) + idx
                    res_info, job_info = build_dynamic_resource_payload([job_length], [op_pt], config,
                                                                        seed=seed_offset)

                    if res_info is not None:
                        resource_meta = {
                            'enable_dynamic_resource': res_info.get('enable_dynamic_resource', False),
                            'num_dynamic_resources': int(res_info.get('num_dynamic_resources', 0)),
                            'resource_init_positions': np.asarray(
                                res_info.get('resource_init_positions', []), dtype=int)[0],
                            'requires_resource': np.asarray(
                                res_info.get('requires_resource', []), dtype=bool)[0],
                            'resource_domains': np.asarray(
                                res_info.get('resource_domains', []), dtype=bool)[0],
                            'resource_move_base': res_info.get('resource_move_base', 0.0),
                            'resource_move_linear': res_info.get('resource_move_linear', 0.0),
                        }

                    if job_info is not None:
                        job_move_meta = {
                            'enable_job_movement': job_info.get('enable_job_movement', False),
                            'job_move_base': job_info.get('job_move_base', 0.0),
                            'job_move_linear': job_info.get('job_move_linear', 0.0),
                        }

                    if resource_meta is not None or job_move_meta is not None:
                        meta_path = os.path.join(path, instance_name + '.meta.npz')
                        _save_instance_metadata(meta_path, resource_meta, job_move_meta)
    else:
        print("the data already exists...")


class CaseGenerator:
    """

        the generator of SD1 data (imported from "songwenas12/fjsp-drl"),
        used for generating training instances

        Remark: the validation and testing intances of SD1 data are
        imported from "songwenas12/fjsp-drl"
    """

    def __init__(self, job_init, num_mas, opes_per_job_min, opes_per_job_max, nums_ope=None, path='./  ',
                 flag_same_opes=True, flag_doc=False):
        # n_i
        self.str_time = time.strftime("%Y%m%d_%H%M%S", time.localtime(time.time()))
        if nums_ope is None:
            nums_ope = []
        self.flag_doc = flag_doc  # Whether save the instance to a file
        self.flag_same_opes = flag_same_opes
        self.nums_ope = nums_ope
        self.path = path  # Instance save path (relative path)
        self.job_init = job_init
        self.num_mas = num_mas

        self.mas_per_ope_min = 1  # The minimum number of machines that can process an operation
        self.mas_per_ope_max = num_mas

        self.opes_per_job_min = opes_per_job_min  # The minimum number of operations for a job
        self.opes_per_job_max = opes_per_job_max

        self.proctime_per_ope_min = 1  # Minimum average processing time
        self.proctime_per_ope_max = 20

        self.proctime_dev = 0.2

    def get_case(self, idx=0):
        """
        Generate FJSP instance
        :param idx: The instance number
        """
        self.num_jobs = self.job_init
        if not self.flag_same_opes:
            self.nums_ope = [random.randint(self.opes_per_job_min, self.opes_per_job_max) for _ in range(self.num_jobs)]
        self.num_opes = sum(self.nums_ope)
        self.nums_option = [random.randint(self.mas_per_ope_min, self.mas_per_ope_max) for _ in range(self.num_opes)]
        self.num_options = sum(self.nums_option)

        self.ope_ma = []
        for val in self.nums_option:
            self.ope_ma = self.ope_ma + sorted(random.sample(range(1, self.num_mas + 1), val))
        self.proc_time = []

        self.proc_times_mean = [random.randint(self.proctime_per_ope_min, self.proctime_per_ope_max) for _ in
                                range(self.num_opes)]
        for i in range(len(self.nums_option)):
            low_bound = max(self.proctime_per_ope_min, round(self.proc_times_mean[i] * (1 - self.proctime_dev)))
            high_bound = min(self.proctime_per_ope_max, round(self.proc_times_mean[i] * (1 + self.proctime_dev)))
            proc_time_ope = [random.randint(low_bound, high_bound) for _ in range(self.nums_option[i])]
            self.proc_time = self.proc_time + proc_time_ope

        self.num_ope_biass = [sum(self.nums_ope[0:i]) for i in range(self.num_jobs)]
        self.num_ma_biass = [sum(self.nums_option[0:i]) for i in range(self.num_opes)]
        line0 = '{0}\t{1}\t{2}\n'.format(self.num_jobs, self.num_mas, self.num_options / self.num_opes)
        lines_doc = []
        lines_doc.append('{0}\t{1}\t{2}'.format(self.num_jobs, self.num_mas, self.num_options / self.num_opes))
        for i in range(self.num_jobs):
            flag = 0
            flag_time = 0
            flag_new_ope = 1
            idx_ope = -1
            idx_ma = 0
            line = []
            option_max = sum(self.nums_option[self.num_ope_biass[i]:(self.num_ope_biass[i] + self.nums_ope[i])])
            idx_option = 0
            while True:
                if flag == 0:
                    line.append(self.nums_ope[i])
                    flag += 1
                elif flag == flag_new_ope:
                    idx_ope += 1
                    idx_ma = 0
                    flag_new_ope += self.nums_option[self.num_ope_biass[i] + idx_ope] * 2 + 1
                    line.append(self.nums_option[self.num_ope_biass[i] + idx_ope])
                    flag += 1
                elif flag_time == 0:
                    line.append(self.ope_ma[self.num_ma_biass[self.num_ope_biass[i] + idx_ope] + idx_ma])
                    flag += 1
                    flag_time = 1
                else:
                    line.append(self.proc_time[self.num_ma_biass[self.num_ope_biass[i] + idx_ope] + idx_ma])
                    flag += 1
                    flag_time = 0
                    idx_option += 1
                    idx_ma += 1
                if idx_option == option_max:
                    str_line = " ".join([str(val) for val in line])
                    lines_doc.append(str_line)
                    break
        job_length, op_pt = text_to_matrix(lines_doc)
        if self.flag_doc:
            if not os.path.exists(self.path):
                os.makedirs(self.path)
            # doc = open(
            #     self.path + '/' + '{0}x{1}_{2}.fjs'.format(self.num_jobs, self.num_mas, str.zfill(str(idx + 1), 3)),
            #     'w')
            doc = open(self.path + f'/{self.str_time}.txt', 'a')
            # doc = open(self.path + f'/ours.txt', 'a')
            for i in range(len(lines_doc)):
                print(lines_doc[i], file=doc)
            doc.close()

        return job_length, op_pt, self.num_options / self.num_opes


def main():
    if configs.data_type == 'test':
        generate_data_to_files(configs.seed_datagen,
                                   f'./data/{configs.data_source}/',
                               configs)
    elif configs.data_type == 'vali':
        # generate validation instances
        generate_data_to_files(configs.seed_train_vali_datagen,
                                   f'./data/data_train_vali/{configs.data_source}/',
                               configs)
    else:
        print(f'Error from Instance Generation: incorrect data type {configs.data_type}')
        sys.exit()


if __name__ == '__main__':
    main()
    print("success!")
