from ortools.sat.python import cp_model
import numpy as np
import time
import os
from tqdm import tqdm
import sys
from params import configs
from data_utils import pack_data_from_config, build_dynamic_resource_payload
import collections

os.environ["CUDA_VISIBLE_DEVICES"] = configs.device_id


def solve_instances(config):
    """
        Solve 'test_data' from 'data_source' using OR-Tools
        with time limits 'max_solve_time' for each instance,
        and save the result to './or_solution/{data_source}'
    :param config: a package of parameters
    :return:
    """
    # p = psutil.Process()
    # p.cpu_affinity(range(config.low, config.high))

    if not os.path.exists(f'./or_solution/{config.data_source}'):
        os.makedirs(f'./or_solution/{config.data_source}')

    data_list = pack_data_from_config(config.data_source, config.test_data)

    save_direc = f'./or_solution/{config.data_source}'
    if not os.path.exists(save_direc):
        os.makedirs(save_direc)

    for data in data_list:
        dataset = data[0]
        data_name = data[1]
        save_path = save_direc + f'/solution_{data_name}.npy'
        save_subpath = save_direc + f'/{data_name}'

        if not os.path.exists(save_subpath):
            os.makedirs(save_subpath)

        if (not os.path.exists(save_path)) or config.cover_flag:
            print("-" * 25 + "Solve Setting" + "-" * 25)
            print(f"solve data name : {data_name}")
            print(f"path : ./data/{config.data_source}/{data_name}")

            # Clear existing individual solution files if cover_flag is True
            if config.cover_flag and os.path.exists(save_subpath):
                import shutil
                shutil.rmtree(save_subpath)
                os.makedirs(save_subpath)
                print("Cleared existing solution files for recomputation.")

            # search for the start index
            for root, dirs, files in os.walk(save_subpath):
                index = len([int(f.split("_")[-1][:-4]) for f in files])

            print(f"left instances: dataset[{index}, {len(dataset[0])})")
            for k in tqdm(range(index, len(dataset[0])), file=sys.stdout, desc="progress", colour='blue'):
                job_len = dataset[0][k]
                op_pt = dataset[1][k]
                meta_entry = dataset[2][k] if len(dataset) > 2 else None

                single_res_info = None
                job_move_meta = None

                if meta_entry:
                    res_meta = meta_entry.get('resource_info')
                    if res_meta is not None:
                        single_res_info = {
                            'enable_dynamic_resource': res_meta.get('enable_dynamic_resource', False),
                            'num_dynamic_resources': int(res_meta.get('num_dynamic_resources', 0)),
                            'resource_move_base': res_meta.get('resource_move_base', 0.0),
                            'resource_move_linear': res_meta.get('resource_move_linear', 0.0),
                            'resource_init_positions': np.asarray(res_meta.get('resource_init_positions', []),
                                                                  dtype=int),
                            'requires_resource': np.asarray(res_meta.get('requires_resource', []), dtype=bool),
                            'resource_domains': np.asarray(res_meta.get('resource_domains', []), dtype=bool),
                        }

                    job_meta_entry = meta_entry.get('job_move_info')
                    if job_meta_entry is not None:
                        job_move_meta = {
                            'enable_job_movement': job_meta_entry.get('enable_job_movement', False),
                            'job_move_base': job_meta_entry.get('job_move_base', 0.0),
                            'job_move_linear': job_meta_entry.get('job_move_linear', 0.0),
                        }

                if single_res_info is None or job_move_meta is None:
                    job_list = [job_len]
                    op_list = [op_pt]
                    res_info, job_info = build_dynamic_resource_payload(job_list, op_list, config,
                                                                         seed=getattr(config, 'seed_test', 0) + k)

                    if single_res_info is None and res_info is not None:
                        single_res_info = {
                            'enable_dynamic_resource': res_info.get('enable_dynamic_resource', False),
                            'num_dynamic_resources': int(res_info.get('num_dynamic_resources', 0)),
                            'resource_move_base': res_info.get('resource_move_base', 0.0),
                            'resource_move_linear': res_info.get('resource_move_linear', 0.0),
                            'resource_init_positions': np.asarray(res_info.get('resource_init_positions', []),
                                                                  dtype=int)[0],
                            'requires_resource': np.asarray(res_info.get('requires_resource', []), dtype=bool)[0],
                            'resource_domains': np.asarray(res_info.get('resource_domains', []), dtype=bool)[0],
                        }

                    if job_move_meta is None:
                        job_move_meta = {
                            'enable_job_movement': getattr(config, 'enable_job_movement', False),
                            'job_move_base': getattr(config, 'job_move_base', 0.0),
                            'job_move_linear': getattr(config, 'job_move_linear', 0.0),
                        }
                        if job_info is not None:
                            job_move_meta['enable_job_movement'] = job_info.get('enable_job_movement',
                                                                                job_move_meta['enable_job_movement'])
                            job_move_meta['job_move_base'] = job_info.get('job_move_base',
                                                                          job_move_meta['job_move_base'])
                            job_move_meta['job_move_linear'] = job_info.get('job_move_linear',
                                                                            job_move_meta['job_move_linear'])

                jobs, num_machines, resource_meta, job_meta = matrix_to_the_format_for_solving(
                    job_len,
                    op_pt,
                    resource_info=single_res_info,
                    job_move_info=job_move_meta)

                solver_workers = getattr(config, 'or_tools_workers', 1)
                solver_conflict_cap = getattr(config, 'or_tools_conflict_cap', 0)

                solution, solveTime = fjsp_solver(jobs=jobs,
                                                  num_machines=num_machines,
                                                  time_limits=config.max_solve_time,
                                                  resource_meta=resource_meta,
                                                  job_meta=job_meta,
                                                  max_workers=solver_workers,
                                                  conflict_limit=solver_conflict_cap)
                tqdm.write(
                    f"Instance {k + 1}, solution:{solution}, solveTime:{solveTime}, systemtime:{time.strftime('%m-%d %H:%M:%S')}")
                np.save(save_subpath + f'/solution_{data_name}_{str.zfill(str(k + 1), 3)}.npy',
                        np.array([solution, solveTime]))

            print("load results...")
            results = []
            for i in range(len(dataset[0])):
                solve_msg = np.load(save_subpath + f'/solution_{data_name}_{str.zfill(str(i + 1), 3)}.npy')
                results.append(solve_msg)

            np.save(save_path, np.array(results))
            print("successfully save results...")


def matrix_to_the_format_for_solving(job_length, op_pt, resource_info=None, job_move_info=None):
    """Convert instance matrices into OR-Tools friendly structures."""

    num_ops, num_machines = op_pt.shape
    num_jobs = job_length.shape[0]

    jobs = []
    op_idx = 0

    requires_resource = None
    resource_domains = None
    num_resources = 0
    resource_init_positions = []
    resource_move_base = 0.0
    resource_move_linear = 0.0

    if resource_info is not None:
        requires_resource = resource_info.get('requires_resource')
        resource_domains = resource_info.get('resource_domains')
        num_resources = int(resource_info.get('num_dynamic_resources', 0))
        resource_init_positions = resource_info.get('resource_init_positions', [])
        resource_move_base = float(resource_info.get('resource_move_base', 0.0))
        resource_move_linear = float(resource_info.get('resource_move_linear', 0.0))

        if isinstance(resource_init_positions, np.ndarray):
            resource_init_positions = resource_init_positions.tolist()

        if requires_resource is not None and isinstance(requires_resource, np.ndarray):
            requires_resource = requires_resource.tolist()

        if resource_domains is not None and isinstance(resource_domains, np.ndarray):
            resource_domains = resource_domains.tolist()

    for j in range(num_jobs):
        job_msg = []
        for k in range(job_length[j]):
            able_mchs = np.where(op_pt[op_idx] != 0)[0]
            op_alternatives = []

            for mch in able_mchs:
                duration = int(op_pt[op_idx, mch])

                if requires_resource is not None and requires_resource[op_idx]:
                    domain = resource_domains[op_idx] if resource_domains is not None else []
                    feasible_resources = [idx for idx, flag in enumerate(domain) if flag]

                    if not feasible_resources:
                        raise ValueError('Operation requires resource but no feasible resource provided.')

                    for res_id in feasible_resources:
                        op_alternatives.append({
                            'duration': duration,
                            'machine': int(mch),
                            'resource': int(res_id),
                        })
                else:
                    op_alternatives.append({
                        'duration': duration,
                        'machine': int(mch),
                        'resource': -1,
                    })

            job_msg.append(op_alternatives)
            op_idx += 1
        jobs.append(job_msg)

    resource_meta = {
        'num_resources': num_resources,
        'resource_init_positions': resource_init_positions,
        'resource_move_base': resource_move_base,
        'resource_move_linear': resource_move_linear,
    }

    job_move_meta = {
        'enable_job_movement': False,
        'job_move_base': 0.0,
        'job_move_linear': 0.0,
    }

    if job_move_info is not None:
        job_move_meta['enable_job_movement'] = bool(job_move_info.get('enable_job_movement', False))
        job_move_meta['job_move_base'] = float(job_move_info.get('job_move_base', 0.0))
        job_move_meta['job_move_linear'] = float(job_move_info.get('job_move_linear', 0.0))

    return jobs, num_machines, resource_meta, job_move_meta


def fjsp_solver(jobs, num_machines, time_limits, resource_meta=None, job_meta=None,
                max_workers=1, conflict_limit=0):
    """Solve an instance of the (dynamic) flexible job shop with OR-Tools.

    Args:
        jobs: nested list ``jobs[job_id][task_id]``. Each task entry is a list of
            dictionaries of the form ``{"duration": int, "machine": int, "resource": int}``.
            ``resource`` is ``-1`` when the operation does not require an extra resource.
        num_machines: number of manufacturing machines.
        time_limits: max solve time in seconds.
        resource_meta: optional dict describing auxiliary resources (count, initial
            locations, and travel-time parameters).
        max_workers: upper bound on CP-SAT worker threads.
        conflict_limit: optional cap on the number of conflicts before aborting the search.
    Returns:
        Tuple ``(objective, wall_time)``.
    """

    num_jobs = len(jobs)
    all_jobs = range(num_jobs)

    all_machines = range(num_machines)

    num_resources = 0
    resource_init_positions = []
    resource_move_base = 0.0
    resource_move_linear = 0.0

    if resource_meta is not None:
        num_resources = int(resource_meta.get('num_resources', 0))
        resource_init_positions = resource_meta.get('resource_init_positions', [])
        resource_move_base = float(resource_meta.get('resource_move_base', 0.0))
        resource_move_linear = float(resource_meta.get('resource_move_linear', 0.0))

        if isinstance(resource_init_positions, np.ndarray):
            resource_init_positions = resource_init_positions.tolist()

    job_move_enabled = False
    job_move_base = 0.0
    job_move_linear = 0.0

    if job_meta is not None:
        job_move_enabled = bool(job_meta.get('enable_job_movement', False))
        job_move_base = float(job_meta.get('job_move_base', 0.0))
        job_move_linear = float(job_meta.get('job_move_linear', 0.0))

    def travel_time(mch_from, mch_to):
        if num_resources <= 0:
            return 0
        return int(round(resource_move_base + resource_move_linear * abs(mch_from - mch_to)))

    # Model the flexible jobshop problem.
    model = cp_model.CpModel()

    horizon = 0
    for job in jobs:
        for task in job:
            max_task_duration = 0
            for alternative in task:
                duration = alternative['duration'] if isinstance(alternative, dict) else alternative[0]
                max_task_duration = max(max_task_duration, duration)
            horizon += max_task_duration

    if num_resources > 0 and num_machines > 0:
        max_travel = travel_time(0, num_machines - 1)
        total_tasks = sum(len(job) for job in jobs)
        horizon += max_travel * total_tasks

    if job_move_enabled and num_machines > 0:
        max_job_move = job_move_base + job_move_linear * (num_machines - 1)
        max_job_move_int = int(round(max_job_move))
        if max_job_move_int > 0:
            total_transitions = sum(max(len(job) - 1, 0) for job in jobs)
            horizon += max_job_move_int * total_transitions

    # print('Horizon = %i' % horizon)

    # Global storage of variables.
    intervals_per_resources = collections.defaultdict(list)
    resource_tasks = collections.defaultdict(list)
    starts = {}  # indexed by (job_id, task_id).
    presences = {}  # indexed by (job_id, task_id, alt_id).
    job_ends = []

    # Scan the jobs and create the relevant variables and intervals.
    for job_id in all_jobs:
        job = jobs[job_id]
        num_tasks = len(job)
        previous_end = None

        job_alt_vars = []

        for task_id in range(num_tasks):
            task = job[task_id]

            alt_var_list = []

            first_duration = task[0]['duration'] if isinstance(task[0], dict) else task[0][0]
            min_duration = first_duration
            max_duration = first_duration

            num_alternatives = len(task)
            all_alternatives = range(num_alternatives)

            for alt_id in range(1, num_alternatives):
                alt_duration = task[alt_id]['duration'] if isinstance(task[alt_id], dict) else task[alt_id][0]
                min_duration = min(min_duration, alt_duration)
                max_duration = max(max_duration, alt_duration)

            # Create main interval for the task.
            suffix_name = '_j%i_t%i' % (job_id, task_id)
            start = model.NewIntVar(0, horizon, 'start' + suffix_name)
            duration = model.NewIntVar(min_duration, max_duration,
                                       'duration' + suffix_name)
            end = model.NewIntVar(0, horizon, 'end' + suffix_name)
            interval = model.NewIntervalVar(start, duration, end,
                                            'interval' + suffix_name)

            # Store the start for the solution.
            starts[(job_id, task_id)] = start

            # Add precedence with previous task in the same job.
            if previous_end is not None:
                model.Add(start >= previous_end)
            previous_end = end

            # Create alternative intervals.
            if num_alternatives > 1:
                l_presences = []
                for alt_id in all_alternatives:
                    alt_suffix = '_j%i_t%i_a%i' % (job_id, task_id, alt_id)
                    alt = task[alt_id]
                    l_presence = model.NewBoolVar('presence' + alt_suffix)
                    l_start = model.NewIntVar(0, horizon, 'start' + alt_suffix)
                    l_duration = alt['duration']
                    l_end = model.NewIntVar(0, horizon, 'end' + alt_suffix)
                    l_interval = model.NewOptionalIntervalVar(
                        l_start, l_duration, l_end, l_presence,
                        'interval' + alt_suffix)
                    l_presences.append(l_presence)

                    model.Add(start == l_start).OnlyEnforceIf(l_presence)
                    model.Add(duration == l_duration).OnlyEnforceIf(l_presence)
                    model.Add(end == l_end).OnlyEnforceIf(l_presence)

                    intervals_per_resources[alt['machine']].append(l_interval)

                    alt_entry = {
                        'presence': l_presence,
                        'start': l_start,
                        'end': l_end,
                        'machine': alt['machine'],
                        'duration': l_duration,
                    }
                    alt_var_list.append(alt_entry)

                    if alt.get('resource', -1) >= 0 and num_resources > 0:
                        res_id = alt['resource']
                        res_interval = model.NewOptionalIntervalVar(
                            l_start, l_duration, l_end, l_presence,
                            f'resource_interval_j{job_id}_t{task_id}_a{alt_id}_r{res_id}')
                        alt_entry['resource_interval'] = res_interval
                        resource_tasks[res_id].append(alt_entry)

                    presences[(job_id, task_id, alt_id)] = l_presence

                model.AddExactlyOne(l_presences)
            else:
                alt = task[0]
                intervals_per_resources[alt['machine']].append(interval)
                presence_const = model.NewBoolVar(f'presence_j{job_id}_t{task_id}')
                model.Add(presence_const == 1)
                presences[(job_id, task_id, 0)] = presence_const
                model.Add(duration == alt['duration'])

                alt_entry = {
                    'presence': presence_const,
                    'start': start,
                    'end': end,
                    'machine': alt['machine'],
                    'duration': alt['duration'],
                }
                alt_var_list.append(alt_entry)

                if alt.get('resource', -1) >= 0 and num_resources > 0:
                    res_id = alt['resource']
                    res_interval = model.NewIntervalVar(start, alt['duration'], end,
                                                        f'resource_interval_j{job_id}_t{task_id}_r{res_id}')
                    alt_entry['resource_interval'] = res_interval
                    resource_tasks[res_id].append(alt_entry)

            job_alt_vars.append(alt_var_list)

        job_ends.append(previous_end)

        if job_move_enabled and (job_move_base != 0.0 or job_move_linear != 0.0):
            for task_id in range(num_tasks - 1):
                prev_alts = job_alt_vars[task_id]
                next_alts = job_alt_vars[task_id + 1]

                for alt_prev in prev_alts:
                    mch_prev = alt_prev['machine']
                    if mch_prev < 0:
                        continue

                    for alt_next in next_alts:
                        mch_next = alt_next['machine']
                        if mch_next < 0:
                            continue

                        move_time = job_move_base + job_move_linear * abs(mch_prev - mch_next)
                        move_time_int = int(round(move_time))
                        if move_time_int <= 0:
                            continue

                        model.Add(alt_next['start'] >= alt_prev['end'] + move_time_int).OnlyEnforceIf(
                            [alt_prev['presence'], alt_next['presence']])

    # Create machines constraints.
    for machine_id in all_machines:
        intervals = intervals_per_resources[machine_id]
        if len(intervals) > 1:
            model.AddNoOverlap(intervals)

    # Resource sequencing with travel times.
    if num_resources > 0:
        for res_id in range(num_resources):
            tasks = resource_tasks[res_id]
            if not tasks:
                continue

            init_pos = 0
            if resource_init_positions:
                if isinstance(resource_init_positions, list) and len(resource_init_positions) > res_id:
                    init_pos = resource_init_positions[res_id]
                elif isinstance(resource_init_positions, int):
                    init_pos = resource_init_positions

            for entry in tasks:
                travel_from_init = travel_time(init_pos, entry['machine'])
                model.Add(entry['start'] >= travel_from_init).OnlyEnforceIf(entry['presence'])

            for i in range(len(tasks)):
                for j in range(i + 1, len(tasks)):
                    task_i = tasks[i]
                    task_j = tasks[j]

                    order_ij = model.NewBoolVar(f'res{res_id}_i{i}_before_j{j}')
                    order_ji = model.NewBoolVar(f'res{res_id}_j{j}_before_i{i}')

                    model.Add(order_ij + order_ji <= 1)
                    model.Add(order_ij <= task_i['presence'])
                    model.Add(order_ij <= task_j['presence'])
                    model.Add(order_ji <= task_i['presence'])
                    model.Add(order_ji <= task_j['presence'])
                    model.Add(order_ij + order_ji >= task_i['presence'] + task_j['presence'] - 1)

                    setup_ij = travel_time(task_i['machine'], task_j['machine'])
                    setup_ji = travel_time(task_j['machine'], task_i['machine'])

                    model.Add(task_j['start'] >= task_i['end'] + setup_ij).OnlyEnforceIf(order_ij)
                    model.Add(task_i['start'] >= task_j['end'] + setup_ji).OnlyEnforceIf(order_ji)

    # Makespan objective
    makespan = model.NewIntVar(0, horizon, 'makespan')
    model.AddMaxEquality(makespan, job_ends)
    model.Minimize(makespan)

    # Solve model.
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limits
    # Clamp worker threads so CP-SAT cannot saturate all CPU cores by default.
    solver.parameters.num_search_workers = max(1, int(max_workers))
    if int(conflict_limit) > 0:
        solver.parameters.max_number_of_conflicts = int(conflict_limit)
    solution_printer = SolutionPrinter()

    total1 = time.time()
    status = solver.Solve(model, solution_printer)
    total2 = time.time()

    return solver.ObjectiveValue(), total2 - total1

    # Print final solution.
    # for job_id in all_jobs:
    #     print('Job %i:' % job_id)
    #     for task_id in range(len(jobs[job_id])):
    #         start_value = solver.Value(starts[(job_id, task_id)])
    #         machine = -1
    #         duration = -1
    #         selected = -1
    #         for alt_id in range(len(jobs[job_id][task_id])):
    #             if solver.Value(presences[(job_id, task_id, alt_id)]):
    #                 duration = jobs[job_id][task_id][alt_id][0]
    #                 machine = jobs[job_id][task_id][alt_id][1]
    #                 selected = alt_id
    #         print(
    #             '  task_%i_%i starts at %i (alt %i, machine %i, duration %i)' %
    #             (job_id, task_id, start_value, selected, machine, duration))
    #
    # print('Solve status: %s' % solver.StatusName(status))
    # print('Optimal objective value: %i' % solver.ObjectiveValue())
    # print('Statistics')
    # print('  - conflicts : %i' % solver.NumConflicts())
    # print('  - branches  : %i' % solver.NumBranches())
    # print('  - wall time : %f s' % solver.WallTime())


class SolutionPrinter(cp_model.CpSolverSolutionCallback):
    """
        Print intermediate solutions.
    """

    def __init__(self):
        cp_model.CpSolverSolutionCallback.__init__(self)
        self.__solution_count = 0

    def on_solution_callback(self):
        """
            Called at each new solution.
        """
        # print('Solution %i, time = %f s, objective = %i' %
        #       (self.__solution_count, self.WallTime(), self.ObjectiveValue()))
        self.__solution_count += 1


if __name__ == '__main__':
    solve_instances(config=configs)
