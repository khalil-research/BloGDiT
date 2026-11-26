from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader, random_split, TensorDataset
import pandas as pd


def run_analysis_mis(trainer, multistart=1, test_iters=None, datasets=None,
                     sequential=False, inference_steps=2000, eval_batch_size=500, results_dir="results",
                     *, data_dir=Path("data"), result_filename=None):
    """
    Similar to run_analysis_CUT_GSET but for MIS task and terminates based on iteration counts instead of time limits.
    Processes all instances together and tracks best MIS size at each iteration checkpoint.
    """
    test_iters = [1, 2, 5, 10, 20, 50, 100, 200, 300, 400, 500, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000] if test_iters is None else test_iters
    test_iters = [i for i in test_iters if i <= inference_steps]

    datasets = ["small"] if datasets is None else datasets
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    results_list = []
    per_instance_results = []
    for dataset_name in datasets:
        inputs_path_test = data_dir / f"mis/RB_iid_{dataset_name}_test.pt"
        graph_adj_mat_test = torch.load(inputs_path_test, weights_only=True)
        graph_adj_mat_test = graph_adj_mat_test[:500]

        vertices = graph_adj_mat_test.size(1)
        batch_size, seq_len, _ = graph_adj_mat_test.size()
        inputs_test = torch.zeros(batch_size, vertices, 2)
        var_inds_test = torch.ones(batch_size, vertices, dtype=torch.bool)

        constraint_graphs = trainer.csp_task.get_constraint_graph_adj_mat(graph_adj_mat_test)

        test_bsz = eval_batch_size
        if sequential:
            test_bsz = 1

        if multistart > 1:
            constraint_graphs = constraint_graphs.unsqueeze(1).repeat(1, multistart, 1, 1).view(-1, seq_len, seq_len)
            inputs_test = inputs_test.unsqueeze(1).repeat(1, multistart, 1, 1).view(-1, seq_len, 2)
            var_inds_test = var_inds_test.unsqueeze(1).repeat(1, multistart, 1).view(-1, seq_len)
            test_bsz = test_bsz * multistart


        test_dataset = TensorDataset(inputs_test, constraint_graphs, var_inds_test)
        oodloader = DataLoader(test_dataset, batch_size=test_bsz, shuffle=False)

        out = trainer.evaluator.evaluate_cop_by_iters(
            oodloader, f'test_{vertices}', test_iters, multistart=multistart,
            model_name=trainer.model_name)

        pen_objs, time_elapsed_ins, obj, vio, viorat, objs_feas = out["penalized_objective"], out["run_time"], out["objective"], \
        out["violations"], out["violation_ratio"], out["objective_feas0"]

        model_name = trainer.model_name + f"{'-sequential' if sequential else ''}{'-multistart' if multistart > 1 else ''}{multistart if multistart > 1 else ''}-iters{inference_steps}"

        for test_iter in test_iters:
            results_list.append({
                "model_name": model_name,
                "dataset_name": f"RB_{dataset_name}",
                "test_iter": test_iter,
                "run_time": time_elapsed_ins[test_iter],
                "objective": obj[test_iter],
                "violations": vio[test_iter],
                "violation_ratio": viorat[test_iter],
                "penalized_objectives": pen_objs[test_iter],
                "feasible_objectives": objs_feas[test_iter],
            })

        results_df = pd.DataFrame(results_list)
        results_df.to_csv(results_dir / (result_filename or model_name))


def run_analysis_CUT_GSET(trainer, multistart=1, runid=-1):
    GSETS = ['G1', 'G2', 'G3', 'G4', 'G5', 'G14', 'G15', 'G16', 'G17', 'G22', 'G23', 'G24', 'G25', 'G26', 'G35', 'G36',
             'G37', 'G38', 'G43', 'G44', 'G45', 'G46', 'G47', 'G48', 'G49', 'G50', 'G51', 'G52', 'G53', 'G54', 'G55',
             'G58',
             'G60', 'G63', 'G70']

    GSETS_800 = ['G1', 'G2', 'G3', 'G4', 'G5', 'G14', 'G15', 'G16', 'G17']
    GSETS_1k = ['G43', 'G44', 'G45', 'G46', 'G47', 'G51', 'G52', 'G53', 'G54']
    GSETS_2k = ['G22', 'G23', 'G24', 'G25', 'G26', 'G35', 'G36', 'G37', 'G38']
    GSETS_3k = ['G48', 'G49', 'G50', 'G55', 'G58', 'G60', 'G63', 'G70']

    GSETSBEST = {'G1': 11624, 'G2': 11620, 'G3': 11622, 'G4': 11646, 'G5': 11631, 'G6': 2178, 'G7': 2006, 'G8': 2005,
                 'G9': 2054, 'G10': 2000, 'G11': 564, 'G12': 556, 'G13': 582, 'G14': 3064, 'G15': 3050, 'G16': 3052,
                 'G17': 3047,
                 'G18': 992, 'G19': 906, 'G20': 941, 'G21': 931, 'G22': 13359, 'G23': 13344, 'G24': 13337, 'G25': 13340,
                 'G26': 13328, 'G27': 3341, 'G28': 3298, 'G29': 3405, 'G30': 3413, 'G31': 3310, 'G32': 1410,
                 'G33': 1382,
                 'G34': 1384, 'G35': 7687, 'G36': 7680, 'G37': 7691, 'G38': 7688, 'G39': 2408, 'G40': 2400, 'G41': 2405,
                 'G42': 2481, 'G43': 6660, 'G44': 6650, 'G45': 6654, 'G46': 6649, 'G47': 6657, 'G48': 6000, 'G49': 6000,
                 'G50': 5880, 'G51': 3848, 'G52': 3851, 'G53': 3850, 'G54': 3852, 'G55': 10299, 'G56': 4017,
                 'G57': 3494,
                 'G58': 19293, 'G59': 6086, 'G60': 14188, 'G61': 5796, 'G62': 4870, 'G63': 27045, 'G64': 8751,
                 'G65': 5562,
                 'G66': 6364, 'G67': 6950, 'G70': 9591, 'G72': 7006, 'G77': None, 'G81': None,
                 "GSET_800": 7817.333333333333, "GSET_1K": 5407.888888888889, "GSET_2K": 10828.222222222223,
                 "GSET_3K": 12287.0}

    test_timeouts = [1, 2, 3, 4, 5, 10, 60, 180]

    results_list = []

    time_sequential = {}
    loss = {}
    iters_used = {}
    best_cuts = {}

    for test_iter in test_timeouts:
        time_sequential[test_iter] = 0
        loss[test_iter] = {}
        iters_used[test_iter] = {}
        best_cuts[test_iter] = {}
        for gsetname in GSETS:
            loss[test_iter][gsetname] = 0
            iters_used[test_iter][gsetname] = 0
            best_cuts[test_iter][gsetname] = 0

    for gsetname in GSETS:
        inputs_path_test = f"data/maxcut/GSET/{gsetname}.pt"
        graph_adj_mat_test = torch.load(inputs_path_test, weights_only=True)

        vertices = graph_adj_mat_test.size(1)
        inputs_test = torch.zeros(graph_adj_mat_test.size(0), vertices, 2)
        var_inds_test = torch.ones(graph_adj_mat_test.size(0), vertices, dtype=torch.bool)
        batch_size, seq_len, _ = graph_adj_mat_test.size()
        constraint_graphs = graph_adj_mat_test.bool() | torch.eye(seq_len, seq_len, dtype=torch.bool).repeat(batch_size,
                                                                                                             1, 1)
        if multistart > 1:
            constraint_graphs = constraint_graphs.repeat(multistart, 1, 1)
            inputs_test = inputs_test.repeat(multistart, 1, 1)
            var_inds_test = var_inds_test.repeat(multistart, 1)

        test_dataset = TensorDataset(inputs_test, constraint_graphs, var_inds_test)
        oodloader = DataLoader(test_dataset, batch_size=multistart, shuffle=True)

        epoch_cut_ins, time_elapsed_ins, iters_used_ins = trainer.evaluator.evaluate_cop_by_time_single_instance(
            oodloader, test_timeouts)
        for test_iter in test_timeouts:
            time_sequential[test_iter] += time_elapsed_ins[test_iter]
            iters_used[test_iter][gsetname] += iters_used_ins[test_iter]
            best_cuts[test_iter][gsetname] = epoch_cut_ins[test_iter]

        print(f"Instance {gsetname} best cut in 180 seconds is {best_cuts[180][gsetname]}")

    for test_iter in test_timeouts:
        loss_800 = sum([loss[test_iter][gse] for gse in GSETS_800]) / len(GSETS_800)
        loss_1k = sum([loss[test_iter][gse] for gse in GSETS_1k]) / len(GSETS_1k)
        loss_2k = sum([loss[test_iter][gse] for gse in GSETS_2k]) / len(GSETS_2k)
        loss_3k = sum([loss[test_iter][gse] for gse in GSETS_3k]) / len(GSETS_3k)

        iters_800 = sum([iters_used[test_iter][gse] for gse in GSETS_800]) / len(GSETS_800)
        iters_1k = sum([iters_used[test_iter][gse] for gse in GSETS_1k]) / len(GSETS_1k)
        iters_2k = sum([iters_used[test_iter][gse] for gse in GSETS_2k]) / len(GSETS_2k)
        iters_3k = sum([iters_used[test_iter][gse] for gse in GSETS_3k]) / len(GSETS_3k)

        cuts_800 = sum([best_cuts[test_iter][gse] - GSETSBEST[gse] for gse in GSETS_800]) / len(GSETS_800)
        cuts_1k = sum([best_cuts[test_iter][gse] - GSETSBEST[gse] for gse in GSETS_1k]) / len(GSETS_1k)
        cuts_2k = sum([best_cuts[test_iter][gse] - GSETSBEST[gse] for gse in GSETS_2k]) / len(GSETS_2k)
        cuts_3k = sum([best_cuts[test_iter][gse] - GSETSBEST[gse] for gse in GSETS_3k]) / len(GSETS_3k)

        model_name = trainer.model_name + f"-sequential{'-multistart' if multistart > 1 else ''}{multistart if multistart > 1 else ''}"

        if runid != -1:
            model_name += f"-run{runid}"

        results_list.append({
            "model_name": model_name,
            **{f"best_cuts_{gs}": best_cuts[test_iter][gs] for gs in GSETS},
            "dataset_name": f"GSET",
            "test_timeout": test_iter,
            "loss_800": loss_800,
            "loss_1k": loss_1k,
            "loss_2k": loss_2k,
            "loss_3k": loss_3k,
            "iters_800": iters_800,
            "iters_1k": iters_1k,
            "iters_2k": iters_2k,
            "iters_3k": iters_3k,
            "best_cuts_800": cuts_800,
            "best_cuts_1k": cuts_1k,
            "best_cuts_2k": cuts_2k,
            "best_cuts_3k": cuts_3k,
            "average_run_time": time_sequential[test_iter] / len(GSETS),
        })

    results_df = pd.DataFrame(results_list)
    results_df.to_csv(f"results/{model_name}")


def run_analysis_coloring(trainer, colors, vertices_counts, test_iters=None, multistart=1, hard=False):
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    test_timeouts = [1, 2, 3, 4, 5, 10, 100]
    test_timeouts = [1, 2, 3, 4, 5, 10]

    results_list = []

    for vertices in vertices_counts:

        inputs_path_test = f"data/graph_coloring/graphcoloring_{vertices}_vert_{colors}_color_test{'' if not hard else '_ER'}.pt"

        graph_adj_mat_test = torch.load(inputs_path_test, weights_only=True)
        instance_count, seq_len, _ = graph_adj_mat_test.size()

        inputs_test = torch.zeros(instance_count, vertices, colors)
        var_inds_test = torch.ones(instance_count, vertices, dtype=torch.bool)
        constraint_graphs = (graph_adj_mat_test.bool() + torch.eye(seq_len, seq_len, dtype=torch.bool)
                             .repeat(instance_count, 1, 1))

        if multistart > 1:
            constraint_graphs = constraint_graphs.repeat(multistart, 1, 1)
            inputs_test = inputs_test.repeat(multistart, 1, 1)
            var_inds_test = var_inds_test.repeat(multistart, 1)

        test_dataset = TensorDataset(inputs_test, constraint_graphs, var_inds_test)
        oodloader = DataLoader(test_dataset, batch_size=multistart, shuffle=False)

        out = trainer.evaluator.evaluate_by_time(
            oodloader, f'test_{vertices}_{colors}', time_limits=test_timeouts,
            multistart=multistart)

        instance_accuracy = out['instance_solved']
        constraint_accuracy = out['constraint_accuracy']
        iters_used = out['iters_used']
        average_run_time = out['run_time']

        model_name = trainer.model_name + f"-sequential{'-multistart' if multistart > 1 else ''}{multistart if multistart > 1 else ''}"

        for test_timeout in test_timeouts:
            results_list.append({
                "model_name": model_name,
                "dataset_name": f"graph_coloring_{vertices}n_{colors}c",
                "test_timeout": test_timeout,
                "instance_accuracy": instance_accuracy[test_timeout],
                "constraint_accuracy": constraint_accuracy[test_timeout],
                "average_run_time": average_run_time[test_timeout],
                "iters_used": iters_used[test_timeout],
            })

        results_df = pd.DataFrame(results_list)
        results_df.to_csv(results_dir / model_name)


def run_analysis_sudoku(trainer, device, test_iters=None, datasets=None, sequential=False, multistart=1,
                        run_id=None, break_early=False, save_sol=False, inference_steps=None):
    test_iters = [1, 2, 5, 10, 50, 100, 200, 300, 400, 500, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000,
                  10000] if test_iters is None else test_iters

    if inference_steps is not None:
        test_iters = [1] + [i for i in range(10,inference_steps,10)]

    datasets = ["47_64", "39_50"] if datasets is None else datasets
    test_bsz = 100 if sequential else 2000

    results_list = []
    for dataset_name in datasets:
        with open(f'data/sudoku_{dataset_name}_test.pt', 'rb') as f:
            x_in = torch.load(f, weights_only=True)
        with open(f'data/labels_{dataset_name}_test.pt', 'rb') as f:
            y_in = torch.load(f, weights_only=True)
        x, y, constraint_graphs, is_input = trainer.csp_task.process_inputs(x_in.to(torch.float), y_in.to(torch.float))
        x, y, constraint_graphs, is_input = x.to(device), y.to(device), constraint_graphs.to(device), is_input.to(
            device)

        instance_count, seq_len, embedding_size = x.size()
        if multistart > 1:
            x = x.unsqueeze(1).repeat(1, multistart, 1, 1).view(-1, seq_len, embedding_size)
            y = y.unsqueeze(1).repeat(1, multistart, 1, 1).view(-1, seq_len, embedding_size)
            constraint_graphs = constraint_graphs.unsqueeze(1).repeat(1, multistart, 1, 1).view(-1, seq_len, seq_len)
            is_input = is_input.unsqueeze(1).repeat(1, multistart, 1).view(-1, seq_len)
            test_bsz = test_bsz * multistart

        sudoku_ood = TensorDataset(x, y, constraint_graphs, is_input)
        oodloader = DataLoader(sudoku_ood, batch_size=test_bsz, shuffle=False)

        out = trainer.evaluator.evaluate_by_iters(
            oodloader, f'test_{dataset_name}', test_iters,
            multistart=multistart, save_sol=save_sol,
            break_early=break_early, model_name=trainer.model_name)
        instance_solved, constraint_accuracy, ground_truth_accuracy, run_time = out['instance_solved'], out[
            'constraint_accuracy'], out['ground_truth_accuracy'], out['run_time']

        iters_str = f"{'-iters' if max(test_iters) != 10000 else ''}{str(max(test_iters)) if max(test_iters) != 10000 else ''}"
        seq_str = f"{'-sequential' if sequential else ''}"
        multistart_str = f"{'-multistart' if multistart > 1 else ''}{multistart if multistart > 1 else ''}"
        runid_str = f"{'-' if run_id >= 0 else ''}{run_id if run_id >= 0 else ''}"
        add_str = iters_str + seq_str + multistart_str + runid_str

        model_name = trainer.model_name + add_str

        for test_iter in test_iters:
            results_list.append({
                "model_name": model_name,
                "dataset_name": f"sudoku_{dataset_name}",
                "test_iter": test_iter,
                "instance_accuracy": instance_solved[test_iter],
                "ground_truth_accuracy": ground_truth_accuracy[test_iter],
                "constraint_accuracy": constraint_accuracy[test_iter],
                "run_time": run_time[test_iter]
            })

        results_df = pd.DataFrame(results_list)
        results_df.to_csv(f"results/{model_name}")
