import sys
import time

import torch


class Evaluator:
    """Base type for inference-time evaluation helpers."""


class TrainerEvaluator(Evaluator):
    """Single trainer-facing evaluation API over task-specific evaluator helpers."""

    def __init__(self, sampler):
        self.sampler = sampler
        self._csp_iter = CSPIterationEvaluator(sampler)
        self._csp_time = CSPTimeEvaluator(sampler)
        self._cop_iter = COPIterationEvaluator(sampler)
        self._cop_single_time = COPSingleInstanceTimeEvaluator(sampler)

    def evaluate_by_iters(self, *args, **kwargs):
        return self._csp_iter.evaluate_by_iters(*args, **kwargs)

    def evaluate_by_time(self, *args, **kwargs):
        return self._csp_time.evaluate_by_time(*args, **kwargs)

    def evaluate_cop_by_iters(self, *args, **kwargs):
        return self._cop_iter.evaluate_by_iters(*args, **kwargs)

    def evaluate_cop_by_time_single_instance(self, *args, **kwargs):
        return self._cop_single_time.evaluate_by_time_single_instance(*args, **kwargs)


class CSPEvaluator(Evaluator):
    def objective(self, samples, constraint_graphs=None, var_inds=None):
        return self.sampler.csp_task.accuracy_function.get_per_instance_accuracy(samples, constraint_graphs)


class COPEvaluator(Evaluator):
    def objective(self, samples, constraint_graphs=None, var_inds=None):
        return self.sampler.csp_task.accuracy_function.get_accuracy_per_instance(
            samples, constraint_graphs, var_inds
        )


class CSPIterationEvaluator(CSPEvaluator):
    def __init__(self, sampler):
        self.sampler = sampler

    def evaluate_by_iters(self, loader, phase="test", iters=None, break_early=False, multistart=1,
                          save_sol=False, model_name="model"):
        iters = [1] if iters is None else iters
        max_iters = max(iters)
        sampler = self.sampler

        sampler.model.eval()
        epoch_accuracy = {iteration: 0 for iteration in iters}
        epoch_constraint_accuracy = {iteration: 0 for iteration in iters}
        epoch_ground_truth_accuracy = {iteration: 0 for iteration in iters}
        time_elapsed = {iteration: 0 for iteration in iters}
        total_predictions = 0
        total_ground_truths_predictions = 0

        if save_sol:
            trajectory = {"steps": [0] + iters}
            trajectory_z = []

        with torch.no_grad():
            for batch_idx, data_instance in enumerate(loader):
                start_time = time.time()
                if sampler.csp_task.has_labels:
                    inputs, labels, constraint_graphs, var_inds = data_instance
                    labels = labels.to(sampler.device)
                else:
                    inputs, constraint_graphs, var_inds = data_instance

                inputs = inputs.to(sampler.device)
                constraint_graphs = constraint_graphs.to(sampler.device)
                var_inds = var_inds.to(sampler.device)

                variable_counts = var_inds.sum().float()
                batch_size_all = inputs.size(0)
                batch_size = batch_size_all // multistart
                z_curr = sampler.sample_prior(inputs, var_inds)

                solved_instances = torch.zeros(batch_size, dtype=torch.bool, device=sampler.device)

                if save_sol:
                    trajectory_z.append(z_curr)

                for iter_step in range(1, max_iters + 1):
                    out = sampler.make_step(
                        z_curr=z_curr,
                        iter_step=iter_step,
                        total_steps=max_iters,
                        inputs=inputs,
                        var_inds=var_inds,
                        constraint_graphs=constraint_graphs,
                    )
                    z_curr = out["z_tm1"].detach()

                    x_0 = sampler.decode(z_curr)

                    correct_instances = self.objective(x_0, constraint_graphs, var_inds)
                    if multistart > 1:
                        correct_instances = correct_instances.reshape(-1, multistart)
                        correct_instances = torch.any(correct_instances, dim=1)
                    solved_instances |= correct_instances

                    if iter_step in iters:
                        if save_sol:
                            trajectory_z.append(z_curr)

                        epoch_accuracy[iter_step] += torch.sum(solved_instances).item()
                        constraint_accuracy, _ = sampler.csp_task.accuracy_function.get_accuracy(
                            x_0, constraint_graphs, var_inds
                        )
                        epoch_constraint_accuracy[iter_step] += constraint_accuracy.item()

                        if sampler.csp_task.has_labels:
                            cell_acc, _, _, _ = sampler.csp_task.accuracy_function.get_accuracy_exact(
                                x_0, labels, constraint_graphs, var_inds
                            )
                            epoch_ground_truth_accuracy[iter_step] += cell_acc.item()

                        time_elapsed[iter_step] += time.time() - start_time

                total_ground_truths_predictions += variable_counts.item()
                total_predictions += batch_size

                if break_early:
                    break

                last_iter = iters[-1]
                avg_ground_truth_accuracy = 0
                if sampler.csp_task.has_labels:
                    avg_ground_truth_accuracy = (
                        epoch_ground_truth_accuracy[last_iter] / total_ground_truths_predictions
                    )
                print(
                    f"Instance Solved: {epoch_accuracy[last_iter]:.4f}/{total_predictions}, "
                    f"Avg Constraint Accuracy: {epoch_constraint_accuracy[last_iter] / total_predictions:.4f}, "
                    f"Avg Ground Truth Accuracy: {avg_ground_truth_accuracy:.4f}, "
                    f"Time Elapsed: {time_elapsed[last_iter]}"
                )
                sys.stdout.flush()

        if save_sol:
            trajectory["z_t"] = trajectory_z
            torch.save(trajectory, f"saved_sols/{model_name}.pt")

        for iteration in iters:
            epoch_accuracy[iteration] /= total_predictions
            epoch_constraint_accuracy[iteration] /= total_predictions
            if sampler.csp_task.has_labels:
                epoch_ground_truth_accuracy[iteration] /= total_ground_truths_predictions

            print(
                f"{phase.capitalize()} {iteration} Iterations, "
                f"Instance Solved: {epoch_accuracy[iteration]:.4f}, "
                f"Constraint Accuracy: {epoch_constraint_accuracy[iteration]:.4f}, "
                f"Ground Truth Accuracy: {epoch_ground_truth_accuracy[iteration]:.4f}, "
                f"Time Elapsed: {time_elapsed[iteration]}"
            )

        return {
            "instance_solved": epoch_accuracy,
            "constraint_accuracy": epoch_constraint_accuracy,
            "ground_truth_accuracy": epoch_ground_truth_accuracy,
            "run_time": time_elapsed,
        }


class COPIterationEvaluator(COPEvaluator):
    def __init__(self, sampler):
        self.sampler = sampler

    def objective(self, samples, constraint_graphs=None, var_inds=None):
        return self.sampler.csp_task.accuracy_function.get_accuracy_per_instance(
            samples, constraint_graphs, var_inds
        )

    def evaluate_by_iters(self, loader, phase="test", iters=None, break_early=False, multistart=1,
                          save_sol=False, model_name="model"):
        iters = [1] if iters is None else iters
        max_iters = max(iters)
        sampler = self.sampler

        sampler.model.eval()
        penalized_objective = {}
        objective = {}
        violations = {}
        violation_ratio = {}
        objective_feas0 = {}
        time_elapsed = {}
        total_predictions = 0

        for iteration in iters:
            penalized_objective[iteration] = 0
            objective[iteration] = 0
            violations[iteration] = 0
            violation_ratio[iteration] = 0
            objective_feas0[iteration] = 0
            time_elapsed[iteration] = 0

        with torch.no_grad():
            for batch_idx, data_instance in enumerate(loader):
                start_time = time.time()
                if sampler.csp_task.has_labels:
                    inputs, labels, constraint_graphs, var_inds = data_instance
                    labels = labels.to(sampler.device)
                else:
                    inputs, constraint_graphs, var_inds = data_instance

                inputs = inputs.to(sampler.device)
                constraint_graphs = constraint_graphs.to(sampler.device)
                var_inds = var_inds.to(sampler.device)

                batch_size_all = inputs.size(0)
                batch_size = batch_size_all // multistart
                z_curr = sampler.sample_prior(inputs, var_inds)

                current_best_obj = torch.full((batch_size,), float("-inf"), device=sampler.device)

                if save_sol:
                    torch.save(z_curr, f"saved_sols/{model_name}_iter0_{batch_idx}.pt")

                for iter_step in range(1, max_iters + 1):
                    out = sampler.make_step(
                        z_curr=z_curr,
                        iter_step=iter_step,
                        total_steps=max_iters,
                        inputs=inputs,
                        var_inds=var_inds,
                        constraint_graphs=constraint_graphs,
                    )
                    z_curr = out["z_tm1"].detach()

                    x_0 = sampler.decode(z_curr)
                    obj_vals, extra_metrics = self.objective(x_0, constraint_graphs, var_inds)

                    if multistart > 1:
                        obj_vals = obj_vals.reshape(-1, multistart)
                        obj_vals, indices = torch.max(obj_vals, dim=1)
                        batch_selector = torch.arange(obj_vals.size(0), device=obj_vals.device)
                        for metric_name, values in extra_metrics.items():
                            values = values.reshape(-1, multistart)
                            extra_metrics[metric_name] = values[batch_selector, indices]

                    current_best_obj = torch.maximum(current_best_obj, obj_vals)

                    if iter_step in iters:
                        time_elapsed[iter_step] += time.time() - start_time
                        penalized_objective[iter_step] += torch.sum(current_best_obj).item()
                        objective[iter_step] += torch.sum(extra_metrics["objective"]).item()
                        violations[iter_step] += torch.sum(extra_metrics["violations"]).item()
                        violation_ratio[iter_step] += torch.sum(extra_metrics["violation_ratio"]).item()
                        objective_feas0[iter_step] += torch.sum(extra_metrics["objective_feas0"]).item()
                        print(
                            f"{phase.capitalize()} {iter_step} Iterations, "
                            f"Average Objective: {penalized_objective[iter_step]:.4f}, "
                            f"Average Violations: {violations[iter_step]:.4f}, "
                            f"Time Elapsed: {time_elapsed[iter_step]}"
                        )

                total_predictions += batch_size
                if break_early:
                    break

        for iteration in iters:
            penalized_objective[iteration] /= total_predictions
            objective[iteration] /= total_predictions
            violations[iteration] /= total_predictions
            violation_ratio[iteration] /= total_predictions
            objective_feas0[iteration] /= total_predictions
            print(
                f"{phase.capitalize()} {iteration} Iterations, "
                f"Average Objective: {penalized_objective[iteration]:.4f}, "
                f"Average Violations: {violations[iteration]:.4f}, "
                f"Time Elapsed: {time_elapsed[iteration]}"
            )
            sys.stdout.flush()

        return {
            "penalized_objective": penalized_objective,
            "run_time": time_elapsed,
            "objective": objective,
            "violations": violations,
            "violation_ratio": violation_ratio,
            "objective_feas0": objective_feas0,
        }


class CSPTimeEvaluator(CSPEvaluator):
    def __init__(self, sampler):
        self.sampler = sampler

    def evaluate_by_time(self, loader, phase="test", time_limits=None, multistart=1,
                         max_iters=100000):
        time_limits = [1.0] if time_limits is None else time_limits
        sampler = self.sampler

        sampler.model.eval()
        epoch_accuracy = {time_limit: 0 for time_limit in time_limits}
        epoch_constraint_accuracy = {time_limit: 0 for time_limit in time_limits}
        epoch_ground_truth_accuracy = {time_limit: 0 for time_limit in time_limits}
        time_elapsed = {time_limit: 0 for time_limit in time_limits}
        iters_used = {time_limit: 0 for time_limit in time_limits}
        total_predictions = 0
        total_ground_truths_predictions = 0

        with torch.no_grad():
            for data_instance in loader:
                batch_start_time = time.time()
                if sampler.csp_task.has_labels:
                    inputs, labels, constraint_graphs, var_inds = data_instance
                    labels = labels.to(sampler.device)
                else:
                    inputs, constraint_graphs, var_inds = data_instance

                inputs = inputs.to(sampler.device)
                constraint_graphs = constraint_graphs.to(sampler.device)
                var_inds = var_inds.to(sampler.device)

                variable_counts = var_inds.sum().float()
                batch_size = inputs.size(0)
                actual_batch_size = batch_size // multistart
                z_curr = sampler.sample_prior(inputs, var_inds)

                solved_instances = torch.zeros(actual_batch_size, dtype=torch.bool, device=sampler.device)

                curr_time_idx = 0
                recorded_time_limits = set()

                for iter_step in range(1, max_iters + 1):
                    out = sampler.make_step(
                        z_curr=z_curr,
                        iter_step=iter_step,
                        total_steps=max_iters,
                        inputs=inputs,
                        var_inds=var_inds,
                        constraint_graphs=constraint_graphs,
                    )
                    z_curr = out["z_tm1"].detach()

                    x_0 = sampler.decode(z_curr)

                    correct_instances = self.objective(x_0, constraint_graphs, var_inds)
                    if multistart > 1:
                        correct_instances = correct_instances.reshape(-1, multistart)
                        correct_instances = torch.any(correct_instances, dim=1)
                    solved_instances |= correct_instances

                    time_spent = time.time() - batch_start_time
                    while curr_time_idx < len(time_limits) and time_spent >= time_limits[curr_time_idx]:
                        time_limit = time_limits[curr_time_idx]
                        if time_limit not in recorded_time_limits:
                            epoch_accuracy[time_limit] += torch.sum(solved_instances).item()
                            constraint_accuracy, _ = sampler.csp_task.accuracy_function.get_accuracy(
                                x_0, constraint_graphs, var_inds
                            )
                            epoch_constraint_accuracy[time_limit] += constraint_accuracy.item()

                            if sampler.csp_task.has_labels:
                                cell_acc, _, _, _ = sampler.csp_task.accuracy_function.get_accuracy_exact(
                                    x_0, labels, constraint_graphs, var_inds
                                )
                                epoch_ground_truth_accuracy[time_limit] += cell_acc.item()

                            time_elapsed[time_limit] += time_spent
                            iters_used[time_limit] += iter_step
                            recorded_time_limits.add(time_limit)

                        curr_time_idx += 1

                    if curr_time_idx >= len(time_limits):
                        break

                total_ground_truths_predictions += variable_counts.item()
                total_predictions += actual_batch_size

                last_time = time_limits[min(curr_time_idx, len(time_limits) - 1)]
                avg_ground_truth_accuracy = 0
                if sampler.csp_task.has_labels:
                    avg_ground_truth_accuracy = (
                        epoch_ground_truth_accuracy[last_time] / total_ground_truths_predictions
                    )
                print(
                    f"Instance Solved: {epoch_accuracy[last_time]:.4f}/{total_predictions}, "
                    f"Avg Constraint Accuracy: {epoch_constraint_accuracy[last_time] / total_predictions:.4f}, "
                    f"Avg Ground Truth Accuracy: {avg_ground_truth_accuracy:.4f}, "
                    f"Time Limit: {last_time}s, Avg Iters: {iters_used[last_time] / total_predictions:.1f}"
                )
                sys.stdout.flush()

        for time_limit in time_limits:
            epoch_accuracy[time_limit] /= total_predictions
            epoch_constraint_accuracy[time_limit] /= total_predictions
            iters_used[time_limit] /= total_predictions
            if sampler.csp_task.has_labels:
                epoch_ground_truth_accuracy[time_limit] /= total_ground_truths_predictions

            print(
                f"{phase.capitalize()} {time_limit}s Time Limit - "
                f"Instance Solved: {epoch_accuracy[time_limit]:.4f}, "
                f"Constraint Accuracy: {epoch_constraint_accuracy[time_limit]:.4f}, "
                f"Ground Truth Accuracy: {epoch_ground_truth_accuracy[time_limit]:.4f}, "
                f"Avg Iters Used: {iters_used[time_limit]:.1f}"
            )

        return {
            "instance_solved": epoch_accuracy,
            "constraint_accuracy": epoch_constraint_accuracy,
            "ground_truth_accuracy": epoch_ground_truth_accuracy,
            "run_time": time_elapsed,
            "iters_used": iters_used,
        }


class COPSingleInstanceTimeEvaluator(COPEvaluator):
    def __init__(self, sampler):
        self.sampler = sampler

    def evaluate_by_time_single_instance(self, loader, time_limits=None, max_iters=100000):
        time_limits = [1] if time_limits is None else time_limits
        sampler = self.sampler

        sampler.model.eval()
        epoch_objective = {timestamp: 0 for timestamp in time_limits}
        time_elapsed = {timestamp: 0 for timestamp in time_limits}
        iters_used = {timestamp: 0 for timestamp in time_limits}

        with torch.no_grad():
            for data_instance in loader:
                start_time = time.time()
                if sampler.csp_task.has_labels:
                    inputs, labels, constraint_graphs, var_inds = data_instance
                    labels = labels.to(sampler.device)
                else:
                    inputs, constraint_graphs, var_inds = data_instance

                inputs = inputs.to(sampler.device)
                constraint_graphs = constraint_graphs.to(sampler.device)
                var_inds = var_inds.to(sampler.device)

                batch_size = inputs.size(0)
                z_curr = sampler.sample_prior(inputs, var_inds)

                current_best_objective = torch.zeros(batch_size, device=sampler.device)
                curr_time_idx = 0
                for iter_step in range(1, max_iters + 1):
                    out = sampler.make_step(
                        z_curr=z_curr,
                        iter_step=iter_step,
                        total_steps=sampler.diffusion_steps,
                        inputs=inputs,
                        var_inds=var_inds,
                        constraint_graphs=constraint_graphs,
                    )
                    z_curr = out["z_tm1"].detach()

                    x_0 = sampler.decode(z_curr)
                    objective_values = self.objective(x_0, constraint_graphs, var_inds)
                    current_best_objective = torch.maximum(current_best_objective, objective_values)

                    time_spent = time.time() - start_time
                    if time_spent >= time_limits[curr_time_idx]:
                        time_elapsed[time_limits[curr_time_idx]] += time_spent
                        iters_used[time_limits[curr_time_idx]] += iter_step
                        epoch_objective[time_limits[curr_time_idx]] = torch.max(current_best_objective, dim=0)[0].item()

                        curr_time_idx += 1
                        if curr_time_idx == len(time_limits):
                            break

        return epoch_objective, time_elapsed, iters_used
