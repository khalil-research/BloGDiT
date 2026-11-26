from abc import abstractmethod
import torch
import torch.nn as nn
import torch.nn.functional as F



class Accuracy(nn.Module):

    def __init__(self):
        super(Accuracy, self).__init__()

    @abstractmethod
    def get_accuracy(self, predictions, constraint_graphs, var_inds):
        pass

    @abstractmethod
    def get_accuracy_exact(self, predictions, labels, constraint_graphs, var_inds):
        pass

    def _one_hot(self, predictions):
        max_indices = torch.argmax(predictions, dim=-1, keepdim=True)
        predictions_one_hot = torch.zeros_like(predictions)
        predictions_one_hot.scatter_(-1, max_indices, 1)
        return predictions_one_hot


class SudokuSquaredCountLoss(nn.Module):
    """Sum squared deviations from one occurrence per digit in each row, column and box."""

    def extract_sudoku_segments(self, x):
        """
        takes in one hot predictions of the model, size (batch_size, seq_len (81), embed_size (9))
        returns rows, columns, and 3x3 subgrids of the input each of size
              (batch_size, sub_seq_count (9 rows/cols/grids), sub_seq_len (9 in each row/col/grid), embed_size(onehot 9))
        to calculate the loss for each batch, should use view and combine the first two dimensions
        """

        batch_size, seq_len, embed_size = x.size()

        rows = x.view(batch_size, 9, 9, embed_size)
        columns = rows.permute(0, 2, 1, 3)  # (batch_size, 9, 9, embed_size)

        grids = []
        for i in range(3):
            for j in range(3):
                # Extract the 3x3 block starting at (i*3, j*3)
                grid = rows[:, i*3:(i+1)*3, j*3:(j+1)*3, :]  # Shape: (batch_size, 3, 3, embed_size)
                grids.append(grid)

        grids = torch.stack(grids, dim=1)  # (batch_size, 9, 3, 3, embed_size)
        grids = grids.view(batch_size, 9, 9, embed_size)

        return rows, columns, grids

    def batch_loss(self, x):
        counts = x.sum(dim=1)
        return F.mse_loss(counts, torch.ones_like(counts), reduction="none").sum(dim=-1)

    def forward(self, predictions):
        """
        output has size (batch_size, seq_len (81), embed_size (9))
        """

        rows, columns, grids = self.extract_sudoku_segments(predictions)

        # batch_size, how many rows/col/box, how many numbers in each row/col/box, dim of each number embedding
        batch_size, sub_seq_count, sub_seq_len, embed_size = rows.size()
        combined_size = batch_size * sub_seq_count

        # per-subsequence losses (shape: (combined_size,))
        loss_rows = self.batch_loss(rows.reshape(combined_size, sub_seq_len, embed_size))
        loss_cols = self.batch_loss(columns.reshape(combined_size, sub_seq_len, embed_size))
        loss_grids = self.batch_loss(grids.reshape(combined_size, sub_seq_len, embed_size))

        # fold back to (batch_size, 9) and sum (or mean) over 9 segments
        loss_rows = loss_rows.view(batch_size, sub_seq_count).sum(dim=1)
        loss_cols = loss_cols.view(batch_size, sub_seq_count).sum(dim=1)
        loss_grids = loss_grids.view(batch_size, sub_seq_count).sum(dim=1)

        # final per-sample loss (batch_size,)
        loss = loss_rows + loss_cols + loss_grids

        return loss


class CustomSudokuAccuracy(Accuracy):
    def __init__(self):
        super(CustomSudokuAccuracy, self).__init__()

    def extract_sudoku_segments(self, x):
        """
        takes in one hot predictions of the model, size (batch_size, seq_len (81), embed_size (9))
        returns rows, columns, and 3x3 subgrids of the input each of size
        (batch_size, sub_seq_count (9 rows/cols/grids), sub_seq_len (9 in each row/col/grid), embed_size(onehot 9))
        to calculate the loss for each batch
        """

        batch_size, seq_len, embed_size = x.size()
        rows = x.view(batch_size, 9, 9, embed_size)
        columns = rows.permute(0, 2, 1, 3)  # (batch_size, 9, 9, embed_size)

        grids = []
        for i in range(3):
            for j in range(3):
                grid = rows[:, i*3:(i+1)*3, j*3:(j+1)*3, :]  # Shape: (batch_size, 3, 3, embed_size)
                grids.append(grid)
        grids = torch.stack(grids, dim=1)  # (batch_size, 9, 3, 3, embed_size)
        grids = grids.view(batch_size, 9, 9, embed_size)

        return rows, columns, grids

    def _batch_acc(self, x):
        """
        x has size (batch_size*sub_seq_count, seq_len (9), embed_size (9))
        calculate the accuracy of x where the accuracy is defined as
        the count of how many all diff is satisfied (ie all 9 values must all be 1)
        there are 27 all diff constraints per sudoku instance
        """

        max_indices = torch.argmax(x, dim=-1, keepdim=True)
        predictions_one_hot = torch.zeros_like(x)
        predictions_one_hot.scatter_(-1, max_indices, 1)
        x = predictions_one_hot

        x_sum_seq = x.sum(dim=1)
        target = torch.ones_like(x_sum_seq)

        acc_loose = torch.sum(x_sum_seq == target)

        acc = torch.all(x_sum_seq == target, dim=-1).float()
        acc = torch.sum(acc)

        return (acc, acc_loose)

    def get_accuracy(self, predictions, constraint_graphs, var_inds):
        """
        computes the accuracy based on the evaluation of the constraints
        output has size (batch_size, seq_len (81), embed_size (9))
        """

        rows, columns, grids = self.extract_sudoku_segments(predictions)

        batch_size, sub_seq_count, sub_seq_len, embed_size = rows.size()
        combined_size = batch_size * sub_seq_count

        accs = [self._batch_acc(rows.reshape(combined_size, sub_seq_len, embed_size)),
                self._batch_acc(columns.reshape(combined_size, sub_seq_len, embed_size)),
                self._batch_acc(grids.reshape(combined_size, sub_seq_len, embed_size))]

        acc, acc_loose = 0, 0
        for a in accs:
            acc += a[0]
            acc_loose += a[1]

        # acc is the # of correct all-diff (max is 27),
        return acc, batch_size

    def get_accuracy_exact(self, predictions, labels, constraint_graphs, var_inds):
        """
        if labels are available for the task, use this function to get the exact accuracy using the labels
        output has size (batch_size, seq_len (81), embed_size (9))
        """
        batch_size, _, _ = predictions.size()

        max_indices = torch.argmax(predictions, dim=-1, keepdim=True)
        predictions_one_hot = torch.zeros_like(predictions)
        predictions_one_hot.scatter_(-1, max_indices, 1)
        predictions = predictions_one_hot

        labels_batch_size, _, _ = labels.size()
        batch_variable_counts = var_inds.sum().float()

        correct = predictions == labels
        acc_ex = torch.sum(torch.all(correct[var_inds], dim=-1))
        acc_ex_whole = torch.sum(torch.all(correct.view(batch_size, -1), dim=-1))

        return acc_ex, acc_ex_whole, labels_batch_size, batch_variable_counts

    def _batch_acc_per_instance(self, x):
        """
        x has size (batch_size*sub_seq_count, seq_len (9), embed_size (9))
        calculate the accuracy of x
        """

        x_sum_seq = x.sum(dim=1)  # batch_size*sub_seq_count, seq_len
        target = torch.ones_like(x_sum_seq)

        acc = torch.all(x_sum_seq == target, dim=-1).float()
        return acc

    def _batch_card_acc_per_instance(self, x):
        """
        x has size (batch_size*sub_seq_count, seq_len (9), embed_size (9))
        calculate the accuracy of x
        """

        x_sum_seq = x.sum(dim=1)  # batch_size*sub_seq_count, seq_len
        target = torch.ones_like(x_sum_seq)

        acc = torch.sum(x_sum_seq == target, dim=-1).float()
        return acc

    def get_per_instance_accuracy(self, predictions, constraint_graphs=None):
        """
        this returns a binary tensor that indicates if each prediction in the batch is correct or not
        predictions has size (batch_size, seq_len (81), embed_size (9))
        """

        max_indices = torch.argmax(predictions, dim=-1, keepdim=True)
        predictions_one_hot = torch.zeros_like(predictions)
        predictions_one_hot.scatter_(-1, max_indices, 1)
        predictions = predictions_one_hot

        rows, columns, grids = self.extract_sudoku_segments(predictions)

        batch_size, sub_seq_count, sub_seq_len, embed_size = rows.size()
        combined_size = batch_size * sub_seq_count

        row_acc = self._batch_acc_per_instance(rows.reshape(combined_size, sub_seq_len, embed_size)).view(batch_size,
                                                                                                          sub_seq_count)
        col_acc = self._batch_acc_per_instance(columns.reshape(combined_size, sub_seq_len, embed_size)).view(batch_size,
                                                                                                             sub_seq_count)
        box_acc = self._batch_acc_per_instance(grids.reshape(combined_size, sub_seq_len, embed_size)).view(batch_size,
                                                                                                           sub_seq_count)

        acc = torch.concat((row_acc, col_acc, box_acc), dim=-1)  # batch_size, 27
        instance_correct = torch.all(acc, dim=-1)

        return instance_correct

    def get_per_instance_constraints_accuracy(self, predictions):
        """
        this returns a binary tensor that indicates if each prediction in the batch is correct or not
        predictions has size (batch_size, seq_len (81), embed_size (9))
        """

        max_indices = torch.argmax(predictions, dim=-1, keepdim=True)
        predictions_one_hot = torch.zeros_like(predictions)
        predictions_one_hot.scatter_(-1, max_indices, 1)
        predictions = predictions_one_hot

        rows, columns, grids = self.extract_sudoku_segments(predictions)

        batch_size, sub_seq_count, sub_seq_len, embed_size = rows.size()
        combined_size = batch_size * sub_seq_count

        row_acc = self._batch_acc_per_instance(rows.reshape(combined_size, sub_seq_len, embed_size)).view(batch_size,
                                                                                                          sub_seq_count)
        col_acc = self._batch_acc_per_instance(columns.reshape(combined_size, sub_seq_len, embed_size)).view(batch_size,
                                                                                                             sub_seq_count)
        box_acc = self._batch_acc_per_instance(grids.reshape(combined_size, sub_seq_len, embed_size)).view(batch_size,
                                                                                                           sub_seq_count)

        acc = torch.concat((row_acc, col_acc, box_acc), dim=-1)  # batch_size, 27
        instance_correct = torch.sum(acc, dim=-1)

        return instance_correct

    def get_per_instance_card_constraints_accuracy(self, predictions):
        """
        this returns a binary tensor that indicates if each prediction in the batch is correct or not
        predictions has size (batch_size, seq_len (81), embed_size (9))
        """

        max_indices = torch.argmax(predictions, dim=-1, keepdim=True)
        predictions_one_hot = torch.zeros_like(predictions)
        predictions_one_hot.scatter_(-1, max_indices, 1)
        predictions = predictions_one_hot

        rows, columns, grids = self.extract_sudoku_segments(predictions)

        batch_size, sub_seq_count, sub_seq_len, embed_size = rows.size()
        combined_size = batch_size * sub_seq_count

        row_acc = self._batch_card_acc_per_instance(rows.reshape(combined_size, sub_seq_len, embed_size)).view(batch_size,
                                                                                                          sub_seq_count)
        col_acc = self._batch_card_acc_per_instance(columns.reshape(combined_size, sub_seq_len, embed_size)).view(batch_size,
                                                                                                             sub_seq_count)
        box_acc = self._batch_card_acc_per_instance(grids.reshape(combined_size, sub_seq_len, embed_size)).view(batch_size,
                                                                                                           sub_seq_count)

        acc = torch.concat((row_acc, col_acc, box_acc), dim=-1)  # batch_size, 243
        instance_correct = torch.sum(acc, dim=-1)

        return instance_correct


def _edge_dot_products(predictions, adjacency):
    num_nodes = predictions.size(1)
    edges = adjacency & ~torch.eye(num_nodes, dtype=torch.bool, device=adjacency.device)
    return torch.bmm(predictions, predictions.transpose(1, 2)) * edges


class EdgeDotProductLoss(nn.Module):
    """Sum the probability of assigning equal values to adjacent vertices."""

    def forward(self, predictions, adj_matrix):
        return _edge_dot_products(predictions, adj_matrix).sum()


class ExponentialEdgeDotProductLoss(nn.Module):
    """Exponential edge penalty used by the graph coloring reproduction runs."""

    def __init__(self, temp=1):
        super().__init__()
        self.temp = temp

    def forward(self, predictions, constraint_graph):
        overlaps = _edge_dot_products(predictions, constraint_graph)
        # Each nonedge contributes exp(0) to the summed loss.
        return torch.exp(self.temp * overlaps).sum()


# ================ MAXCUT =================

class CustomCUTAccuracy(Accuracy):
    def __init__(self):
        super(CustomCUTAccuracy, self).__init__()

    def get_accuracy_per_instance(self, predictions, constraint_graphs, var_inds):
        """
        x has size (batch_size, seq_len (num_vertices), embed_size (num_colors))
        calculate the performance metrics of x
        """

        max_indices = torch.argmax(predictions, dim=-1, keepdim=True)
        predictions_one_hot = torch.zeros_like(predictions, dtype=torch.float32)
        predictions_one_hot.scatter_(-1, max_indices, 1)

        # we want to count the number of edges with different node assignments on the two ends,
        # a node always have the same assignment as itself so we dont have to set them to zero manually in the matrix.
        dot_products = 1 - torch.bmm(predictions_one_hot, predictions_one_hot.transpose(1, 2))  # (batch, vertex_count, vertex_count)
        cut_size = torch.sum(dot_products * constraint_graphs, dim=(1, 2))  # sum over all edges

        return cut_size // 2

    def get_accuracy(self, predictions, constraint_graphs, var_inds):
        batch_size = predictions.size(0)
        cuts_per_instance = self.get_accuracy_per_instance(predictions, constraint_graphs, var_inds)
        return cuts_per_instance.sum(), batch_size


    def get_accuracy_exact(self, predictions, labels, constraint_graphs, var_inds):
        pass


# ================ MIS =================

class IndependentSetLoss(nn.Module):
    """Penalize selected edges and reward the size of the selected set."""

    def __init__(self, lambda_c: float = 1.1, lambda_o: float = 1.0):
        super().__init__()
        self.lambda_c = lambda_c
        self.lambda_o = lambda_o

    def forward(self, predictions, adj_matrix):
        num_nodes = predictions.size(1)
        edges = adj_matrix & ~torch.eye(num_nodes, dtype=torch.bool, device=adj_matrix.device)
        # Exclude zero-degree rows from the soft set size.
        selected = predictions[..., 1] * edges.any(dim=-1)
        conflicts = edges * (selected.unsqueeze(2) * selected.unsqueeze(1))
        edge_penalty = 0.5 * conflicts.sum(dim=(1, 2))
        return self.lambda_c * edge_penalty - self.lambda_o * selected.sum(dim=1)


class CustomMISAccuracy(Accuracy):

    def __init__(self, violation_penalty: float = 1000.0, use_ce=False):
        super(CustomMISAccuracy, self).__init__()
        self.violation_penalty = violation_penalty
        self.use_ce = use_ce

    def _sequential_greedy_rounding(self, predictions, adj):
        """
        Sequentially rounds probabilities to 0 or 1 based on minimizing
        the expected energy (Method of Conditional Expectations).
        """

        adj = adj.float()

        B, N = predictions.shape[0], predictions.shape[1]

        probs = torch.softmax(predictions, dim=-1)[..., 1]  # (B, N)

        # We visit the most confident nodes first.
        _, sorted_indices = torch.sort(probs, dim=1, descending=True)

        # current_probs starts as soft and will be hardened to 0.0 or 1.0 one by one.
        current_probs = probs.clone()

        # Calculate initial expected penalty for every node: sum(prob_neighbor)
        # Shape: (B, N)
        expected_penalties = torch.bmm(adj, probs.unsqueeze(2)).squeeze(2)

        for step in range(N):
            # Get the index of the node we are visiting in this step for each batch
            # Shape (B,)
            node_idx = sorted_indices[:, step]

            batch_indices = torch.arange(B, device=predictions.device)

            # The penalty if we set this node to 1 is: lambda * sum(neighbors)
            # We read this from our running expected_penalties tracker.
            current_penalty = expected_penalties[batch_indices, node_idx]

            # Energy Change Calculation:
            # If x=1: Energy adds -1 (reward for size) + penalty
            # If x=0: Energy adds 0
            cost_if_1 = -1.0 + self.violation_penalty * current_penalty
            cost_if_0 = 0.0

            # Decision: Set to 1 if cost is lower, otherwise 0
            decision = (cost_if_1 < cost_if_0).float()  # (B,)

            # We need the previous value to calculate the delta for updates
            prev_val = current_probs[batch_indices, node_idx]
            delta = decision - prev_val

            current_probs[batch_indices, node_idx] = decision

            # If we changed a node from 0.8 to 1.0, neighbors see +0.2 risk.
            # If we changed a node from 0.8 to 0.0, neighbors see -0.8 risk.
            # We update the expected_penalties vector for all neighbors of current_node.

            # Shape (B, N)
            current_adj_row = adj[batch_indices, node_idx, :]

            # Update penalties: only neighbors (where adj=1) get the delta added
            expected_penalties += current_adj_row * delta.unsqueeze(1)

        final_zeros = 1.0 - current_probs
        return torch.stack([final_zeros, current_probs], dim=-1)

    def _evaluate_discrete(self, predictions: torch.Tensor, constraint_graphs: torch.Tensor):

        adj = self._prepare_adjacency(constraint_graphs)
        if self.use_ce:
            predictions_onehot = self._sequential_greedy_rounding(predictions, adj)
        else:
            predictions_onehot = self._one_hot(predictions)

        sel_mask = predictions_onehot[..., 1]  # (B, N),

        # Drop dummy nodes from selection counts (and from violation computation too)
        row_is_zero = (adj == 0).all(dim=-1)  # (B, N)
        valid_node_mask = ~row_is_zero  # (B, N)
        sel_mask = sel_mask * valid_node_mask  # zero out the dummy nodes

        set_sizes = sel_mask.sum(dim=1)
        violations = self._violation_per_sample(sel_mask, adj)
        feasible = violations == 0
        return set_sizes, violations, feasible, predictions_onehot

    def _violation_per_sample(self, sel_soft: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        viol_matrix = adj * (sel_soft.unsqueeze(2) * sel_soft.unsqueeze(1))
        return 0.5 * viol_matrix.sum(dim=(1, 2))

    def _prepare_adjacency(self, constraint_graphs):
        """
        constraint_graphs include self loops for each node (ie, diag is True).
        to get the adjacency matrix, we remove the self loops by setting the diag to False
        """
        batch_size, seq_len, _ = constraint_graphs.size()
        adj_matrix = constraint_graphs & ~torch.eye(seq_len, seq_len, dtype=torch.bool, device=constraint_graphs.device).repeat(batch_size, 1, 1)
        return adj_matrix

    def get_accuracy_per_instance(self, predictions, constraint_graphs, var_inds=None):
        set_sizes, violations, feasible, predictions_onehot = self._evaluate_discrete(predictions, constraint_graphs)
        penalized_obj = set_sizes - self.violation_penalty * violations

        # ratio of violating edges to possible edges among the selected nodes
        possible_pairs = set_sizes * (set_sizes - 1) / 2
        violation_ratio = torch.where(set_sizes > 1, violations / possible_pairs, torch.zeros_like(violations))

        objective_feas0 = torch.where(feasible, set_sizes, torch.zeros_like(set_sizes))

        per_instance_metrics = {
            "objective": set_sizes,
            "violations": violations,
            "violation_ratio": violation_ratio,
            "objective_feas0": objective_feas0,
        }
        return penalized_obj, per_instance_metrics

    def get_accuracy(self, predictions, constraint_graphs, var_inds=None):
        penalized_obj, _ = self.get_accuracy_per_instance(predictions, constraint_graphs, var_inds)
        return penalized_obj.sum(), predictions.size(0)

    def get_accuracy_exact(self, predictions, labels, constraint_graphs, var_inds):
        pass

# ================ COLORING =================

class CustomGCOLAccuracy(Accuracy):
    def __init__(self):
        super(CustomGCOLAccuracy, self).__init__()


    def get_accuracy(self, predictions, constraint_graphs, var_inds=None):
        """
        x has size (batch_size, seq_len (num_vertices), embed_size (num_colors))
        calculate the performance metrics of x
        """

        batch_size, seq_len, _ = predictions.size()

        max_indices = torch.argmax(predictions, dim=-1, keepdim=True)
        predictions_one_hot = torch.zeros_like(predictions, dtype=torch.float32)
        predictions_one_hot.scatter_(-1, max_indices, 1)

        # Compute dot product between all node pairs, only nodes with the same color assignement will have value 1
        dot_products = torch.bmm(predictions_one_hot, predictions_one_hot.transpose(1, 2))  # (batch, vertex_count, vertex_count)

        # constraint graphs has diagonal values as true, we want to set them to zero when computing graph coloring accuracy
        adj_matrix = constraint_graphs & ~torch.eye(seq_len, seq_len, dtype=torch.bool, device=constraint_graphs.device).repeat(batch_size, 1, 1)

        # Mask the dot products with the adjacency matrix, only adjacent nodes with the same color will have value 1 (ie, violated constraints)
        num_violated = torch.sum(dot_products * adj_matrix, dim=(1, 2))  # Only keep values for edges
        percent_violated = torch.sum(num_violated / (adj_matrix.sum(dim=(1, 2)) + 1e-6))

        return percent_violated, batch_size

    def get_per_instance_accuracy(self, predictions, constraint_graphs):
        num_violated = self.get_per_instance_constraint_cost(predictions, constraint_graphs)
        instances_solved = num_violated == 0

        return instances_solved

    def get_per_instance_constraint_cost(self, predictions, constraint_graphs):

        batch_size, seq_len, _ = predictions.size()

        max_indices = torch.argmax(predictions, dim=-1, keepdim=True)
        predictions_one_hot = torch.zeros_like(predictions, dtype=torch.float32)
        predictions_one_hot.scatter_(-1, max_indices, 1)

        # Compute dot product between all node pairs, only nodes with the same color assignement will have value 1
        dot_products = torch.bmm(predictions_one_hot, predictions_one_hot.transpose(1, 2))  # (batch, vertex_count, vertex_count)

        # constraint graphs has diagonal values as true, we want to set them to zero when computing graph coloring accuracy
        adj_matrix = constraint_graphs & ~torch.eye(seq_len, seq_len, dtype=torch.bool,device=constraint_graphs.device).repeat(batch_size, 1, 1)

        # Mask the dot products with the adjacency matrix, only adjacent nodes with the same color will have value 1 (ie, violated constraints)
        num_violated = torch.sum(dot_products * adj_matrix, dim=(1,2))  # Only keep values for edges

        return num_violated

    def get_per_instance_constraint_accuracy(self, predictions, constraint_graphs, var_inds=None):
        """
        x has size (batch_size, seq_len (num_vertices), embed_size (num_colors))
        calculate the performance metrics of x
        """

        batch_size, seq_len, _ = predictions.size()

        max_indices = torch.argmax(predictions, dim=-1, keepdim=True)
        predictions_one_hot = torch.zeros_like(predictions, dtype=torch.float32)
        predictions_one_hot.scatter_(-1, max_indices, 1)

        # Compute dot product between all node pairs, only nodes with the same color assignement will have value 1
        dot_products = torch.bmm(predictions_one_hot, predictions_one_hot.transpose(1, 2))  # (batch, vertex_count, vertex_count)

        # constraint graphs has diagonal values as true, we want to set them to zero when computing graph coloring accuracy
        adj_matrix = constraint_graphs & ~torch.eye(seq_len, seq_len, dtype=torch.bool, device=constraint_graphs.device).repeat(batch_size, 1, 1)

        # Mask the dot products with the adjacency matrix, only adjacent nodes with the same color will have value 1 (ie, violated constraints)
        num_violated = torch.sum(dot_products * adj_matrix, dim=(1, 2))  # Only keep values for edges
        percent_violated = num_violated / (adj_matrix.sum(dim=(1, 2)) + 1e-6)

        return percent_violated
