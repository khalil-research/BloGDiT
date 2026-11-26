import torch
import torch.nn.functional as F

from torch import Tensor
from torch.utils.data import Dataset, DataLoader, random_split, TensorDataset



class CSPClass:
    """
    Base CSP wrapper. Override `energy_function` per task.
    Returns a scalar loss per sample (lower is better).
    """
    def __init__(self, loss_fn, acc_fn, task_name="max_cut", has_labels=False):
        self.loss_function = loss_fn
        self.accuracy_function = acc_fn
        self.task_name = task_name
        self.has_labels = has_labels

    def energy_function(self, x_onehot: Tensor, constraint_graphs) -> Tensor:
        """
        x_onehot: (B,S,V) one-hot (soft is ok). Return (B,) energy.
        Implement your constraints as differentiable penalties.
        """
        raise NotImplementedError("Implement energy_function for your task.")


class SudokuTask(CSPClass):
    def __init__(self, loss_function, accuracy_function, has_labels=True):
        super().__init__(loss_function, accuracy_function, "sudoku", has_labels)

    def process_inputs(self, x, y):
        """
        x, y has shape [10000, 9, 9, (One Hot Embed) 9]
          we want to convert them to [10000, (Embed_size) 9, (Seq_len) 81]
        is_input is a boolean tensor of shape [10000, 81],
          representing if the item in the sequence is a variable or not
        """
        is_input = x.sum(dim=-1, keepdim=True).int() == 0

        N, H, W, embed = x.size()
        x = x.view(N, H * W, embed)
        y = y.view(N, H * W, embed)
        is_input = is_input.view(N, H * W)

        constraint_graph = self.get_constraint_graph_adj_mat()
        constraint_graph = constraint_graph.repeat(N, 1, 1)

        return x, y, constraint_graph, is_input

    def get_data_loaders(self, input_path, labels_path, input_path_val, labels_path_val, input_path_test, labels_path_test, batch_size):
        with open(input_path, 'rb') as f:
            x_in = torch.load(f, weights_only=True).to(torch.float32)
        with open(labels_path, 'rb') as f:
            y_in = torch.load(f, weights_only=True).to(torch.float32)
        with open(input_path_test, 'rb') as f:
            x_in_test = torch.load(f, weights_only=True).to(torch.float32)
        with open(labels_path_test, 'rb') as f:
            y_in_test = torch.load(f, weights_only=True).to(torch.float32)
        with open(input_path_val, 'rb') as f:
            x_in_val = torch.load(f, weights_only=True).to(torch.float32)
        with open(labels_path_val, 'rb') as f:
            y_in_val = torch.load(f, weights_only=True).to(torch.float32)

        x, y, constraint_graph, is_input = self.process_inputs(x_in, y_in)
        sudoku_train = TensorDataset(x, y, constraint_graph, is_input)

        x_test, y_test, constraint_graph, is_input = self.process_inputs(x_in_test, y_in_test)
        sudoku_test = TensorDataset(x_test, y_test, constraint_graph, is_input)

        x_val, y_val, constraint_graph, is_input = self.process_inputs(x_in_val, y_in_val)
        sudoku_val = TensorDataset(x_val, y_val, constraint_graph, is_input)

        train_loader = DataLoader(sudoku_train, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(sudoku_test, batch_size=batch_size, shuffle=False)
        val_loader = DataLoader(sudoku_val, batch_size=batch_size, shuffle=False)

        return train_loader, val_loader, test_loader

    def get_constraint_graph_adj_mat(self):
        N = 81
        adj_mat = torch.zeros((N, N), dtype=torch.bool)

        def get_row_col(idx):
            return idx // 9, idx % 9

        def get_grid(row, col):
            return (row // 3) * 3 + (col // 3)

        for i in range(N):
            for j in range(N):
                row_i, col_i = get_row_col(i)
                row_j, col_j = get_row_col(j)
                same_row = row_i == row_j
                same_col = col_i == col_j
                same_grid = get_grid(row_i, col_i) == get_grid(row_j, col_j)
                adj_mat[i, j] = same_row or same_col or same_grid

        return adj_mat

    def energy_function(self, x: Tensor, constraint_graphs):
        energy = self.loss_function(x)
        return energy


class MaxCutTask(CSPClass):
    def __init__(self, loss_function, accuracy_function, has_labels=False):
        super().__init__(loss_function, accuracy_function, "max_cut", has_labels)

    def get_data_loaders(self, input_path_train, input_path_test, batch_size, vertices_count):
        graph_adj_mat_train = torch.load(input_path_train, weights_only=True)
        inputs_train = torch.zeros(graph_adj_mat_train.size(0), vertices_count, 2)
        var_inds_train = torch.ones(graph_adj_mat_train.size(0), vertices_count, dtype=torch.bool)
        constraint_graphs = self.get_constraint_graph_adj_mat(graph_adj_mat_train)
        train_dataset = TensorDataset(inputs_train, constraint_graphs, var_inds_train)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        graph_adj_mat_test = torch.load(input_path_test, weights_only=True)
        inputs_test = torch.zeros(graph_adj_mat_test.size(0), vertices_count, 2)
        var_inds_test = torch.ones(graph_adj_mat_test.size(0), vertices_count, dtype=torch.bool)
        constraint_graphs = self.get_constraint_graph_adj_mat(graph_adj_mat_test)
        test_dataset = TensorDataset(inputs_test, constraint_graphs, var_inds_test)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True)

        return train_loader, test_loader

    def get_constraint_graph_adj_mat(self, graph_adj_mat):
        batch_size, seq_len, _ = graph_adj_mat.size()
        return graph_adj_mat.bool() + torch.eye(seq_len, seq_len, dtype=torch.bool).repeat(batch_size, 1, 1)

    def energy_function(self, x: Tensor, constraint_graphs):
        energy = self.loss_function(x, constraint_graphs)
        return energy


class MISTask(CSPClass):
    def __init__(self, loss_function, accuracy_function, task_name="mis", has_labels=False):
        super().__init__(loss_function, accuracy_function, task_name, has_labels)

    def get_data_loaders(self, input_path_train, input_path_test, batch_size, vertices_count):
        graph_adj_mat_train = torch.load(input_path_train, weights_only=True)
        inputs_train = self._sample_initial_assignments(graph_adj_mat_train.size(0), vertices_count)
        var_inds_train = torch.ones(graph_adj_mat_train.size(0), vertices_count, dtype=torch.bool)
        constraint_graphs = self.get_constraint_graph_adj_mat(graph_adj_mat_train)
        train_dataset = TensorDataset(inputs_train, constraint_graphs, var_inds_train)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        graph_adj_mat_test = torch.load(input_path_test, weights_only=True)
        inputs_test = self._sample_initial_assignments(graph_adj_mat_test.size(0), vertices_count)
        var_inds_test = torch.ones(graph_adj_mat_test.size(0), vertices_count, dtype=torch.bool)
        constraint_graphs = self.get_constraint_graph_adj_mat(graph_adj_mat_test)
        test_dataset = TensorDataset(inputs_test, constraint_graphs, var_inds_test)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True)

        return train_loader, test_loader

    def _sample_initial_assignments(self, batch_size, vertices_count):
        random_assignments = torch.randint(0, 2, (batch_size, vertices_count))
        one_hot = F.one_hot(random_assignments, num_classes=2).to(torch.float32)
        return one_hot

    def get_constraint_graph_adj_mat(self, graph_adj_mat):
        batch_size, seq_len, _ = graph_adj_mat.size()
        return graph_adj_mat.bool() + torch.eye(seq_len, seq_len, dtype=torch.bool).repeat(batch_size, 1, 1)

    def energy_function(self, x: Tensor, constraint_graphs):
        return self.loss_function(x, constraint_graphs)


class GraphColoringTask(CSPClass):
    def __init__(self, loss_function, accuracy_function, task_name="graph_coloring", has_labels=False):
        super().__init__(loss_function, accuracy_function, task_name, has_labels)

    def get_data_loaders(self, input_path_train, input_path_test, batch_size, vertices_count, colors_count):
        graph_adj_mat_train = torch.load(input_path_train, weights_only=True)
        inputs_train = torch.zeros(graph_adj_mat_train.size(0), vertices_count, colors_count)
        var_inds_train = torch.ones(graph_adj_mat_train.size(0), vertices_count, dtype=torch.bool)
        constraint_graphs = self.get_constraint_graph_adj_mat(graph_adj_mat_train)
        train_dataset = TensorDataset(inputs_train, constraint_graphs, var_inds_train)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        graph_adj_mat_test = torch.load(input_path_test, weights_only=True)
        inputs_test = torch.zeros(graph_adj_mat_test.size(0), vertices_count, colors_count)
        var_inds_test = torch.ones(graph_adj_mat_test.size(0), vertices_count, dtype=torch.bool)
        constraint_graphs = self.get_constraint_graph_adj_mat(graph_adj_mat_test)
        test_dataset = TensorDataset(inputs_test, constraint_graphs, var_inds_test)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True)

        return train_loader, test_loader

    def get_constraint_graph_adj_mat(self, graph_adj_mat):
        batch_size, seq_len, _ = graph_adj_mat.size()
        return graph_adj_mat.bool() + torch.eye(seq_len, seq_len, dtype=torch.bool).repeat(batch_size, 1, 1)

    def energy_function(self, x: Tensor, constraint_graphs):
        energy = self.loss_function(x, constraint_graphs)
        return energy
