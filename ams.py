from abc import ABC, abstractmethod

import torch
import torch.nn.functional as F


class AdaptiveMaskSelection(ABC):
    def __init__(self, name, requires_grad=False):
        self.name = name
        self.requires_grad = requires_grad

    @abstractmethod
    def make_selection(self, **kwargs):
        raise NotImplementedError


class RandomSelection(AdaptiveMaskSelection):

    def __init__(self):
        super(RandomSelection, self).__init__(name='RandomSelection')

    def make_selection(self, threshold, inputs):
        """Sample each eligible variable independently with probability 1 - threshold."""
        variable_ind = inputs["variable_ind"]

        noise = torch.rand(variable_ind.shape, device=variable_ind.device)
        mask = (noise > threshold)

        return variable_ind & mask



class CriticalSelection(AdaptiveMaskSelection):

    def __init__(self, loss_function, use_constraint_graph=False):
        super(CriticalSelection, self).__init__(name='CriticalSelection')
        self.loss_function = loss_function
        self.use_constraint_graph = use_constraint_graph

    def make_selection(self, threshold, inputs):
        """Favor variables with larger loss gradients with respect to their latent logits."""
        variable_ind = inputs["variable_ind"]
        z_t = inputs["z_t"]
        if self.use_constraint_graph:
            binary_graph = inputs["binary_constraint_graph"]

        top_prob = 1 - threshold
        alpha = 1
        eps = 1e-8

        with torch.enable_grad():
            z_t_clone = z_t.clone().detach().requires_grad_(True)
            predictions = F.softmax(z_t_clone, dim=-1)
            if self.use_constraint_graph:
                loss = self.loss_function(predictions, binary_graph)
            else:
                loss = self.loss_function(predictions)
            loss = loss.sum()
            gradients = torch.autograd.grad(loss, z_t_clone, retain_graph=False, create_graph=False, allow_unused=False)[0]
            scores = gradients.detach().norm(p=1, dim=-1)

        mean = scores.mean(dim=-1, keepdim=True)
        std = scores.std(dim=-1, keepdim=True)
        scores_norm = (scores - mean) / (std + eps)

        probs = torch.sigmoid(alpha * scores_norm)  # bias by score
        avg_probs = probs.mean(dim=-1, keepdim=True)  # average over variables
        scale = top_prob / (avg_probs + eps)
        probs_scaled = (probs * scale).clamp(max=1.0)
        mask = torch.rand_like(probs_scaled) < probs_scaled

        return variable_ind & mask


class MarginSelection(AdaptiveMaskSelection):

    def __init__(self):
        super(MarginSelection, self).__init__(name='MarginSelection')

    def make_selection(self, threshold, inputs):
        """Favor variables with a smaller gap between their two highest class probabilities."""
        variable_ind = inputs["variable_ind"]
        z_t = inputs["z_t"]

        top_prob = 1 - threshold
        alpha = 1
        eps = 1e-8

        confidence = F.softmax(z_t, dim=-1)
        top2_vals, _ = torch.topk(confidence, k=2, dim=-1)  # shape [batch_size, var_count, 2]
        scores = top2_vals[..., 0] - top2_vals[..., 1]  # shape [batch_size, var_count]

        mean = scores.mean(dim=-1, keepdim=True)
        std = scores.std(dim=-1, keepdim=True)
        scores_norm = (scores - mean) / (std + eps)

        # NOTE: we use -alpha here since we want the lowest scores to have highest probs
        probs = torch.sigmoid(-alpha * scores_norm)  # bias by score
        avg_probs = probs.mean(dim=-1, keepdim=True)  # average over variables
        scale = top_prob / (avg_probs + eps)
        probs_scaled = (probs * scale).clamp(max=1.0)
        mask = torch.rand_like(probs_scaled) < probs_scaled

        return variable_ind & mask



class RelatedSelection(AdaptiveMaskSelection):

    def __init__(self, use_constraint_graph=False, name='RelatedSelection'):
        super(RelatedSelection, self).__init__(name=name)
        self.use_constraint_graph = use_constraint_graph
        if not self.use_constraint_graph:
            self.sudoku_M = self.make_sudoku_incidence()

    def make_sudoku_incidence(self):
        """
        Build a (27, 81) incidence matrix M where:
          - rows 0..8   : row constraints
          - rows 9..17  : column constraints
          - rows 18..26 : box constraints
        M[c, v] = 1 if variable v participates in constraint c, else 0.
        """
        rows = torch.arange(9)           # 0..8
        cols = torch.arange(9)           # 0..8

        # Flattened cell indices
        rr = rows.repeat_interleave(9)                  # [0,0,...,1,1,...,8]
        cc = cols.repeat(9)                             # [0..8, 0..8, ...]
        # Box index 0..8
        bb = (rr // 3) * 3 + (cc // 3)

        # One-hot per cell: 81 × 9
        M_row = F.one_hot(rr, num_classes=9).T          # 9 × 81 (row constraints)
        M_col = F.one_hot(cc, num_classes=9).T          # 9 × 81 (col constraints)
        M_box = F.one_hot(bb, num_classes=9).T          # 9 × 81 (box constraints)

        M = torch.cat([M_row, M_col, M_box], dim=0)  # 27 × 81
        return M.to(torch.float32)

    def make_selection(self, threshold, inputs):
        """Sample constraints and select their eligible variables (Sudoku cells or graph edge endpoints)."""

        variable_ind = inputs["variable_ind"]

        if not self.use_constraint_graph:
            noise = torch.rand(variable_ind.size(0), 27, device=variable_ind.device)
            constraint_mask = (noise > threshold)
            variable_mask = (constraint_mask.to(torch.float32) @ self.sudoku_M.to(variable_ind.device)) > 0  # (B, 81) bool

        else:
            binary_graph = inputs["binary_constraint_graph"]
            constraint_graph = torch.tril(binary_graph, diagonal=-1)

            top_prob = 1 - threshold
            top_prob_scaled = top_prob * constraint_graph.size(-1) / constraint_graph.sum(dim=(1, 2))
            threshold_scaled = 1 - top_prob_scaled

            noise = torch.rand(constraint_graph.shape, device=variable_ind.device)
            constraint_mask = (noise > threshold_scaled.view(-1,1,1)) & constraint_graph
            variable_mask = torch.any(constraint_mask, dim=-1) | torch.any(constraint_mask, dim=-2)

        return variable_ind & variable_mask


SELECTION_STRATEGIES = {
    "random": lambda loss, graph: RandomSelection(),
    "margin": lambda loss, graph: MarginSelection(),
    "critical": lambda loss, graph: CriticalSelection(loss, graph),
    "related": lambda loss, graph: RelatedSelection(graph),
}


def get_selection_strategy(name, loss_function, use_constraint_graph=False):
    try:
        build = SELECTION_STRATEGIES[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported selection strategy: {name}") from exc
    return build(loss_function, use_constraint_graph)
