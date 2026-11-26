import math
import torch
import wandb
import torch.nn as nn
import sys
import time
from pathlib import Path

from torch import optim
from csptask import CSPClass
from utils import *
from noise import *
from sampler import DiffusionSampler
from evaluator import TrainerEvaluator


class LatentDiffusionTrainer:
    def __init__(self,
                 model: nn.Module,
                 device,
                 train_loader: torch.utils.data.DataLoader,
                 val_loader: torch.utils.data.DataLoader = None,
                 test_loader: torch.utils.data.DataLoader = None,
                 optimizer=None,
                 scheduler=None,
                 csp_task=None,
                 num_epochs: int = 1000,
                 learning_rate: float = 0.001,
                 log_interval: int = 10,
                 model_name: str = "model",
                 anneal_schedule: str = "linear",  # temperature annealing across epochs
                 noise_schedule: str = "linear",  # noise schedule
                 noise_dist: Noise = None,
                 diffusion_steps: int = 5,
                 use_wandb: bool = False,
                 inter_energy: bool = False,
                 checkpoint_dir="saved_models"):

        self.device = device
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.num_epochs = num_epochs
        self.log_interval = log_interval
        self.model_name = model_name
        self.checkpoint_dir = Path(checkpoint_dir)
        self.anneal_schedule = anneal_schedule
        self.diffusion_steps = diffusion_steps
        self.inter_energy = inter_energy

        self.noise_dist = noise_dist
        self.csp_task = csp_task

        self.optimizer = optimizer if optimizer else optim.Adam(self.model.parameters(), lr=learning_rate)
        self.scheduler = scheduler

        self.use_wandb = use_wandb
        self.sampler = DiffusionSampler(self.model, self.csp_task, self.device,
                                        self.diffusion_steps, decode_latent=True)
        self.evaluator = TrainerEvaluator(self.sampler)

    def train(self):

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        best_loss = float("inf")
        best_epoch = 0

        for epoch in range(self.num_epochs):

            self.epoch = epoch
            self.T = self._temperature_annealing(epoch)

            train_loss = self.train_one_epoch()

            if train_loss < best_loss:
                best_loss = train_loss
                best_epoch = epoch

                print(f"Saving model at epoch {epoch} with training loss {train_loss}")
                torch.save(self.model.state_dict(), self.checkpoint_dir / f"{self.model_name}_best.pt")

            if (epoch % self.log_interval) == 0:
                self.eval_one_epoch(loader=self.val_loader, mode="Validation")
                self.eval_one_epoch(inference_steps=self.diffusion_steps * 2, loader=self.test_loader, mode="Test")
                sys.stdout.flush()

        torch.save(self.model.state_dict(), self.checkpoint_dir / f"{self.model_name}_final.pt")
        print(f"Best model saved in epoch {best_epoch}")


    def train_one_epoch(self):

        self.model.train()
        total_loss = 0.0
        total_entropy_loss = 0.0
        total_noise_loss = 0.0
        total_energy_loss = 0.0
        epoch_accuracy = 0.0
        total_instances = 0.0

        for batch_idx, data_instance in enumerate(self.train_loader):

            if self.csp_task.has_labels:
                inputs, labels, constraint_graphs, var_inds = data_instance
                labels = labels.to(self.device)
            else:
                inputs, constraint_graphs, var_inds = data_instance
            inputs = inputs.to(self.device)  # (B,S,V) one-hot or soft
            var_inds = var_inds.to(self.device).bool()  # (B,S) True = updatable
            constraint_graphs = constraint_graphs.to(self.device)

            # initialize latent prior z_T ~ N(0, I)
            z_curr = self.model.sample_prior_z(inputs, var_inds)

            # roll out reverse diffusion: t = [diffusion_steps-1 ... 0]
            entropy_accum = 0.0
            noise_accum = 0.0

            energy_loss = 0.0

            for i in range(self.diffusion_steps):
                t = torch.full((inputs.size(0),),  # (B,)
                               fill_value=self.diffusion_steps - 1 - i,
                               dtype=torch.long, device=self.device)

                # one reverse step: z_t -> z_{t-1}
                out = self.model.make_one_step(
                    z_t=z_curr,
                    t=t,
                    variable_ind=var_inds,
                    binary_constraint_graph=constraint_graphs,
                )

                z_tm1 = out["z_tm1"]  # (B,S,z_dim)
                mu_tm1 = out["mu"]
                logvar_tm1 = out["logvar"]  # (B,S,z_dim)

                # (1) entropy reward of the model reverse kernel q(z_{t-1}|z_t)
                entropy_accum += self._entropy_loss(logvar_tm1, var_inds)

                # (2) forward-kernel match: -log p(z_t | z_{t-1})
                noise_accum += self._noise_loss(z_curr, mu_tm1, logvar_tm1, t=t, var_inds=var_inds)

                z_curr = z_tm1

                # if we want to minimize the energy of all intermediate steps
                if self.inter_energy:
                    x_0 = self.model.sample_from_z(z_curr, tau=self.model.tau, hard=False)  # (B,S,V)
                    energy_loss += self._energy_loss(x_0, constraint_graphs)

            if not self.inter_energy:
                # (3) energy on decoded x_0 (one-hot or soft)
                x_0 = self.model.sample_from_z(z_curr, tau=self.model.tau, hard=False)  # (B,S,V)
                energy_loss = self._energy_loss(x_0, constraint_graphs)

            loss = self._combine_diffusion_loss(entropy_accum, noise_accum, energy_loss)
            accuracy, _ = self.csp_task.accuracy_function.get_accuracy(x_0, constraint_graphs, var_inds)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            total_entropy_loss += entropy_accum.item()
            total_noise_loss += noise_accum.item()
            total_energy_loss += energy_loss.item()
            epoch_accuracy += accuracy.item()
            total_instances += inputs.size(0)

        epoch_accuracy /= total_instances
        total_loss /= (batch_idx + 1)
        total_entropy_loss /= (batch_idx + 1)
        total_noise_loss /= (batch_idx + 1)
        total_energy_loss /= (batch_idx + 1)

        if self.use_wandb:
            wandb.log({f"loss": total_loss, f"entropy_loss": total_entropy_loss, f"noise_loss": total_noise_loss,
                       f"energy_loss": total_energy_loss, f"accuracy": epoch_accuracy})
        print(
            f"Epoch {self.epoch} Loss: {total_loss:.4f}, "f"Entropy Loss: {total_entropy_loss:.4f}, "f"Noise Loss: {total_noise_loss:.4f}, "f"Energy Loss: {total_energy_loss:.4f}, "f"Train constraint accuracy: {epoch_accuracy:.4f}")

        return total_loss

    def eval_one_epoch(self, inference_steps=None, loader=None, model=None, viz=False, break_early=False,
                       mode="Validation"):

        if inference_steps is None:
            inference_steps = self.diffusion_steps
        if loader is None:
            loader = self.test_loader
        if model is None:
            model = self.model

        model.eval()
        with torch.set_grad_enabled(self.model.selection_strategy.requires_grad):
            total_loss = 0.0
            n_batches = 0.0
            total_constraint_acc = 0.0
            total_cell_acc = 0.0
            total_instance_acc = 0.0
            total_batch_instance_count = 0.0
            total_batch_var_count = 0.0

            for batch_idx, data_instance in enumerate(loader):
                if self.csp_task.has_labels:
                    inputs, labels, constraint_graphs, var_inds = data_instance
                    labels = labels.to(self.device)
                else:
                    inputs, constraint_graphs, var_inds = data_instance
                inputs = inputs.to(self.device)  # (B,S,V) one-hot or soft
                var_inds = var_inds.to(self.device).bool()  # (B,S) True = updatable
                constraint_graphs = constraint_graphs.to(self.device)

                _, x_0, _ = self.sampler.sample(
                    inputs=inputs,
                    var_inds=var_inds,
                    constraint_graphs=constraint_graphs,
                    inference_steps=inference_steps,
                    model=model,
                )
                constraint_accuracy, batch_instance_count = self.csp_task.accuracy_function.get_accuracy(x_0, constraint_graphs, var_inds)
                total_constraint_acc += constraint_accuracy

                if self.csp_task.has_labels:
                    cell_acc, instance_acc, batch_instance_count, batch_var_count = self.csp_task.accuracy_function.get_accuracy_exact(
                        x_0, labels, constraint_graphs, var_inds)

                    total_cell_acc += cell_acc
                    total_instance_acc += instance_acc
                    total_batch_var_count += batch_var_count
                total_batch_instance_count += batch_instance_count

                if break_early:
                    break

            total_constraint_acc /= total_batch_instance_count
            total_constraint_acc = total_constraint_acc.item()
            if self.csp_task.has_labels:
                total_cell_acc /= total_batch_var_count
                total_instance_acc /= total_batch_instance_count
                total_cell_acc = total_cell_acc.item()
                total_instance_acc = total_instance_acc.item()
            print(
                f"{mode}: Instance Accuracy: {total_instance_acc}, Cell Accuracy: {total_cell_acc}, Constraint Accuracy: {total_constraint_acc}")
        if break_early:
            return total_instance_acc, total_cell_acc, total_constraint_acc, x_0
        return total_instance_acc, total_cell_acc, total_constraint_acc


    def _combine_diffusion_loss(self, entropy_loss, noise_loss, energy_loss):

        return energy_loss

    def _entropy_loss(self, logvar, var_inds=None):
        """
        Entropy of gaussian: https://gregorygundersen.com/blog/2020/09/01/gaussian-entropy/
        absorb 1/2 into the log as 1/2*(loge)
        Differential entropy of diagonal Gaussian q(z_{t-1}|z_t):
          H = 0.5 * sum_{d} [log(2πe) + log σ^2]
        logvar: (B,S,z_dim)
        Returns scalar (batch mean), masking non-updatable variables if provided.
        """
        # per-element entropy
        h_elem = 0.5 * (math.log(2 * math.pi * math.e) + logvar)  # (B,S,z_dim)

        if var_inds is not None:
            mask = var_inds.unsqueeze(-1).type_as(h_elem)  # (B,S,1)
            h_elem = h_elem * mask

        # sum over S and z_dim → per-sample
        h_per_sample = h_elem.sum(dim=(1, 2))  # (B,)
        return h_per_sample.mean()

    def _energy_loss(self, x0_onehot_soft, constraint_graphs):
        """
        Delegates to your CSP energy (returns (B,)). Reduce to scalar.
        You can optionally pass var_inds inside CSP if you want to ignore givens there.
        """
        energy_per_sample = self.csp_task.energy_function(x0_onehot_soft, constraint_graphs)  # (B,)
        return energy_per_sample.mean()

    def _noise_loss(self, z_t, mu_tm1, logvar_tm1, t, var_inds=None):
        """
        log-likelihood of expected value of forward kernel E_q[p(x_t | x_{t-1})].
        Returns scalar.
        """
        # expected log p per-sample (B,)
        logp = self.noise_dist.calc_noise_loss(z_t, mu_tm1, logvar_tm1, t, var_inds)
        return logp.mean()

    def _temperature_annealing(self, epoch):
        if self.anneal_schedule == "linear":
            if self.num_epochs <= 1:
                return 0.0
            frac = 1.0 - epoch / (self.num_epochs - 1)
            return float(max(0.0, min(1.0, frac)))
        else:
            raise ValueError("schedule not implemented")


class LatentDiffusionTrainerNoEntropy(LatentDiffusionTrainer):
    def _combine_diffusion_loss(self, entropy_loss, noise_loss, energy_loss):
        """Minimize task energy and maximize forward noise log probability."""
        return - self.T * noise_loss + energy_loss


class LatentDiffusionTrainerFull(LatentDiffusionTrainer):
    def _combine_diffusion_loss(self, entropy_loss, noise_loss, energy_loss):
        """Minimize task energy and reward noise matching and reverse-kernel entropy."""
        return - self.T * entropy_loss - self.T * noise_loss + energy_loss
