import torch


class DiffusionSampler:
    """
    Inference helper for trained diffusion CSP/COP models.

    Trainers own optimization and checkpoints. Sampler owns reverse-diffusion
    rollout and decoding during iterative inference.
    """

    def __init__(self, model, csp_task, device, diffusion_steps, decode_latent=True):
        self.model = model
        self.csp_task = csp_task
        self.device = device
        self.diffusion_steps = diffusion_steps
        self.decode_latent = decode_latent

    def sample_prior(self, inputs, var_inds):
        return self.model.sample_prior_z(inputs, var_inds)

    def decode(self, z):
        if self.decode_latent:
            return self.model.sample_from_z(z)
        return z

    def make_step(self, z_curr, iter_step, total_steps, inputs, var_inds, constraint_graphs):
        scaled_step = iter_step * self.diffusion_steps // total_steps
        t = torch.full(
            (inputs.size(0),),
            fill_value=self.diffusion_steps - 1 - scaled_step,
            dtype=torch.long,
            device=self.device,
        )
        with torch.set_grad_enabled(self.model.selection_strategy.requires_grad):
            return self.model.make_one_step(
                z_t=z_curr,
                t=t,
                variable_ind=var_inds,
                binary_constraint_graph=constraint_graphs,
            )

    def sample(self, inputs, var_inds, constraint_graphs, inference_steps=None, model=None):
        model_orig = self.model
        if model is not None:
            self.model = model

        try:
            steps = inference_steps if inference_steps is not None else self.diffusion_steps
            z_curr = self.sample_prior(inputs, var_inds)
            last_out = None
            for i in range(steps):
                last_out = self.make_step(
                    z_curr=z_curr,
                    iter_step=i,
                    total_steps=steps,
                    inputs=inputs,
                    var_inds=var_inds,
                    constraint_graphs=constraint_graphs,
                )
                z_curr = last_out["z_tm1"]
            return z_curr, self.decode(z_curr), last_out
        finally:
            self.model = model_orig
