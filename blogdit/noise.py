import math
import torch
from torch import Tensor
from abc import abstractmethod


class Noise:
    def __init__(self, name):
        self.noise_type = name

    @abstractmethod
    def calc_noise_loss(self, z_t, mu_tm1, logvar_tm1, t, var_inds):
        pass

    @abstractmethod
    def get_forward_step_logp(self, z_t, z_tm1, t, var_inds):
        pass

    @staticmethod
    def _log_normal(x: Tensor, mean: Tensor, std: Tensor, eps: float = 1e-12):
        var = (std ** 2).clamp_min(eps)
        return -0.5 * ( (x - mean) ** 2 / var + 2 * torch.log(std.clamp_min(eps)) + math.log(2 * math.pi) )


class GaussianVENoise(Noise):
    """
    Forward kernel p(z_t | z_{t-1}) with scheduled variance/snr.
    """

    def __init__(self, name, num_steps, schedule="linear", sigma_min=0.1, sigma_max=1.0):
        super().__init__(name)
        self.num_steps = num_steps
        self.schedule = schedule
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max

    def get_sigma(self, t):
        """
        t: (B,) or (B,1) integer step in [0, num_steps]
        returns (B,1,1) broadcastable sigma
        """
        t = t.float().clamp(0, self.num_steps).view(-1, 1, 1)
        if self.schedule == "linear":
            s = self.sigma_min + (self.sigma_max - self.sigma_min) * (t / self.num_steps)
        elif self.schedule == "log":  # geometric in sigma
            r = self.sigma_max / self.sigma_min
            s = self.sigma_min * (r ** (t / self.num_steps))
        elif self.schedule == "constant":
            s = torch.ones_like(t) * self.sigma_max
        else:
            raise ValueError(f"Unknown schedule: {self.schedule}")
        return s


    def get_forward_step_logp(self, z_t, z_tm1, t, var_inds):
        """
        Log p(x_t | x_{t-1}) per sample (sum over dims).
        - x_t, x_tm1: (B,S,D)
        Returns: (B,) log-prob aggregated over (S,D).
        """
        sigma_t = self.get_sigma(t)  # (B,1,1)
        logp = self._log_normal(z_t, z_tm1, sigma_t)  # (B,S,D)

        # zero-out givens
        m = var_inds.unsqueeze(-1).to(z_t.dtype)     # (B,S,1)
        logp = logp * m

        return logp.sum(dim=(1, 2))  # (B,)


    def calc_noise_loss(self, z_t, mu_tm1, logvar_tm1, t, var_inds=None):
        """
        E_{q(z_{t-1}|z_t)}[ log N(z_t; z_{t-1}, sigma_t^2 I) ]    → (B,)
        = -0.5 * [ (||z_t - mu||^2 + trace(Σ)) / sigma_t^2 + D * (log(2π) + 2 log sigma_t) ]
        """

        sigma_t = self.get_sigma(t)
        var_q = logvar_tm1.exp()
        diff2 = (z_t - mu_tm1).pow(2)
        if var_inds is not None:
            mask = var_inds.unsqueeze(-1).to(z_t.dtype)
            diff2 = diff2 * mask
            var_q = var_q * mask
        inv_sigma2 = (sigma_t ** 2).reciprocal().view(-1)
        quad = (diff2.sum(dim=(1, 2)) + var_q.sum(dim=(1, 2))) * inv_sigma2
        return -0.5 * quad  # Omit terms independent of the model parameters.
