import math
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class FeedForward(nn.Module):
    def __init__(self, hidden_size: int, expand_size: int, act: nn.Module = nn.GELU,
                 drop: float = 0.1, bias: bool = True):
        super().__init__()

        self.fc1 = nn.Linear(hidden_size, expand_size, bias=bias)
        self.act = act()
        self.fc2 = nn.Linear(expand_size, hidden_size, bias=bias)
        self.drop = nn.Dropout(drop)

    def forward(self, x: Tensor):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class MultiHeadAttention(nn.Module):
    def __init__(self, embedding_size, hidden_size, head_count=8, dropout=0, normalize_energy=False, rpe="no"):
        super().__init__()
        self.tf_hidden_size = hidden_size  # transformer hidden state size
        self.head_count = head_count  # number of attention heads

        self.Q = nn.Linear(embedding_size, hidden_size * head_count)
        self.K = nn.Linear(embedding_size, hidden_size * head_count)
        self.V = nn.Linear(embedding_size, hidden_size * head_count)

        self.drop_out = nn.Dropout(dropout)
        self.projection = nn.Linear(hidden_size * head_count, hidden_size)

        self.normalize_energy = normalize_energy
        self.rpe = rpe
        if rpe == "mask":
            self.rpe_c = float('-inf')
        elif rpe == "learned":
            self.rpe_c = nn.Parameter(torch.ones(1))
        else:
            self.rpe_c = 0

    def forward(self, x, rpe=None):
        # input x has the shape: (batch_size, sequence_len, token_embedding_size)

        batch_size, seq_len, _ = x.size()

        # Q(x), K(x), V(x) has shape (batch, sequence_len,  num_heads * transformer_hidden_size)
        # after reshape, qkv all have size (batch x head_count x seq_length x hidden_size)
        queries = self.reshape_qkv(self.Q(x), batch_size, seq_len)
        keys = self.reshape_qkv(self.K(x), batch_size, seq_len)
        values = self.reshape_qkv(self.V(x), batch_size, seq_len)

        energy = torch.einsum('bhqd, bhkd -> bhqk', queries, keys)

        energy = energy / math.sqrt(self.tf_hidden_size)

        if rpe is not None:
            if self.rpe == "mask":
                if rpe.dim() == 2:
                    energy = energy.masked_fill(rpe.view(batch_size, 1, 1, seq_len), float('-inf'))
                elif rpe.dim() == 3:
                    energy = energy.masked_fill(rpe.view(batch_size, 1, seq_len, seq_len), float('-inf'))
            else:
                if rpe.dim() == 2:
                    energy = energy + rpe.view(batch_size, 1, 1, seq_len) * self.rpe_c
                elif rpe.dim() == 3:
                    energy = energy + rpe.view(batch_size, 1, seq_len, seq_len) * self.rpe_c

        attention = F.softmax(energy, dim=-1)  # softmax over k for each q
        attention = self.drop_out(attention)

        out = torch.einsum('bhal, bhld -> bhad', attention, values)
        out = out.permute(0, 2, 1, 3)  # [Batch, Seq_len, Head, Hidden_dims]
        out = out.reshape(batch_size, seq_len, self.tf_hidden_size * self.head_count)
        out = self.projection(out)  # [batch_size, seq_len]

        return out

    def reshape_qkv(self, x, batch_size, seq_length):
        # first reshape (batch, sequence_len,  num_heads * transformer_hidden_size) to (batch, sequence_len,  num_heads, transformer_hidden_size)
        x = x.reshape(batch_size, seq_length, self.head_count, self.tf_hidden_size)
        # then permute to get size (batch, num_heads,  sequence_len, transformer_hidden_size)
        x = x.permute(0, 2, 1, 3)
        return x

class MultiHeadAttentionFast(MultiHeadAttention):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def forward(self, x, rpe=None):
        # input x has the shape: (batch_size, sequence_len, token_embedding_size)

        batch_size, seq_len, _ = x.size()

        # Q(x), K(x), V(x) has shape (batch, sequence_len,  num_heads * transformer_hidden_size)
        # after reshape, qkv all have size (batch x head_count x seq_length x hidden_size)
        queries = self.reshape_qkv(self.Q(x), batch_size, seq_len)
        keys = self.reshape_qkv(self.K(x), batch_size, seq_len)
        values = self.reshape_qkv(self.V(x), batch_size, seq_len)

        attn_mask = None
        if rpe is not None:
            if self.rpe == "mask":
                # Invert the block mask because SDPA expects True for allowed positions.
                if rpe.dim() == 2:
                    attn_mask = ~rpe.view(batch_size, 1, 1, seq_len).expand(-1, self.head_count, seq_len, -1)
                elif rpe.dim() == 3:
                    attn_mask = ~rpe.view(batch_size, 1, seq_len, seq_len).expand(-1, self.head_count, -1, -1)
            else:
                # Additive bias — pass as float mask
                if rpe.dim() == 2:
                    attn_mask = rpe.view(batch_size, 1, 1, seq_len) * self.rpe_c
                elif rpe.dim() == 3:
                    attn_mask = rpe.view(batch_size, 1, seq_len, seq_len) * self.rpe_c

        out = F.scaled_dot_product_attention(
            queries, keys, values,
            attn_mask=attn_mask,
            dropout_p=self.drop_out.p if self.training else 0.0,
            scale=1.0 / math.sqrt(self.tf_hidden_size),
        )

        out = out.permute(0, 2, 1, 3)  # [Batch, Seq_len, Head, Hidden_dims]
        out = out.reshape(batch_size, seq_len, self.tf_hidden_size * self.head_count)
        out = self.projection(out)  # [batch_size, seq_len]

        return out

class TransformerBlock(nn.Module):
    def __init__(self, embedding_size: int, hidden_size: int, num_heads: int, expand_size: int,
                 attention: nn.Module = MultiHeadAttention, act: nn.Module = nn.GELU,
                 attn_drop: float = 0.1, ffn_drop: float = 0.1,
                 bias: bool = True, rpe="no"):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size)
        self.attn = attention(
            embedding_size=embedding_size, hidden_size=hidden_size, head_count=num_heads, dropout=attn_drop, rpe=rpe
        )

        self.norm2 = nn.LayerNorm(hidden_size)
        self.ffn = FeedForward(
            hidden_size=hidden_size, expand_size=expand_size, act=act,
            drop=ffn_drop, bias=bias,
        )

    def forward(self, x: Tensor, rpe=None):
        # normalize input then add residual to attention output
        x = x + self.attn(self.norm1(x), rpe)
        # normalize input then add residual to feedforward output
        return x + self.ffn(self.norm2(x))


class EmbeddingLayer(nn.Module):
    def __init__(self, embedding_size, vocab_size=None):
        super().__init__()
        self.embedding_layer = nn.Embedding(vocab_size, embedding_size)

    def forward(self, x):
        batch_size, seq_len, input_size = x.size()
        if input_size != 1:  # if input is represented as one-hot, retrieve the index
            x_index = torch.argmax(x, dim=-1)
        else:
            x_index = x.squeeze(-1)  # change (batch_size, seq_len, 1) to just (batch_size, seq_len)
        x = self.embedding_layer(x_index)  # outputs (batch_size, seq_len, input_size
        return x


class FixedAbsolutePositionalEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"dim must be even, got {dim}")
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        # buffer so it moves with .to(device) / .cuda(), not saved in state_dict by default
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor) -> torch.Tensor:

        pos = position_ids.to(self.inv_freq.device).float().unsqueeze(-1)           # (..., 1)
        sinusoid_inp = pos * self.inv_freq                                           # (..., dim//2)
        emb = torch.cat((sinusoid_inp.sin(), sinusoid_inp.cos()), dim=-1)            # (..., dim)
        return emb


class EmbeddingMixer(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_weight = nn.Parameter(torch.ones(1))
        self.subset_weight = nn.Parameter(torch.ones(1))
        self.position_weight = nn.Parameter(torch.ones(1))
        self.time_weight = nn.Parameter(torch.ones(1))

    def forward(self, token_embeds, position_embeds, time_embeds, mask_embeds, mask_inds=None):
        """
        token_embeds: (batch_size, seq_len, embed_dim)
        mask_embeds: (embed_dim)
        position_embeds: (batch_size, seq_len, embed_dim), or None when absolute positional encoding is disabled
        """

        if position_embeds is None:
            position_embeds = torch.zeros_like(token_embeds)

        output_embeds = self.token_weight * token_embeds + self.position_weight * position_embeds
        if time_embeds is not None:
            output_embeds = output_embeds + self.time_weight * time_embeds
        if mask_inds is not None and mask_embeds is not None:
            output_embeds[mask_inds] = output_embeds[mask_inds] + self.subset_weight * mask_embeds

        return output_embeds


class ConsFormer(nn.Module):

    def __init__(self,
                 input_size: int,
                 embedding_size: int,
                 hidden_size: int,
                 num_heads: int,
                 expand_size: int,
                 output_size: int = 1,
                 attention: nn.Module = MultiHeadAttention,
                 act: nn.Module = nn.GELU,
                 drop_out: float = 0,
                 bias: bool = True,
                 num_layers=1,
                 vocab_size=None,
                 subset_threshold=0,
                 ape_dim=1,
                 mixing_strategy="add",
                 tau=0.1,
                 rpe="mask",
                 no_gumbel=False,
                 task="sudoku",
                 max_steps=5,
                 time_embed="sine",
                 z_embed="tokenized",
                 subset_embed=True,
                 subset_schedule="constant",
                 subset_annealed=0.3,
                 selection_strategy=None,
                 init_scale=1,
                 init_ratio=0.5,
                 ape_type="fixed",
                 ):

        super().__init__()

        self.hidden_size = hidden_size
        self.embedding_size = embedding_size

        self.subset_embedding = nn.Parameter(torch.empty(embedding_size).uniform_(-1, 1)) if subset_embed else None

        if z_embed != "tokenized" or mixing_strategy != "add" or ape_type != "fixed":
            raise ValueError("Expected tokenized value embeddings, additive mixing and fixed positional encoding")
        self.z_embedding = EmbeddingLayer(embedding_size, vocab_size=input_size if vocab_size is None else vocab_size)

        self.subset_schedule = subset_schedule
        self.min_ratio = subset_annealed

        if ape_dim not in (0, 1, 2):
            raise ValueError(f"Expected ape_dim to be 0, 1 or 2, got {ape_dim}")
        self.positional_encoding = FixedAbsolutePositionalEmbedding(embedding_size // ape_dim) if ape_dim else None

        self.max_steps = max_steps
        self.time_embed = time_embed

        self.init_scale = init_scale
        self.init_ratio = init_ratio

        self.embedding_mixer = EmbeddingMixer()
        self.transformer_blocks = nn.ModuleList([TransformerBlock(embedding_size=embedding_size,
                                                                  hidden_size=hidden_size, num_heads=num_heads,
                                                                  expand_size=expand_size,
                                                                  attention=attention, act=act, bias=bias,
                                                                  attn_drop=drop_out, ffn_drop=drop_out, rpe=rpe) for _
                                                 in range(num_layers)])
        self.classifier = nn.Linear(hidden_size, 1)

        # Gaussian mean and log-variance heads for the reverse step.
        self.z_mu_head = nn.Linear(hidden_size, input_size)
        self.z_logvar_head = nn.Linear(hidden_size, input_size)

        self.subset_improvement = True if subset_threshold > 0 else False
        self.subset_threshold = subset_threshold
        self.selection_strategy = selection_strategy
        self.ape_dim = ape_dim
        self.tau = tau
        self.no_gumbel = no_gumbel

        self.task = task

    def _get_mask_indices(self, x: Tensor):
        """
        x has size (batch_size, seq_len, embedding_size)
        we want a mask of size (batch_size, seq_len) representing the items need to be masked (ie the variables not yet assigned)
        in the tensor, they are represented by a embedding consisting only of zeros
        """
        mask = torch.sum(x, dim=-1) == 0  # check if none of the elements is 1 (i.e., sum is 0)
        return mask

    def _get_pos_embedding(self, x):
        """
        get the absolute positional embedding. Currently hard-coded for the implemented tasks
        (dim 1 for graph coloring/max cut/MIS, dim 2 for Sudoku).
        """

        batch_size = x.size(0)

        if self.ape_dim == 1:
            position_ids = torch.arange(x.size(1), device=x.device).repeat(batch_size, 1)
            pos = self.positional_encoding(position_ids)

        elif self.ape_dim == 2:
            # currently hard coded for sudoku
            position_ids_x = torch.arange(9, device=x.device).repeat(9)
            position_ids_y = torch.arange(9, device=x.device).repeat_interleave(9)

            position_ids_x = position_ids_x.repeat(batch_size, 1)
            position_ids_y = position_ids_y.repeat(batch_size, 1)

            position_embeds_x = self.positional_encoding(position_ids_x)
            position_embeds_y = self.positional_encoding(position_ids_y)

            pos = torch.cat((position_embeds_x, position_embeds_y), dim=-1)

        elif self.ape_dim == 0:
            pos = None

        return pos

    def forward(self,
                z_t: Tensor,                         # latent at step t (continuous)
                t: Tensor,                           # shape (batch,) or (batch, 1)
                binary_constraint_graph=None,
                variable_ind=None
                ):
        """
        variable_ind is a boolean tensor with size (batch_size, seq_len)
          indicating which indices in seq_len are variables allowed to be updated
          for example, it will be False for the given numbers in a sudoku board.

        Predict reverse-kernel params and categorical logits from z_t and step t.
        No sampling; no masking of outputs to givens here.

        """

        batch_size, seq_len, _ = z_t.size()

        z_embedding = self.z_embedding(z_t)
        pos = self._get_pos_embedding(z_t)

        t_emb = None

        input_embeddings = self.embedding_mixer(z_embedding, pos, t_emb, self.subset_embedding, variable_ind)

        x = input_embeddings
        rpe = ~binary_constraint_graph.bool()
        for block in self.transformer_blocks:
            x = block(x, rpe)

        z_tm1_mu     = self.z_mu_head(x)        # (B, S, z_dim)      ← latent space
        z_tm1_logvar = self.z_logvar_head(x)    # (B, S, z_dim)

        return {"h": x, "z_tm1_mu": z_tm1_mu, "z_tm1_logvar": z_tm1_logvar, "z_embedding": input_embeddings}

    def make_one_step(self, z_t, t, variable_ind=None, binary_constraint_graph=None):

        inputs = {"z_t": z_t, "variable_ind": variable_ind, "binary_constraint_graph": binary_constraint_graph}

        if self.subset_improvement:
            variable_ind = self._sample_subset_pre_model(t, inputs)

        out = self.forward(
            z_t=z_t, t=t,
            binary_constraint_graph=binary_constraint_graph,
            variable_ind=variable_ind,
        )

        mu, logvar = out["z_tm1_mu"], out["z_tm1_logvar"]

        logvar = logvar.clamp(min=-20.0, max=10.0)

        z_tm1 = mu

        x_0 = self.sample_from_z(z_tm1)  # z_t are actually x_0 from prev iter, for the purpose of recreating consformer

        # keep givens fixed (mask False = given)
        if variable_ind is not None:
            mask = variable_ind.unsqueeze(-1).expand_as(x_0)   # (B,S,1) → (B,S,z_dim)
            z_tm1 = torch.where(mask, x_0, z_t)

        return {"z_tm1": z_tm1, "mu": mu, "logvar": logvar, "var_inds": variable_ind}

    def _sample_subset_pre_model(self, t, inputs):
        """
        var_inds is a boolean tensor with size (batch_size, seq_len)
        We want to randomly turn "off" some of the variables to be updated
        ie, among the True indices, sample a subset to update to False randomly based on gausian noise
        return the updated var_inds
        """

        # reduce the subset ratio by annealing (1-threshold)
        # ex. subset_threshold = 0.3 (70% selected), anneal 1-0.3=0.7 to 0.4, threshold is now 1-0.4=0.6 (40% selected)
        if self.subset_schedule == "constant":
            threshold = self.subset_threshold
        else:
            threshold = 1 - self._get_subset_ratio(t, 1 - self.subset_threshold, self.min_ratio)

        updated_var_inds = self.selection_strategy.make_selection(threshold, inputs)

        return updated_var_inds

    def _get_subset_ratio(self, t, max_ratio, min_ratio=None):
        min_ratio = self.min_ratio if min_ratio is None else min_ratio
        t = t.float().clamp(0, self.max_steps).view(-1)
        t = t[0].squeeze().item()

        if self.subset_schedule == "linear":
            ratio = min_ratio + (max_ratio - min_ratio) * (t / self.max_steps)
        elif self.subset_schedule == "log":  # geometric in the block size ratio
            r = max_ratio / min_ratio
            ratio = min_ratio * (r ** (t / self.max_steps))
        elif self.subset_schedule == "constant":
            ratio = max_ratio
        elif self.subset_schedule == "random":
            ratio = random.uniform(min_ratio, max_ratio)
        else:
            raise ValueError(f"Unknown schedule: {self.subset_schedule}")
        return ratio

    def sample_prior_z(self, x, var_inds=None):
        random_assign = torch.softmax(torch.rand(x[var_inds].size()), dim=-1)
        x[var_inds] = random_assign.to(var_inds.device)
        return x

    def sample_from_z(self, z, tau=None, hard=False):
        tau = self.tau if tau is None else tau
        if self.no_gumbel:
          return F.softmax(z / tau, dim=-1)
        return F.gumbel_softmax(z, tau=tau, hard=hard, dim=-1)


class LatentConsFormer(ConsFormer):
    def __init__(self, *args, **kwargs):
        super(LatentConsFormer, self).__init__(*args, **kwargs)

    def sample_prior_z(self, x, var_inds=None):
        # z_T ~ N(0, I) in latent space (B, S, input_dim)
        B, S, D = x.size()
        z = torch.randn(B, S, D, device=x.device) * self.init_scale

        if self.init_ratio != 0.5:
            # note, currently this is hard coded for binary problems like MIS
            p_t = torch.tensor(self.init_ratio, device=x.device, dtype=x.dtype)
            bias = torch.log(p_t) - torch.log1p(-p_t)  # logit(p)
            z[..., 1] += bias

        if var_inds is not None:
            z = self._clamp_givens_in_logits(z, x, var_inds)
        return z

    def _clamp_givens_in_logits(self, z_logits, x_givens_onehot, variable_ind, big=30.0) -> torch.Tensor:
        """
        Force givens to remain the same category in *logit* space.
        - z_logits: (B,S,V)
        - x_givens_onehot: (B,S,V) one-hot/soft of givens (0 for unknowns is fine)
        - variable_ind: (B,S) bool, True = free variable, False = given
        - big: how sharp to clamp (+big on given class, -big on others)
        """
        # mask True at givens
        givens_mask = (~variable_ind).unsqueeze(-1)  # (B,S,1)

        # build a logits template with +big on the given class, -big elsewhere
        clamped = torch.where(x_givens_onehot.bool(),
                              torch.full_like(z_logits, big),
                              torch.full_like(z_logits, -big))
        # only replace logits at givens
        return torch.where(givens_mask, clamped, z_logits)

    def make_one_step(self, z_t, t, variable_ind=None, binary_constraint_graph=None):

        inputs = {"z_t": z_t, "variable_ind": variable_ind, "binary_constraint_graph": binary_constraint_graph}

        if self.subset_improvement:
            variable_ind = self._sample_subset_pre_model(t, inputs)

        out = self.forward(
            z_t=z_t, t=t,
            binary_constraint_graph=binary_constraint_graph,
            variable_ind=variable_ind,
        )

        mu, logvar = out["z_tm1_mu"], out["z_tm1_logvar"]

        logvar = logvar.clamp(min=-20.0, max=10.0)

        z_tm1 = mu

        # keep givens fixed (mask False = given)
        if variable_ind is not None:
            mask = variable_ind.unsqueeze(-1).expand_as(z_tm1)   # (B,S,1) → (B,S,z_dim)
            z_tm1 = torch.where(mask, z_tm1, z_t)

        return {"z_tm1": z_tm1, "mu": mu, "logvar": logvar, "var_inds": variable_ind}


class DiffusionConsFormer(LatentConsFormer):
    def __init__(self, *args, **kwargs):
        super(DiffusionConsFormer, self).__init__(*args, **kwargs)

    def make_one_step(self, z_t, t, variable_ind=None, binary_constraint_graph=None):

        inputs = {"z_t": z_t, "variable_ind": variable_ind, "binary_constraint_graph": binary_constraint_graph}

        if self.subset_improvement:
            variable_ind = self._sample_subset_pre_model(t, inputs)

        out = self.forward(
            z_t=z_t, t=t,
            binary_constraint_graph=binary_constraint_graph,
            variable_ind=variable_ind,
        )

        mu, logvar = out["z_tm1_mu"], out["z_tm1_logvar"]

        logvar = logvar.clamp(min=-20.0, max=10.0)

        eps = torch.randn_like(mu)
        z_tm1 = mu + torch.exp(0.5 * logvar) * eps

        # keep givens fixed (mask False = given)
        if variable_ind is not None:
            mask = variable_ind.unsqueeze(-1).expand_as(z_tm1)   # (B,S,1) → (B,S,z_dim)
            z_tm1 = torch.where(mask, z_tm1, z_t)

        return {"z_tm1": z_tm1, "mu": mu, "logvar": logvar, "var_inds": variable_ind}


class TimeDependentDiffusionConsformer(DiffusionConsFormer):

    def __init__(self, *args, **kwargs):
        super(TimeDependentDiffusionConsformer, self).__init__(*args, **kwargs)
        if self.time_embed == "token":
            self.timestep_embed = nn.Embedding(self.max_steps + 1, self.embedding_size)
        elif self.time_embed == "sine":
            self.timestep_embed = FixedAbsolutePositionalEmbedding(self.embedding_size)
        else:
            raise ValueError(f"Unknown time embedding type: {self.time_embed}")

    def forward(self,
                z_t: Tensor,                         # latent at step t (continuous)
                t: Tensor,                           # shape (batch,) or (batch, 1)
                binary_constraint_graph=None,
                variable_ind=None
                ):
        """
        variable_ind is a boolean tensor with size (batch_size, seq_len)
          indicating which indices in seq_len are variables allowed to be updated
          for example, it will be False for the given numbers in a sudoku board.

        Predict reverse-kernel params and categorical logits from z_t and step t.
        No sampling; no masking of outputs to givens here.

        """

        batch_size, seq_len, _ = z_t.size()

        z_embedding = self.z_embedding(z_t)
        pos = self._get_pos_embedding(z_t)

        # Time embedding (broadcast to sequence length)
        t = t.view(batch_size, 1).clamp_min(0).clamp_max(self.max_steps)
        t_emb = self.timestep_embed(t)                   # (B, 1, D_emb)
        t_emb = t_emb.expand(-1, seq_len, -1)      # (B, S, D_emb)

        input_embeddings = self.embedding_mixer(z_embedding, pos, t_emb, self.subset_embedding, variable_ind)

        x = input_embeddings
        rpe = ~binary_constraint_graph.bool()
        for block in self.transformer_blocks:
            x = block(x, rpe)

        z_tm1_mu     = self.z_mu_head(x)        # (B, S, z_dim)      ← latent space
        z_tm1_logvar = self.z_logvar_head(x)    # (B, S, z_dim)

        return {"h": x, "z_tm1_mu": z_tm1_mu, "z_tm1_logvar": z_tm1_logvar, "z_embedding": input_embeddings}
