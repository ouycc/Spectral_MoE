# --------------------------------------------------------
# References:
# https://github.com/jxhe/unify-parameter-efficient-tuning
# --------------------------------------------------------

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _spectral_indices(out_features, in_features, expert_id, num_experts, n_frequency, seed):
    """Assign disjoint Hermitian pairs; each slot has two real degrees of freedom."""
    if num_experts <= 0 or not 0 <= expert_id < num_experts:
        raise ValueError("expert_id must index the expert bank.")
    # Interior columns have their conjugates in the omitted half of the spectrum.
    interior_cols = (in_features - 1) // 2
    interior_count = out_features * interior_cols
    # In DC and (for even widths) Nyquist columns, keep only the positive rows.
    # Self-conjugate bins are real-only, so exclude them from the complex-pair budget.
    boundary_cols = 1 + int(in_features % 2 == 0)
    boundary_rows = (out_features - 1) // 2
    num_pairs = interior_count + boundary_cols * boundary_rows
    per_expert = min(n_frequency, num_pairs // num_experts)
    if per_expert <= 0:
        raise ValueError("SpectralAdapter needs at least one conjugate pair per expert.")

    generator = torch.Generator().manual_seed(int(seed))
    order = torch.randperm(num_pairs, generator=generator)
    start = expert_id * per_expert
    slots = order[start:start + per_expert]
    interior = slots < interior_count
    rows = torch.empty_like(slots)
    cols = torch.empty_like(slots)
    if interior_cols:
        rows[interior] = slots[interior] // interior_cols
        cols[interior] = slots[interior] % interior_cols + 1
    if boundary_rows:
        boundary = slots[~interior] - interior_count
        rows[~interior] = boundary % boundary_rows + 1
        cols[~interior] = (boundary // boundary_rows) * (in_features // 2)
    return rows, cols, per_expert


class SpectralAdapter(nn.Module):
    def __init__(
            self,
            d_model=None,
            bottleneck=None,
            dropout=0.0,
            adapter_scalar=300.0,
            expert_id=0,
            num_experts=1,
            n_frequency=3000,
            seed=777,
            **kwargs):
        super().__init__()
        del bottleneck, kwargs
        self.n_embd = d_model
        self.dropout = dropout
        self.scale = float(adapter_scalar)
        self.out_features = d_model
        self.in_features = d_model

        rows, cols, per_expert = _spectral_indices(
            self.out_features,
            self.in_features,
            expert_id,
            num_experts,
            n_frequency,
            seed,
        )
        self.n_frequency = per_expert
        self.register_buffer("freq_pairs", torch.stack((rows, cols)), persistent=True)
        self.coef_real = nn.Parameter(torch.zeros(per_expert))
        self.coef_imag = nn.Parameter(torch.zeros(per_expert))

    @property
    def freq_rows(self):
        return self.freq_pairs[0]

    @property
    def freq_cols(self):
        return self.freq_pairs[1]

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        if prefix + "freq_rows" in state_dict or prefix + "freq_cols" in state_dict:
            raise RuntimeError(
                f"{prefix}uses the legacy single-bin spectral mask. "
                "Use the original code for this checkpoint or retrain with conjugate-pair masks."
            )
        if prefix + "coef_real" in state_dict and prefix + "freq_pairs" not in state_dict:
            raise RuntimeError(f"{prefix}is missing the frequency pairs for its spectral coefficients.")
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def delta_weight(self):
        dtype = torch.complex64
        if self.coef_real.dtype == torch.float64:
            dtype = torch.complex128
        spectrum = torch.zeros(
            self.out_features,
            self.in_features // 2 + 1,
            device=self.coef_real.device,
            dtype=dtype,
        )
        coef = torch.complex(self.coef_real.float(), self.coef_imag.float())
        if dtype == torch.complex128:
            coef = torch.complex(self.coef_real.double(), self.coef_imag.double())
        spectrum[self.freq_rows, self.freq_cols] = coef
        # irfft2 supplies the omitted columns. Complete conjugacy within the
        # stored boundary columns as well, using the same learnable coefficient.
        positive_rows = (self.out_features - 1) // 2
        if positive_rows:
            boundary_cols = (0, self.in_features // 2) if self.in_features % 2 == 0 else (0,)
            for col in boundary_cols:
                spectrum[-positive_rows:, col] = spectrum[1:positive_rows + 1, col].flip(0).conj()
        weight = torch.fft.irfft2(
            spectrum,
            s=(self.out_features, self.in_features),
            dim=(-2, -1),
            norm="ortho",
        )
        return weight * self.scale

    def forward(self, x, add_residual=True, residual=None):
        residual = x if residual is None else residual
        weight = self.delta_weight().to(dtype=x.dtype, device=x.device)
        out = F.linear(x, weight)
        out = F.dropout(out, p=self.dropout, training=self.training)
        if add_residual:
            out = out + residual
        return out


class Adapter(nn.Module):
    def __init__(self,
                 d_model=None,
                 bottleneck=None,
                 dropout=0.0,
                 init_option="lora",
                 adapter_scalar="1.0",
                 adapter_layernorm_option="in"):
        super().__init__()
        self.n_embd = d_model if d_model is None else d_model
        self.down_size = bottleneck

        #_before
        self.adapter_layernorm_option = adapter_layernorm_option

        self.adapter_layer_norm_before = None
        if adapter_layernorm_option == "in" or adapter_layernorm_option == "out":
            self.adapter_layer_norm_before = nn.LayerNorm(self.n_embd)

        if adapter_scalar == "learnable_scalar":
            self.scale = nn.Parameter(torch.ones(1))
        else:
            self.scale = float(adapter_scalar)

        self.down_proj = nn.Linear(self.n_embd, 64)
        self.non_linear_func = nn.ReLU()
        self.up_proj = nn.Linear(self.down_size, self.n_embd)

        self.dropout = dropout
        if init_option == "bert":
            raise NotImplementedError
        elif init_option == "lora":
            with torch.no_grad():
                nn.init.kaiming_uniform_(self.down_proj.weight, a=math.sqrt(5))
                nn.init.zeros_(self.up_proj.weight)
                nn.init.zeros_(self.down_proj.bias)
                nn.init.zeros_(self.up_proj.bias)

    def forward(self, x, add_residual=True, residual=None):

        residual = x if residual is None else residual
        if self.adapter_layernorm_option == 'in': #  none
            x = self.adapter_layer_norm_before(x)

        down = self.down_proj(x)
        down = self.non_linear_func(down)
        down = nn.functional.dropout(down, p=self.dropout, training=self.training)
        up = self.up_proj(down)

        up = up * self.scale

        if self.adapter_layernorm_option == 'out': #  none
            up = self.adapter_layer_norm_before(up)

        if add_residual:  # False
            output = up + residual
        else:
            output = up
        return output
