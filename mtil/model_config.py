from dataclasses import dataclass


@dataclass
class SpectralConfig:
    """Multi-domain task-incremental Spectral MoE model settings."""

    experts_num: int = 32
    topk: int = 4
    spectral_moe: bool = True
    spectral_n_frequency: int = 3000
    spectral_scale: float = 300.0
    spectral_seed: int = 777
    dcp: bool = True
    dcp_null_threshold: float = 1e-6
    eta_min: float = 0.95
    eta_max: float = 1.0
    eta_gamma: float = 2.0
    task_id: int = 0
    apply_moe: bool = True
    is_train: bool = False
    ffn_adapt: bool = True
    ffn_adapt_where: str = "AdapterDoubleEncoder"
    ffn_option: str = "parallel"
    ffn_num: int = 64
    autorouter: bool = False
    dcp_task_balance: bool = False
