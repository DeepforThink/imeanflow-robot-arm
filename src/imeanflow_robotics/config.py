from dataclasses import dataclass


@dataclass
class IMeanFlowConfig:
    """Configuration for conditional iMeanFlow and Flow Matching action generation."""

    obs_dim: int = 16
    action_dim: int = 6
    horizon: int = 16
    n_action_steps: int = 8
    n_obs_steps: int = 1

    hidden_dim: int = 256
    num_layers: int = 6
    num_heads: int = 8
    mlp_ratio: float = 4.0
    dropout: float = 0.0

    # Time conditioning:
    # - "th": explicit (t, h=t-r) dual-time conditioning (recommended for low-dim robotics)
    # - "h_only": interval-only h=t-r conditioning (kept for ablation comparison)
    t_conditioning: str = "th"

    # Logit-normal sampling for t and r.
    p_mean: float = -0.4
    p_std: float = 1.0
    ratio: float = 0.5

    # Loss balancing.
    norm_p: float = 0.5
    norm_eps: float = 0.01
    v_loss_weight: float = 1.0

    # Optimization / EMA metadata.
    use_ema: bool = True
    ema_decay: float = 0.995

    # Inference.
    num_inference_steps: int = 2

    def __post_init__(self) -> None:
        if self.hidden_dim % self.num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if self.n_action_steps > self.horizon:
            raise ValueError("n_action_steps must be <= horizon")
        if self.n_obs_steps < 1:
            raise ValueError("n_obs_steps must be >= 1")
        if not 0.0 <= self.ratio <= 1.0:
            raise ValueError("ratio must be in [0, 1]")
        if self.t_conditioning not in ("th", "h_only"):
            raise ValueError("t_conditioning must be 'th' or 'h_only'")
        if not 0.0 <= self.ema_decay < 1.0:
            raise ValueError("ema_decay must be in [0, 1)")
