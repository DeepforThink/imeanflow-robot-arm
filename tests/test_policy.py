from pathlib import Path

import torch

from imeanflow_robotics import (
    BCPolicy,
    EMAModel,
    FlowMatchingPolicy,
    IMeanFlowConfig,
    IMeanFlowPolicy,
    compute_action_smoothness,
    load_policy_checkpoint,
    save_policy_checkpoint,
)


def test_loss_and_sampling_shapes():
    config = IMeanFlowConfig(
        obs_dim=9,
        action_dim=6,
        horizon=8,
        n_action_steps=4,
        hidden_dim=32,
        num_layers=2,
        num_heads=4,
    )
    policy = IMeanFlowPolicy(config)

    obs = torch.randn(3, config.obs_dim)
    actions = torch.randn(3, config.horizon, config.action_dim)
    action_is_pad = torch.zeros(3, config.horizon, dtype=torch.bool)

    loss, metrics = policy.compute_loss(obs, actions, action_is_pad)
    assert loss.ndim == 0
    assert metrics["loss_u"].ndim == 0
    assert metrics["mse_u"].ndim == 0
    assert metrics["mse_v"].ndim == 0
    loss.backward()

    chunk = policy.sample_action_chunk(obs)
    assert chunk.shape == (3, config.horizon, config.action_dim)

    chunk_flow = policy.sample_action_chunk_flow(obs, num_steps=4)
    assert chunk_flow.shape == (3, config.horizon, config.action_dim)


def test_dual_time_conditioning_distinguishes_t():
    """Verify explicit (t, h) conditioning gives distinct outputs for different t at the same h."""
    torch.manual_seed(0)
    config = IMeanFlowConfig(
        obs_dim=6,
        action_dim=3,
        horizon=8,
        n_action_steps=4,
        hidden_dim=32,
        num_layers=3,
        num_heads=4,
        t_conditioning="th",
    )
    policy = IMeanFlowPolicy(config)
    # Give output head non-zero weights (init is zero-initialized for stable training start).
    torch.nn.init.normal_(policy.model.u_out[-1].weight, std=0.1)

    z = torch.randn(2, config.horizon, config.action_dim)
    obs = torch.randn(2, config.obs_dim)
    h = torch.full((2,), 0.5)
    t_high = torch.full((2,), 1.0)
    t_mid = torch.full((2,), 0.5)

    u_high, _ = policy.model(z, t_high, h, obs, compute_v=False)
    u_mid, _ = policy.model(z, t_mid, h, obs, compute_v=False)
    assert u_high is not None and u_mid is not None
    assert not torch.allclose(u_high, u_mid)


def test_h_only_ablation_mode_still_trains():
    config = IMeanFlowConfig(
        obs_dim=6,
        action_dim=3,
        horizon=8,
        n_action_steps=4,
        hidden_dim=32,
        num_layers=2,
        num_heads=4,
        t_conditioning="h_only",
    )
    policy = IMeanFlowPolicy(config)
    obs = torch.randn(4, config.obs_dim)
    actions = torch.randn(4, config.horizon, config.action_dim)
    loss, _ = policy.compute_loss(obs, actions)
    loss.backward()
    chunk = policy.sample_action_chunk(obs, num_steps=2)
    assert chunk.shape == (4, config.horizon, config.action_dim)


def test_obs_history_and_action_queue_returns_single_action():
    config = IMeanFlowConfig(
        obs_dim=9,
        action_dim=6,
        horizon=8,
        n_action_steps=4,
        n_obs_steps=2,
        hidden_dim=32,
        num_layers=2,
        num_heads=4,
    )
    policy = IMeanFlowPolicy(config)
    for _ in range(6):
        obs = torch.randn(config.obs_dim)
        action = policy.select_action(obs)
        assert action.shape == (1, config.action_dim)


def test_normalizer_ema_and_checkpoint_roundtrip(tmp_path: Path):
    config = IMeanFlowConfig(
        obs_dim=6,
        action_dim=3,
        horizon=8,
        n_action_steps=4,
        n_obs_steps=2,
        hidden_dim=32,
        num_layers=2,
        num_heads=4,
    )
    policy = IMeanFlowPolicy(config)
    obs_data = torch.randn(32, config.obs_dim) * 5.0 + 2.0
    act_data = torch.randn(32, config.horizon, config.action_dim) * 0.5 - 1.0
    policy.fit_normalizer(obs_data, act_data)

    # Verify normalized actions fall inside [-1, 1] and unnormalize accurately.
    act_norm = policy.normalizer.normalize_action(act_data)
    assert act_norm.min() >= -1.001 and act_norm.max() <= 1.001
    assert torch.allclose(policy.normalizer.unnormalize_action(act_norm), act_data, atol=1e-4)

    ema = EMAModel(policy, decay=0.99)
    ema.update(policy)

    ckpt_path = tmp_path / "policy.pt"
    save_policy_checkpoint(ckpt_path, policy, ema=ema)
    loaded, _ = load_policy_checkpoint(ckpt_path, device="cpu", use_ema=True)
    assert isinstance(loaded, IMeanFlowPolicy)
    assert bool(loaded.normalizer.is_fitted.item())

    obs_win = torch.randn(2, config.n_obs_steps, config.obs_dim)
    noise = torch.randn(2, config.horizon, config.action_dim)
    out1 = ema.shadow.sample_action_chunk(obs_win, noise=noise.clone(), num_steps=2)
    out2 = loaded.sample_action_chunk(obs_win, noise=noise.clone(), num_steps=2)
    assert torch.allclose(out1, out2, atol=1e-6)


def test_flow_matching_baseline_and_smoothness(tmp_path: Path):
    config = IMeanFlowConfig(
        obs_dim=6,
        action_dim=3,
        horizon=8,
        n_action_steps=4,
        n_obs_steps=2,
        hidden_dim=32,
        num_layers=2,
        num_heads=4,
    )
    policy = FlowMatchingPolicy(config)
    obs = torch.randn(4, config.n_obs_steps, config.obs_dim)
    actions = torch.randn(4, config.horizon, config.action_dim)
    policy.fit_normalizer(obs, actions)

    loss, metrics = policy.compute_loss(obs, actions)
    assert loss.ndim == 0 and "mse_v" in metrics
    loss.backward()

    chunk = policy.sample_action_chunk(obs, num_steps=4)
    assert chunk.shape == (4, config.horizon, config.action_dim)

    ckpt_path = tmp_path / "fm.pt"
    save_policy_checkpoint(ckpt_path, policy)
    loaded, _ = load_policy_checkpoint(ckpt_path, device="cpu")
    assert isinstance(loaded, FlowMatchingPolicy)

    smooth = compute_action_smoothness(chunk[0])
    assert smooth.mean_step_norm >= 0.0
    assert smooth.mean_accel_sq >= 0.0


def test_bc_baseline_trains_and_roundtrips(tmp_path: Path):
    config = IMeanFlowConfig(
        obs_dim=6,
        action_dim=3,
        horizon=8,
        n_action_steps=4,
        n_obs_steps=2,
        hidden_dim=32,
        num_layers=2,
        num_heads=4,
    )
    policy = BCPolicy(config)
    obs = torch.randn(4, config.n_obs_steps, config.obs_dim)
    actions = torch.randn(4, config.horizon, config.action_dim)
    policy.fit_normalizer(obs, actions)

    loss, metrics = policy.compute_loss(obs, actions)
    assert loss.ndim == 0 and "mse_a" in metrics
    loss.backward()

    chunk = policy.sample_action_chunk(obs)
    assert chunk.shape == (4, config.horizon, config.action_dim)

    ckpt_path = tmp_path / "bc.pt"
    save_policy_checkpoint(ckpt_path, policy)
    loaded, _ = load_policy_checkpoint(ckpt_path, device="cpu")
    assert isinstance(loaded, BCPolicy)

