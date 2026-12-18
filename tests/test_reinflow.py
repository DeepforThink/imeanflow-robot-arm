import torch

from imeanflow_robotics import IMeanFlowConfig, IMeanFlowPolicy
from imeanflow_robotics.reinflow import ObsValueCritic, ReinFlowPolicy, compute_gae


def test_reinflow_chain_sampling_and_logprob_gradients():
    torch.manual_seed(0)
    cfg = IMeanFlowConfig(
        obs_dim=16,
        action_dim=3,
        horizon=8,
        n_action_steps=4,
        n_obs_steps=2,
        hidden_dim=32,
        num_layers=2,
        num_heads=4,
    )
    base_policy = IMeanFlowPolicy(cfg)
    # Simulate a pretrained policy (fresh init uses zero-initialized output layer).
    torch.nn.init.normal_(base_policy.model.u_out[-1].weight, std=0.05)
    rf = ReinFlowPolicy(base_policy, num_steps=2)
    obs = torch.randn(4, cfg.n_obs_steps, cfg.obs_dim)

    chunk, chain_zs, old_lp = rf.sample_chain(obs, sigma=0.05)
    assert chunk.shape == (4, cfg.horizon, cfg.action_dim)
    assert chain_zs.shape == (4, 3, cfg.horizon, cfg.action_dim)
    assert old_lp.shape == (4,)

    new_lp, u_preds = rf.evaluate_chain(obs, chain_zs, sigma=0.05)
    assert len(u_preds) == 2
    assert torch.allclose(new_lp, old_lp, atol=1e-4)

    # Verify gradients flow cleanly into u_head parameters.
    loss = -new_lp.mean()
    loss.backward()
    has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in base_policy.model.u_head.parameters())
    assert has_grad


def test_critic_and_gae_shapes():
    critic = ObsValueCritic(obs_dim=16, n_obs_steps=2, hidden_dim=32)
    obs_norm = torch.randn(10, 2, 16)
    vals = critic(obs_norm)
    assert vals.shape == (10,)

    rewards = torch.ones(10)
    dones = torch.zeros(10)
    dones[4] = 1.0
    dones[9] = 1.0
    adv, ret = compute_gae(rewards, vals.detach(), dones)
    assert adv.shape == (10,)
    assert ret.shape == (10,)
    assert torch.isfinite(adv).all()
    assert torch.isfinite(ret).all()
