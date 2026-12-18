# Method Notes

This repository implements a no-CFG conditional **iMeanFlow** policy alongside a
matched **Flow Matching** baseline for robotic action chunk generation.

## 1. Flow Setup

For a normalized action chunk $x \in [-1, 1]^{H \times A}$ and Gaussian noise
$e \sim \mathcal{N}(0, I)$, define the linear interpolation path:

$$z_t = (1 - t)\, x + t\, e, \qquad v_{\text{target}} = e - x$$

The policy is conditioned on a normalized observation history
$\text{obs} \in \mathbb{R}^{T_o \times D_{\text{obs}}}$ (default $T_o = 2$ for
contact tasks like Franka Push-Block so velocity/contact cues are observable).

## 2. Explicit $(t, h)$ Dual-Time Conditioning

A critical nuance when adapting Mean Flows from high-dimensional image latents
to low-dimensional robotic action chunks is time identifiability:

- In high-dimensional image latents, $\|z_t\|$ tightly concentrates around the
  noise level $t$.
- In low-dimensional action spaces (e.g. $16 \times 3$ Cartesian chunks), $z_t$
  does **not** reliably reveal $t$. If a network only receives $h = t - r$, then
  a 2-step sampler ($1.0 \to 0.5$ and $0.5 \to 0.0$) feeds the exact same
  `h = 0.5` at both steps, and $\partial_t u$ is forced to zero inside the JVP.

Therefore, `IMeanFlowTransformer` explicitly conditions on **both** current flow
time $t$ and interval length $h = t - r$:

$$u_\theta(z_t, t, h, \text{obs}), \qquad v_\theta(z_t, t, h=0, \text{obs})$$

An ablation toggle (`t_conditioning="h_only"`) is preserved so `scripts/nfe_benchmark.py`
and `scripts/franka_train.py` can directly measure the empirical gain of `(t, h)`
over `h_only`.

## 3. iMeanFlow Objective with Consistent $v$-Head Supervision

1. Compute the auxiliary instantaneous velocity once at $h = 0$:
   $$\hat{v} = v_\theta(z_t, t, 0, \text{obs})$$
   This single forward pass is used both for the auxiliary velocity regression
   loss and (detached) as the tangent direction $v_{\text{tangent}} = \text{sg}(\hat{v})$,
   guaranteeing 100% train/inference consistency at $h = 0$.
2. Evaluate the total derivative of $u_\theta(z_t, t, t - r, \text{obs})$ along
   $(v_{\text{tangent}}, \mathrm{d}t = 1, \mathrm{d}r = 0)$ via `torch.func.jvp`:
   $$\frac{\mathrm{d}u}{\mathrm{d}t} = \partial_z u \cdot v_{\text{tangent}} + \partial_t u + \partial_h u$$
3. Form the compound iMeanFlow target and regress against the network-independent
   ground-truth velocity $v_{\text{target}} = e - x$:
   $$V = u_\theta(z_t, t, h, \text{obs}) + (t - r)\,\text{sg}\!\left(\frac{\mathrm{d}u}{\mathrm{d}t}\right)$$
   $$\mathcal{L} = \mathcal{L}_{\text{adaptive}}(V, v_{\text{target}}) + \lambda_v\,\mathcal{L}_{\text{adaptive}}(\hat{v}, v_{\text{target}})$$

## 4. Few-Step Inference & Matched Baseline

At inference time, only the shared trunk and $u$-head are executed (`compute_v=False`),
matching the exact per-NFE compute of `FlowMatchingTransformer`:

```text
z ~ N(0, I)
for t -> r in linspace(1, 0, NFE + 1):
    h = t - r
    z = z - h * u(z, t, h, obs)
action_chunk = unnormalize(z)
```

Both policies use the same `LinearNormalizer` (saved inside `state_dict`) and
EMA shadow weights (`EMAModel`).

## 5. Online 2-Step ReinFlow PPO (IL + RL Fine-Tuning)

Because iMeanFlow generates action chunks in $K = 2$ steps, we can turn the
2-step Euler sampler into a stochastic denoising MDP by injecting small
Gaussian exploration noise $\sigma_k$ at each step:

$$\mu_k = z^{(k)} - h_k\, u_\theta(z^{(k)}, t_k, h_k, \text{obs}), \qquad z^{(k+1)} \sim \mathcal{N}(\mu_k, \sigma_k^2 I)$$

This gives an exact closed-form joint log-probability over the 2-step chain
without expensive ODE divergence estimation:

$$\log \pi_\theta(z^{(1)}, z^{(2)} \mid z^{(0)}, \text{obs}) = \log \mathcal{N}(z^{(1)}; \mu_0, \sigma_0^2 I) + \log \mathcal{N}(z^{(2)}_{:T_a}; \mu_{1,:T_a}, \sigma_1^2 I)$$

We optimize `u_head` end-to-end with clipped PPO + GAE over dense obstacle-aware
chunk rewards and a reference-policy MSE anchor $\beta_{\text{ref}}\,\|u_\theta - u_{\text{ref}}\|^2$
to preserve both Left and Right multimodal routes.

## 6. Why No CFG?

Classifier-free guidance amplifies weak text/class prompts in image generation
but requires an unconditional branch. Robot action generation is strongly
conditioned by robot proprioception and task state; direct conditional
generation avoids misleading no-op guidance knobs.
