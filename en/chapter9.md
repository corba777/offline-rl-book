---
layout: default
title: "Chapter 9: Physics-Informed Offline RL"
lang: en
ru_url: /ru/chapter9/
prev_chapter:
  url: /en/chapter8/
  title: "Model-Based Offline RL (MOPO, MOReL)"
next_chapter:
  url: /en/chapter10/
  title: "Industrial Applications"
permalink: "/offline-rl-book/en/chapter9/"
---

# Chapter 9: Physics-Informed Offline RL

> *"A black-box model that fits the data perfectly inside the training distribution is still useless if it predicts that energy is not conserved outside it."*

---

## Why Physics?

Chapters 4–8 treated the world as a black box: we fed in states and actions, observed next states and rewards, and let neural networks figure out the rest. For benchmark tasks like MuJoCo locomotion this is fine – the environment is a simulation, data is plentiful, and there are no hard physical constraints that must hold.

Industrial processes are different. Three things distinguish them:

**Data is scarce and narrow.** A manufacturing line runs in a small region of its theoretical operating envelope – the operator keeps it there deliberately. An offline dataset from six months of normal operation may contain almost no examples of the process near its physical limits. Any model that tries to reason about those regions is extrapolating, with nothing in the data to correct it.

**Physical laws are partially known.** For most industrial systems, engineers know a great deal: conservation of mass and energy, thermodynamic relationships, transport delays, first-order dynamics with measured time constants. This knowledge is imperfect (real systems have unmeasured disturbances, aging equipment, composition variation) but it is not zero. Ignoring it wastes a free source of information.

**Violations of physics are costly.** A policy that violates a mass balance might command an impossible setpoint. A model that predicts temperature decreasing when heat is added is not just inaccurate – it will produce a control policy that actively damages the process. In a simulator a bad action only earns a low reward; on a real line a physical violation can be irreversible.

Physics-informed offline RL exploits known structure in three places:

1. **Reward shaping** – encode physical constraints as soft penalties in the reward signal
2. **Hybrid dynamics model** – replace the pure black-box ensemble with a model that starts from known physics and learns the unknown residual
3. **Constrained policy optimization** – projection for limits that must hold at every step, and Lagrangian duality for budgets on expected cost

Each is a layer on top of the algorithms of Chapters 4–8, not a replacement for them.

---

## Part I: Physics as Reward Shaping

### The Idea

The simplest way to use physics: add penalty terms to the reward whenever the system violates known constraints. This works with *any* offline RL algorithm – CQL, IQL, MOPO – without changing the algorithm itself.

For a constraint $g(s, a, s') \leq 0$, where a larger value means a worse violation, define the penalized reward:

$$\tilde{r}(s, a, s') = r(s, a) - \lambda \cdot \max\bigl(0,\ g(s, a, s')\bigr)$$

The $\max(0, \cdot)$ activates the penalty only when the constraint is violated; inside the feasible region it contributes nothing. $\lambda$ controls the trade-off between reward maximization and constraint satisfaction. The penalty turns a constrained problem – maximize reward while respecting the constraint – into an ordinary MDP with a modified reward, which any offline RL algorithm can solve directly. What that convenience costs is the subject of the next subsection.

The same constraint functions appear in two roles in this chapter and the next, and it helps to keep them apart. Applied to logged or synthetic transitions as a **reward penalty**, $g$ discourages the *policy* from steering the process toward states that violate the constraint. Applied to the predictions of a learned dynamics model, the same functions check whether the *model* is physically consistent; there they act as a training loss or a diagnostic, not as a reward. Bounds and conservation laws serve both roles. Monotonicity and first-order consistency checks are mainly about the model: on real logged data they flag transitions that the simple physics fails to explain.

### The Price of a Soft Penalty

How far is the solution of the penalized problem from that of the constrained one? Write the discounted violation of a policy as

$$V_+(\pi) = \mathbb{E}_\pi\Bigl[\sum_t \gamma^t \max\bigl(0,\ g(s_t, a_t, s_{t+1})\bigr)\Bigr] \geq 0,$$

and take as the constrained problem: maximize $J(\pi)$ subject to $V_+(\pi) = 0$ – the constraint holds, with probability one, along the policy's trajectories.

**Theorem 9.1 (price of a soft penalty).** Let $|r| \leq R_{max}$, let the constrained problem be feasible with optimal policy $\pi^*$, and let $\hat\pi_\lambda$ be an optimal policy of the penalized MDP. Then

$$J(\hat\pi_\lambda) \geq J(\pi^*), \qquad V_+(\hat\pi_\lambda) \leq \frac{J(\hat\pi_\lambda) - J(\pi^*)}{\lambda} \leq \frac{2\,R_{max}}{(1-\gamma)\,\lambda}.$$

*Proof in Appendix 9.A.*

The penalized problem never loses reward against the constrained one: whatever $\hat\pi_\lambda$ earns above $J(\pi^*)$ it pays for with violations, and the violation shrinks as $1/\lambda$. If $\hat\pi_\lambda$ happens to be violation-free, it is optimal for the constrained problem as well. A large $\lambda$ pushes the solution toward feasibility, but the penalty then dominates the reward and makes the optimization harder. The theorem is about exact optima. An offline learner only approximates $\hat\pi_\lambda$ from logs, so the bound says how $\lambda$ trades reward for violations; it does not certify that a trained policy is safe.

### Types of Physical Constraints

**Monotone relationships.** Many physical relationships are guaranteed to be monotone. Viscosity of a liquid decreases with temperature (for most fluids in normal operating ranges). Conversion in a reactor increases with residence time up to some limit. If the learned dynamics model predicts the wrong sign, it is physically wrong.

On logged transitions, for a variable $x$ known to fall during normal operation, the constraint compares the observed change with its allowed sign:

$$g_{mono}(s, a, s') = \max(0,\; x' - x - \delta_{noise})$$

As a training loss for a dynamics model, compare the predicted increment of variable $i$, $\Delta\hat{s}_i(s, a) = \hat{s}'_i - s_i$, with the sign of its physical increment $\Delta s_{phys,i}(s, a)$:

$$g_{mono}(s, a) = \max\bigl(0,\; -\Delta\hat{s}_i(s, a) \cdot \text{sign}\,\Delta s_{phys,i}(s, a)\bigr),$$

which penalizes a predicted change whose direction opposes the known physics and is differentiable in the model's output. Only the first form fits `PhysicsRewardWrapper`, whose constraints see a transition $(s, a, s')$ and no model.

**Conservation laws.** Mass and energy must balance. For a mixing process with input flows $q_{in}$ and output flow $q_{out}$ and a tank of volume $V$:

$$\frac{dV}{dt} = q_{in} - q_{out}$$

If a discrete-time model predicts $V_{t+1}$ inconsistent with this, the violation magnitude is:

$$g_{mass}(s_t, s_{t+1}) = \max\Bigl(0,\; \bigl| V_{t+1} - V_t - \Delta t (q_{in,t} - q_{out,t}) \bigr| - \delta\Bigr)$$

where $\delta$ is a tolerance for measurement noise and unmodeled flows.

**Feasibility bounds.** Physical state variables have hard limits from thermodynamics, equipment ratings, or safety considerations. Temperature cannot exceed the boiling point of the medium. Concentration cannot be negative. A valve position is in $[0, 1]$.

$$g_{bounds}(s) = \sum_i \max(0,\ s_i - s_i^{max}) + \max(0,\ s_i^{min} - s_i)$$

### Implementation

> 📄 Full code: [`physics_informed.py`](https://github.com/corba777/offline-rl-book/blob/main/code/physics_informed.py)

```python
class PhysicsRewardWrapper:
    """
    Wraps any reward function with physics-based penalty terms.

    Constraints are callables g(state, action, next_state) -> tensor of shape
    (batch,), returning a non-negative violation magnitude (0 = satisfied).
    Negative values are clipped to 0, so a constraint never acts as a bonus.

    Usage:
        reward_fn = PhysicsRewardWrapper(
            base_reward=my_reward,
            constraints=[mass_balance_constraint, temperature_bound],
            lambdas=[10.0, 5.0],
        )
        r_phys = reward_fn(state, action, next_state)
    """

    def __init__(self, base_reward, constraints, lambdas):
        assert len(constraints) == len(lambdas)
        self.base_reward = base_reward
        self.constraints = constraints
        self.lambdas     = lambdas

    def __call__(self,
                 state:      torch.Tensor,
                 action:     torch.Tensor,
                 next_state: torch.Tensor) -> torch.Tensor:
        r = self.base_reward(state, action, next_state)
        for g, lam in zip(self.constraints, self.lambdas):
            violation = g(state, action, next_state)        # (batch,) >= 0
            # (batch, 1) - (batch,) would silently broadcast to (batch, batch)
            assert violation.shape == r.shape
            r = r - lam * violation.clamp(min=0.0)       # a violation is never a bonus
        return r
```

**Example constraint – first-order dynamics consistency:**

A first-order process with known time constant $\tau$ and gain $K$ satisfies:

$$x_{t+1} \approx x_t + \frac{\Delta t}{\tau}(K \cdot u_t - x_t)$$

If the learned model's prediction deviates significantly from this, the deviation is a constraint violation:

```python
def first_order_constraint(state, action, next_state,
                           state_idx=0, action_idx=0,
                           tau=10.0, K=0.8, dt=1.0, tol=0.05):
    """
    Physics penalty: the next state should be consistent with
    first-order dynamics x_{t+1} ≈ x_t + dt/tau * (K*u - x_t).
    """
    x      = state[:, state_idx]     # process variable
    u      = action[:, action_idx]   # control input
    x_phys = x + (dt / tau) * (K * u - x)
    x_pred = next_state[:, state_idx]
    return torch.clamp(torch.abs(x_pred - x_phys) - tol, min=0.0)
```

### Choosing $\lambda$

The penalty weight $\lambda$ has the same role as $\alpha$ in CQL: too small and violations persist; too large and the policy becomes overly conservative, ignoring the reward signal. Theorem 9.1 says how fast violations fall with $\lambda$; it does not say which $\lambda$ to pick.

The book's code calibrates $\lambda$ with `calibrate_lambda` in `physics_informed.py`, which Chapter 10 reuses. It compares two per-step quantities measured on the dataset – the average reward magnitude $\overline{|r|}$ and a reference violation $C_{ref}$, the largest violation in the whole dataset (or, with `quantile=0.95`, a high quantile of the violations, which one outlier cannot move; and a small tolerance, with a warning, if there are none) – and sets

$$\lambda = k \cdot \frac{\overline{|r|}}{C_{ref}}, \qquad k = 10 \text{ by default},$$

so that a violation of size $C_{ref}$ costs as much as $k$ average steps of reward. The units work out: $\lambda g$ is a reward whatever the units of $g$. If $g$ is measured in different units, $\lambda$ rescales inversely and the penalty does not change; if rewards are scaled up, $\lambda$ scales up with them. This is still a heuristic, not a guarantee – $k$ encodes how bad a violation is relative to ordinary tracking error, which is an engineering judgment.

```python
def calibrate_lambda(dataset, constraint_fn, base_reward_fn,
                     cost_ratio=10.0, tol=1e-3, quantile=None, device='cpu'):
    # The whole dataset: logs are often sorted by regime, and a prefix can miss
    # the rare episodes in which violations happen.
    s  = torch.FloatTensor(dataset['states']).to(device)
    a  = torch.FloatTensor(dataset['actions']).to(device)
    s2 = torch.FloatTensor(dataset['next_states']).to(device)
    with torch.no_grad():
        g      = constraint_fn(s, a, s2)
        r_mean = base_reward_fn(s, a, s2).abs().mean().item()
    pos = g[g > 0]
    if len(pos) == 0:
        c_ref = tol      # no violations in the data: the code warns here
    elif quantile is None:
        c_ref = max(pos.max().item(), tol)
    else:
        c_ref = max(torch.quantile(pos, quantile).item(), tol)
    return cost_ratio * r_mean / c_ref
```

Compute both quantities in the same units the penalty will be applied in: if the agent trains on normalized states and rewards, evaluate the constraint on de-normalized states and divide the penalty by the same reward scale (Chapter 10 does exactly this). After calibrating, check the result directly: on training data a typical violation should be clearly expensive without dominating the reward.

---

## Part II: Hybrid Dynamics Models

### The Limitation of Pure Black-Box Ensembles

In Chapter 8, the dynamics ensemble is a pure neural network: it learns $\hat{T}(s' | s, a)$ entirely from data. This works well when:
- The dataset covers the state-action space densely
- The model is evaluated near the training distribution

Outside the data support, a pure black-box model will extrapolate in whatever direction its weights happen to point – which often violates physics. The epistemic uncertainty from ensemble disagreement partially guards against this, but it cannot distinguish "uncertain because data is sparse" from "uncertain because the model is physically wrong."

A **hybrid model** splits the prediction into two parts:

$$s'_{hybrid} = \underbrace{f_{phys}(s, a)}_{\text{known physics}} + \underbrace{f_{NN}(s, a; \theta)}_{\text{learned residual}}$$

The physics component $f_{phys}$ is an analytical function derived from domain knowledge – it has no trainable parameters and is exact by assumption but incomplete (it misses unmodeled effects, disturbances, nonlinearities). The neural residual $f_{NN}$ learns what the physics gets wrong. Because the residual is unconstrained, the sum no longer obeys a conservation law exactly even when $f_{phys}$ does; "starts from physics" is the accurate description, not "respects physics". One practical trap: $f_{phys}$ is written in physical units, while the networks usually train on normalized states. Apply the physics to de-normalized states and re-normalize its output before adding the residual; Chapter 10's `Units` helper does exactly this, and skipping it makes the physics prior silently wrong.

### Why This Helps Offline RL

**Better extrapolation – if the residual is kept small.** The physics component provides a principled prediction even where data is sparse. A plain MLP residual, however, does not shrink to zero away from the data: like any neural network with SiLU or ReLU units, it extrapolates in whatever direction its weights happen to point. To get the intended fallback to physics, make the residual distance-aware – penalize its magnitude, or scale it down as inputs move away from the training data.

**Smaller residuals = easier learning.** If the physics model captures 80% of the dynamics, the neural network only needs to learn the remaining 20%. With the same dataset size, the residual model tends to converge faster and generalize better – provided the physics is structurally right. How much easier is easy to state. The hybrid's error is exactly the residual network's error on its target $\delta^* = f^* - f_{phys}$, where $f^*$ is the true dynamics; the physics error does not add to it, because the residual absorbs it. So the hybrid wins when $\delta^*$ is easier to learn than $f^*$. Variance is a rough proxy for that: $\operatorname{Var}(\delta^*) < \operatorname{Var}(f^*)$ exactly when $2\operatorname{Cov}(f^*, f_{phys}) > \operatorname{Var}(f_{phys})$. Correlating with the truth is not enough; the physics has to track it. A model with the right sign but twice the true gain already gains nothing.

**Uncertainty: a caveat rather than a gain.** Ensemble disagreement now measures uncertainty about the residual only. Every member shares the same `physics_fn`, so where the physics itself is wrong the members agree, and the ensemble reports low uncertainty exactly where it should report high. Combined with MOReL's HALT threshold, this can extend the KNOWN region into places where the model is wrong. Ensembling over physics parameters (for example, sampling $\tau$ and $K$ from plausible ranges) or distance-aware residuals reduce the problem.

### Formalization

Let $f_{phys}(s, a)$ be the known physics model (deterministic, no parameters). The residual network predicts a Gaussian over the residual:

$$\hat{f}_{NN}(s, a; \theta) = \bigl(\mu_\theta(s, a),\ \sigma^2_\theta(s, a)\bigr)$$

The full prediction is a drop-in replacement for the probabilistic models of MOPO and MOReL:

$$s' \sim \mathcal{N}\!\bigl(f_{phys}(s, a) + \mu_\theta(s, a),\ \text{diag}\,\sigma^2_\theta(s, a)\bigr)$$

Training minimizes the NLL of the residual $\delta = s' - f_{phys}(s, a)$:

$$\mathcal{L}(\theta) = \mathbb{E}_{(s,a,s') \sim \mathcal{D}} \!\left[\frac{\|\delta - \mu_\theta\|^2}{2\sigma^2_\theta} + \frac{1}{2}\log \sigma^2_\theta \right]$$

This is identical to training the probabilistic ensemble in Chapter 8, except the *target* is the residual $\delta$ rather than the full $s'$.

### Implementation

```python
class HybridDynamicsNet(nn.Module):
    """
    Hybrid dynamics model: physics baseline + learned residual.

    Args:
        state_dim:   dimensionality of state
        action_dim:  dimensionality of action
        physics_fn:  callable (state, action) -> next_state_physics
                     Must operate on torch.Tensor inputs.
        hidden_dim:  residual network hidden size
    """

    def __init__(self, state_dim: int, action_dim: int,
                 physics_fn,
                 hidden_dim: int = 128):
        super().__init__()
        self.physics_fn = physics_fn

        inp = state_dim + action_dim
        self.trunk = nn.Sequential(
            nn.Linear(inp, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
        )
        self.mean_head    = nn.Linear(hidden_dim, state_dim)
        self.log_var_head = nn.Linear(hidden_dim, state_dim)

        # Tighter log_var bounds than a pure black box: residuals are smaller
        self.min_log_var = nn.Parameter(-8.0 * torch.ones(state_dim))
        self.max_log_var = nn.Parameter(-1.0 * torch.ones(state_dim))

    def forward(self, state: torch.Tensor,
                action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (mean_next_state, log_var). Mean = physics + residual."""
        with torch.no_grad():                   # analytical, no gradient
            phys = self.physics_fn(state, action)

        h = self.trunk(torch.cat([state, action], -1))
        residual_mean = self.mean_head(h)
        log_var       = self.log_var_head(h)
        log_var = self.max_log_var - F.softplus(self.max_log_var - log_var)
        log_var = self.min_log_var + F.softplus(log_var - self.min_log_var)
        return phys + residual_mean, log_var

    def nll_loss(self, state: torch.Tensor, action: torch.Tensor,
                 next_state: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """Gaussian NLL of the full next_state; `mean` already includes the physics, so the network fits the residual."""
        mean, log_var = self.forward(state, action)
        var  = log_var.exp()
        nll  = 0.5 * (log_var + (next_state - mean).pow(2) / var)
        loss = nll.sum(-1).mean()
        loss = loss + 0.01 * (self.max_log_var.sum() - self.min_log_var.sum())

        with torch.no_grad():
            phys_mse = (next_state - self.physics_fn(state, action)).pow(2).mean()

        return loss, {
            'nll':         loss.item(),
            'full_mse':    (next_state - mean).pow(2).mean().item(),
            'physics_mse': phys_mse.item(),    # what the residual must improve on
        }
```

**Physics function for a generic first-order process:**

```python
def make_first_order_physics(tau, K, dt=1.0):
    """
    Euler discretization of the first-order ODE
        dx/dt = (K*u - x) / tau
    =>  x_{t+1} = x_t + dt/tau * (K*u_t - x_t)

    tau and K may be scalars or vectors of length state_dim (per-variable
    constants). Assumes one actuator per state variable
    (action_dim >= state_dim); otherwise write the physics per variable.
    """
    def physics_fn(state, action):
        u = action[..., :state.shape[-1]]
        return state + (dt / tau) * (K * u - state)
    return physics_fn
```

### Building a Hybrid Ensemble

The hybrid ensemble is a drop-in replacement for Chapter 8's `DynamicsEnsemble`: each member is a `HybridDynamicsNet` sharing the same `physics_fn`, and the uncertainty estimate, bootstrap training and rollout logic of MOPO and MOReL stay unchanged:

```python
class HybridEnsemble:
    """
    Ensemble of hybrid dynamics models sharing the same physics component.
    Uncertainty = disagreement on the *residual* term across models.
    """

    def __init__(self, n_models: int, state_dim: int, action_dim: int,
                 physics_fn, hidden_dim: int = 128,
                 lr: float = 1e-3, device: str = 'cpu'):
        self.n_models   = n_models
        self.device     = device
        self.physics_fn = physics_fn
        self.models     = [
            HybridDynamicsNet(state_dim, action_dim, physics_fn, hidden_dim).to(device)
            for _ in range(n_models)
        ]
        self.optimizers = [optim.Adam(m.parameters(), lr=lr) for m in self.models]

    def train_ensemble(self, dataset: dict, n_epochs: int = 50,
                       batch_size: int = 256, log_every: int = 10):
        """Bootstrap training – identical structure to Chapter 8 ensemble."""
        n = len(dataset['states'])
        s  = torch.FloatTensor(dataset['states']).to(self.device)
        a  = torch.FloatTensor(dataset['actions']).to(self.device)
        s2 = torch.FloatTensor(dataset['next_states']).to(self.device)

        for i, (model, opt) in enumerate(zip(self.models, self.optimizers)):
            idx = torch.randint(0, n, (int(0.8 * n),))
            loader = DataLoader(TensorDataset(s[idx], a[idx], s2[idx]),
                                batch_size=batch_size, shuffle=True, drop_last=True)
            for epoch in range(1, n_epochs + 1):
                total_nll, nb = 0.0, 0
                for s_b, a_b, s2_b in loader:
                    loss, info = model.nll_loss(s_b, a_b, s2_b)
                    opt.zero_grad(); loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    opt.step()
                    total_nll += info['nll']; nb += 1
                if epoch % log_every == 0:
                    print(f"  HybridModel {i} | epoch {epoch:3d} | "
                          f"NLL={total_nll/nb:.4f}")

    @torch.no_grad()
    def predict_with_uncertainty(self, states: torch.Tensor,
                                  actions: torch.Tensor):
        """Returns (mean_next_state, epistemic_uncertainty)."""
        means = [m(states, actions)[0] for m in self.models]
        means = torch.stack(means, 0)
        return means.mean(0), means.std(0).norm(dim=-1)
```

### Comparing Hybrid vs Pure Black-Box

The key diagnostic is **residual magnitude** on the training data, and it can be run before any training. If the physics model is reasonable, residuals should be small and smooth. If residuals are large or structured (have clear patterns), the physics model is missing something important. The ensemble's `diagnose_physics_coverage` method reports, for each state dimension, how much of the change the physics explains:

```python
    def diagnose_physics_coverage(self, dataset):
        """
        Per state dimension, the physics against persistence (s' = s):
        explained variance of the increment s' - s, the mean residual,
        and the MSE skill, which counts that bias.
        The whole dataset: logs are often ordered by regime.
        """
        s  = torch.FloatTensor(dataset['states']).to(self.device)
        a  = torch.FloatTensor(dataset['actions']).to(self.device)
        s2 = torch.FloatTensor(dataset['next_states']).to(self.device)

        with torch.no_grad():
            res = s2 - self.physics_fn(s, a)         # what the residual must learn
            inc = s2 - s                             # what s' = s leaves unexplained
            coverage  = (1.0 - res.var(0) / (inc.var(0) + 1e-8)).cpu().numpy()
            bias      = (res.mean(0) / (inc.std(0) + 1e-8)).cpu().numpy()
            mse_skill = (1.0 - res.pow(2).mean(0) / (inc.pow(2).mean(0) + 1e-8)).cpu().numpy()

        print("Physics vs persistence:   explained  bias/std  MSE skill")
        for j in range(len(coverage)):
            print(f"  state dim {j}:  {coverage[j]:15.1%} {bias[j]:9.2f} {mse_skill[j]:10.1%}")
        if (coverage < 0).any() or (mse_skill < 0).any():
            print("  ⚠ negative score: physics predicts the increment worse than no change")
        return coverage
```

Two choices in this diagnostic matter. It uses a ratio of variances, not of standard deviations – $1 - \sigma_{res}/\sigma_{inc}$, with $\sigma_{inc}$ the standard deviation of the increment, would report 60% for a model that actually explains 84% of the variance. And it measures the increment $s' - s$ rather than $s'$ itself: for slow processes $s'$ is mostly $s$, so even the trivial model $s' = s$ would "explain" most of the variance of $s'$. Read the result as skill over persistence, in variance: a negative score means the residual varies more than the change itself. That is close to, but not the same as, predicting worse than no change at all – the MSE skill below answers that question, and the two differ when the residual or the increment has a nonzero mean. The explained variance is centered, so a systematic bias of the physics does not count against it: it answers "how much is left for the residual", which absorbs an offset easily where there are data. It is blind to bias, though. A physics model that is off by a constant would score 100% explained variance and still predict worse than persistence. The method therefore also prints the mean residual and the MSE skill

$$S_{\mathrm{MSE}} = 1 - \frac{\mathbb{E}\,\|s' - f_{phys}(s,a)\|^2}{\mathbb{E}\,\|s' - s\|^2},$$

which judges the physics on its own, bias included. Chapter 10 has a real case: a viscosity model that explains 55% of the variance of its increments and is still far worse than predicting no change. There is no universal threshold; what matters is which dimensions the physics leaves poorly explained, because that is where the residual network – and its extrapolation – carries the weight. After training, `compare_to_blackbox` in the same class puts the hybrid ensemble's prediction error next to a pure black-box ensemble's.

---

## Part III: Constrained Policy Optimization

### Hard vs Soft Constraints

Reward penalties (Part I) are **soft constraints**: the policy *prefers* to avoid violations but can still choose them if the reward benefit is large enough. Soft constraints combined with MOReL's KNOWN/UNKNOWN boundary (Chapter 8) are a reasonable starting point, but they make violations unlikely, not impossible; whether that is enough depends on what a violation costs. Two tools go further, and they constrain different things: projection enforces a limit at every step, the Lagrangian enforces a budget on expected cost.

### Projection

**Hard constraints** guarantee $g(s, a) \leq 0$ at every step. After computing the policy action $a_{raw} = \pi_\theta(s)$, project it onto the feasible set:

$$a_{safe} = \arg\min_{a : g(s,a) \leq 0} \| a - a_{raw} \|^2$$

This is trivial for box constraints (clamp) and for linear constraints (quadratic programming). For complex nonlinear constraints it requires a solver at inference time. The guarantee is only as good as $g$: projection keeps the *action* feasible, so it suits limits stated on actions or on states that the action determines directly.

### CMDP and Lagrangian Duality

Many constraints are naturally stated on expected cost rather than on every step: a budget on energy use, on the expected number of alarms, on the discounted time spent near a limit. This is a **constrained MDP (CMDP)**: maximize $J(\pi)$ subject to $k$ constraints $J_{C_i}(\pi) \leq d_i$, where $J_{C_i}$ is the discounted return of a cost signal $C_i \geq 0$. The Lagrangian relaxation is

$$L(\pi, \lambda) = J(\pi) - \sum_{i=1}^k \lambda_i \bigl(J_{C_i}(\pi) - d_i\bigr), \qquad \lambda_i \geq 0.$$

**Theorem 9.2 (strong duality; Altman, 1999).** For a feasible CMDP with finite state and action spaces and bounded rewards and costs, over stationary stochastic policies,

$$\max_{\pi:\ J_{C_i}(\pi) \leq d_i} J(\pi) = \min_{\lambda \geq 0}\; \max_\pi\; L(\pi, \lambda).$$

The optimal multipliers satisfy complementary slackness, $\lambda_i^*\bigl(J_{C_i}(\pi^*) - d_i\bigr) = 0$: a constraint that holds with slack at the optimum has $\lambda_i^* = 0$ and does not affect the optimal policy.

*Proof sketch via linear programming over occupancy measures in Appendix 9.B.*

In practice the multiplier $\lambda_i$ is a price: it rises while its constraint is violated and falls when the policy has slack. Two cautions. Duality guarantees the optimal *value*, not that every maximizer of $L(\cdot, \lambda^*)$ is feasible: the constrained optimum may need a stochastic policy, and a deterministic maximizer at $\lambda^*$ can land on the wrong side of the budget. And the constraint holds in expectation – a policy can meet $J_C \leq d$ on average and still cross a limit on a given day; per-step limits are projection's job. Beyond the finite case, Paternain et al. (2019) show that constrained RL keeps a zero duality gap despite not being convex in the policy, provided some policy satisfies every constraint strictly (Slater's condition), and only a small one under a rich policy parametrization, which is what justifies the primal-dual updates below for neural policies.

### Primal-Dual Updates Offline

Offline, $J(\pi)$ and $J_{C_i}(\pi)$ are estimated with critics $Q_R$ and $Q_{C_i}$ learned from the logs for the current policy, averaged over dataset states. Training alternates

$$\theta \leftarrow \theta + \eta_\pi \nabla_\theta \hat{L} \qquad (\text{gradient ascent in } \theta)$$
$$\lambda_i \leftarrow \max\!\bigl(0,\; \lambda_i + \eta_\lambda \cdot (\hat{J}_{C_i} - d_i)\bigr) \qquad (\text{projected descent in } \lambda_i)$$

The second step descends: $\partial L / \partial \lambda_i = -(J_{C_i} - d_i)$, and the outer problem minimizes over $\lambda \geq 0$, so a step against the gradient, clipped at zero, is what the update does. In plain terms, $\lambda_i$ grows while the estimated cost exceeds its budget, and violating the constraint becomes more expensive.

```python
class LagrangianPolicyOptimizer:
    """
    Constrained offline RL via primal-dual saddle-point updates.
    One multiplier per cost critic, kept positive through a log parametrization.
    """

    def __init__(self, policy, Q_reward, Q_costs, cost_thresholds,
                 lambda_lr=1e-3, lambda_init=0.1, entropy_coef=0.1, device='cpu'):
        self.policy, self.Q_reward, self.Q_costs = policy, Q_reward, Q_costs
        self.d            = torch.FloatTensor(cost_thresholds).to(device)
        self.entropy_coef = entropy_coef
        self.log_lam = nn.Parameter(torch.full((len(Q_costs),), float(np.log(lambda_init))))
        self.lam_opt = optim.Adam([self.log_lam], lr=lambda_lr)

    @property
    def lambdas(self):
        return self.log_lam.exp()

    def policy_step(self, states, pi_opt):
        """Primal step: maximize Q_R - Σ λ_i (Q_C_i - d_i), SAC-style entropy."""
        actions, log_probs = self.policy.sample(states)
        q_r = self.Q_reward(states, actions)                          # (batch,)
        q_c = torch.stack([Qc(states, actions) for Qc in self.Q_costs], dim=1)
        lagrangian = q_r - (self.lambdas.detach() * (q_c - self.d)).sum(1)
        pi_loss = -(lagrangian - self.entropy_coef * log_probs).mean()
        pi_opt.zero_grad(); pi_loss.backward(); pi_opt.step()

    def dual_step(self, states):
        """Dual step: raise λ_i while the CURRENT policy's cost exceeds d_i."""
        with torch.no_grad():
            actions, _ = self.policy.sample(states)    # not the logged actions
            q_c = torch.stack([Qc(states, actions) for Qc in self.Q_costs], dim=1)
        violations = q_c.mean(0) - self.d                             # (k,)
        dual_loss = -(self.lambdas * violations).sum()
        self.lam_opt.zero_grad(); dual_loss.backward(); self.lam_opt.step()
        return violations
```

The dual step must price the *current* policy, so it samples the policy's actions; evaluating $Q_C$ at the logged actions would measure the cost of the behavior policy and leave $\lambda$ blind to what the new policy does. Two things are harder offline than online. Averaging $Q_C$ over dataset states estimates cost from the states the logs visited, not from the start-state distribution, so the budget $d_i$ is effectively set on that scale. And the cost critic errs in the dangerous direction: an action outside the data support can receive an arbitrarily low $\hat Q_C$, and the policy drifts toward it just as it drifts toward overestimated rewards in Chapter 2. A cost critic needs pessimism of the opposite sign – overestimate cost off support – or a policy held on the support by the methods of Chapters 4–6.

### When the Hard-Constraint Machinery Is Warranted

- A constraint violation is irreversible (equipment damage, safety incident)
- Regulation requires a demonstrable guarantee, not "usually satisfied" – which projection can give for a precisely known boundary, and an expected-cost constraint cannot
- The constraint boundary is precisely known
- Online projection is computationally feasible

---

## Part IV: When Physics Helps Most

Not every offline RL problem benefits equally from physics. The value of physical knowledge depends on three factors:

**Data coverage.** The sparser the dataset, the more physics helps. A dataset covering 20% of the operating envelope leaves 80% where only physics can guide the model.

**Physics accuracy.** A first-principles model that captures 90% of the dynamics is highly valuable. An analytical model that captures only 30% may still cause problems if its errors are systematic (i.e., confidently wrong in a predictable way). Validate the physics model on a held-out subset before trusting it.

**Which constraints are about what.** Mass and energy conservation are exact (up to measurement error), but they constrain the *model*, not the policy: no action can make mass disappear, so they belong in the structure of the dynamics model or in checks on its predictions. Hard constraints on the *policy* are operating limits – temperature bounds, equipment ratings, tank levels. Empirical correlations (viscosity–temperature–composition) are approximate; use them as soft penalties or as initial guesses for the neural residual.

| Type of knowledge | Reliability | Recommended use |
|---|---|---|
| Mass/energy conservation | Exact | Structure of the dynamics model and checks on its predictions – no policy can violate it |
| Equipment operating limits | Exact | Soft penalty or projection |
| Empirical correlations (viscosity, conversion) | Approximate | Soft penalty, small $\lambda$ |
| First-order time constants | Moderate | Hybrid model prior |
| Unknown disturbances | – | Neural residual only |

```
                    Physics Knowledge Available
                    None         Partial       Strong
                   ┌────────────┬─────────────┬──────────────┐
Data   Sparse      │  Pure BC   │ Reward pen. │ Hybrid model │
Coverage  ↓        │  (Ch. 1)   │ + MOReL     │ + MOReL      │
       Dense       │ CQL / IQL  │ CQL + pen.  │ Hybrid + CQL │
                   └────────────┴─────────────┴──────────────┘
```

"Hybrid + CQL" means a model-based method whose pessimism lives in the value function rather than in an uncertainty penalty, such as COMBO ([Yu et al., 2021](https://arxiv.org/abs/2102.08363)): CQL trained on real transitions plus rollouts of the hybrid model, with Q-values pushed down on the synthetic ones. It is the natural choice when the hybrid ensemble's uncertainty cannot be trusted because its members share the physics. The bottom-left cell (dense data, no physics) is the D4RL benchmark – the standard suite of offline datasets for MuJoCo-style simulated control, where Chapters 4–8 shine. Industrial settings typically live in the top row, with sparse data, and in one of its two right-hand cells: partial or strong physics knowledge.

---

## Combining the Three Approaches

The three parts of this chapter compose. A realistic physics-informed offline RL pipeline may use:

1. The **hybrid ensemble** (Part II) in place of the black-box ensemble in MOPO or MOReL
2. **Physics reward shaping** (Part I) inside the synthetic rollouts
3. **Projection** (Part III) for per-step equipment limits, and the **Lagrangian** for budgets on expected cost

Each layer targets its own failure. The hybrid model gives the dynamics a physically motivated inductive bias, though an unconstrained residual can still predict physically inconsistent states; reward shaping penalizes trajectories that drift toward infeasibility; projection keeps every action inside the known limits, and the Lagrangian keeps expected costs within budget. Chapter 10 puts the first two to work on an industrial process and shows where they help and where they do not.

---

## Further Directions

**Koopman operator methods.** Nonlinear dynamics become linear in a suitable latent space – the Koopman eigenspace. If this space can be learned or approximated, the dynamics model simplifies enormously: linear prediction, linear uncertainty propagation, and tractable optimal control. Active research area; not yet standardized for offline RL.

**Gaussian Processes.** GPs offer exact uncertainty quantification and naturally incorporate physical structure through kernel design. They are computationally expensive for large datasets but highly effective when data is very scarce (hundreds of transitions rather than thousands).

**Physics-informed neural networks (PINNs).** Instead of a residual model, enforce physics equations as a regularization loss during neural network training. A PINN predicting the wrong sign for a known derivative can be penalized during training. Compatible with any architecture.

**Structured state spaces.** If the physics dictates a specific state-space structure (e.g., a mass-spring-damper Lagrangian system), neural networks can be constrained to architectures that respect this structure (Hamiltonian or Lagrangian neural networks). Very effective when the structural assumption holds; brittle when it doesn't.

---

## Summary

| Approach | What changes | Works with | When to use |
|---|---|---|---|
| Reward shaping | Reward function | Any (CQL, IQL, MOPO, MOReL) | Physical bounds known |
| Hybrid dynamics | Dynamics model | MOPO, MOReL, COMBO | Partial physics known; sparse data |
| Projection | Policy output | Any | Per-step box/linear limits; safety-critical |
| Lagrangian | Policy objective | Actor-critic methods (CQL, SAC-style actors) | Budgets on expected cost; complex constraints |

Physics-informed methods are not a replacement for offline RL algorithms – they are a layer on top. Reward shaping plugs into CQL or IQL without modifying a line of algorithm code. The hybrid model replaces the ensemble in MOPO or MOReL while keeping everything else intact. The Lagrangian attaches to an actor-critic optimizer as a constraint module. The combination of a physically grounded dynamics model with a pessimistic offline RL algorithm (MOReL + hybrid ensemble) is the natural architecture for industrial settings where data is sparse but domain knowledge is rich.

Chapter 10 works through an industrial case study showing how these pieces fit together in practice.

---

## References

- Yu, T., Kumar, A., Rafailov, R., Rajeswaran, A., Levine, S., & Finn, C. (2021). *COMBO: Conservative Offline Model-Based Policy Optimization.* NeurIPS. [arXiv:2102.08363](https://arxiv.org/abs/2102.08363).
- Altman, E. (1999). *Constrained Markov Decision Processes.* CRC Press.
- Paternain, S., Chamon, L. F. O., Calvo-Fullana, M., & Ribeiro, A. (2019). *Constrained Reinforcement Learning Has Zero Duality Gap.* NeurIPS. [arXiv:1910.13393](https://arxiv.org/abs/1910.13393).
- Banerjee, C., Nguyen, T., Fookes, C., & Raissi, M. (2023). *A Survey on Physics Informed Reinforcement Learning.* Expert Systems with Applications. [arXiv:2309.01909](https://arxiv.org/abs/2309.01909).
- Raissi, M., Perdikaris, P., & Karniadakis, G. (2019). *Physics-Informed Neural Networks.* Journal of Computational Physics. [arXiv:1711.10561](https://arxiv.org/abs/1711.10561).
- Liu, X.-Y., & Wang, J.-X. (2021). *Physics-informed Dyna-style model-based deep reinforcement learning for dynamic control.* Proceedings of the Royal Society A, 477, 20210618. [arXiv:2108.00128](https://arxiv.org/abs/2108.00128).
- Lusch, B., Kutz, J.N., & Brunton, S.L. (2018). *Deep Learning for Universal Linear Embeddings of Nonlinear Dynamics.* Nature Communications. *(Koopman)*
- García, J., & Fernández, F. (2015). *A Comprehensive Survey on Safe Reinforcement Learning.* JMLR. *(constraint methods)*
- Levine, S. et al. (2020). *Offline Reinforcement Learning: Tutorial, Review, and Perspectives.* [arXiv:2005.01643](https://arxiv.org/abs/2005.01643).

---

## Appendix 9.A – Proof of Theorem 9.1

Since $\hat\pi_\lambda$ is optimal in the penalized MDP, its penalized return is at least that of any other policy, $\pi^*$ included:

$$J(\hat\pi_\lambda) - \lambda V_+(\hat\pi_\lambda) \geq J(\pi^*) - \lambda V_+(\pi^*).$$

The policy $\pi^*$ is feasible, so $V_+(\pi^*) = 0$, and therefore

$$\lambda V_+(\hat\pi_\lambda) \leq J(\hat\pi_\lambda) - J(\pi^*).$$

The left-hand side is non-negative, so $J(\hat\pi_\lambda) \geq J(\pi^*)$. Dividing by $\lambda > 0$ and using $|J(\pi)| \leq R_{max}/(1-\gamma)$ for every policy,

$$V_+(\hat\pi_\lambda) \leq \frac{J(\hat\pi_\lambda) - J(\pi^*)}{\lambda} \leq \frac{2\,R_{max}}{(1-\gamma)\,\lambda}. \qquad \square$$

---

## Appendix 9.B – Proof Sketch of Theorem 9.2 (Strong Duality)

**Occupancy measures.** For a stationary policy $\pi$ define the normalized discounted occupancy measure

$$\nu^\pi(s,a) = (1-\gamma)\sum_{t=0}^\infty \gamma^t \Pr\nolimits^\pi(s_t = s,\, a_t = a),$$

so that $J(\pi) = \langle \nu^\pi, r\rangle / (1-\gamma)$ and $J_{C_i}(\pi) = \langle \nu^\pi, C_i\rangle / (1-\gamma)$. The occupancy measures of all policies form a polytope, cut out by the Bellman flow constraints

$$\sum_a \nu(s,a) = (1-\gamma)\,\mu_0(s) + \gamma \sum_{s',a'} P(s \mid s',a')\,\nu(s',a') \quad \forall s, \qquad \nu \geq 0,$$

where $\mu_0$ is the initial-state distribution. Every $\nu$ in the polytope comes from the stationary stochastic policy $\pi(a \mid s) = \nu(s,a) / \sum_{a'} \nu(s,a')$.

**The CMDP as a linear program.** Maximize $\langle \nu, r\rangle$ over the polytope subject to $\langle \nu, C_i\rangle \leq (1-\gamma)\,d_i$ for each $i$.

**The dual.** With multipliers $\lambda_i \geq 0$ for the cost constraints and $V(s)$ for the flow constraints, the dual is

$$\min_{V,\ \lambda \geq 0}\ (1-\gamma)\Bigl(\sum_s \mu_0(s) V(s) + \sum_i \lambda_i d_i\Bigr) \quad \text{s.t.} \quad V(s) \geq r(s,a) - \sum_i \lambda_i C_i(s,a) + \gamma \sum_{s'} P(s' \mid s,a)\,V(s') \ \ \forall s,a.$$

The constraints are the Bellman inequalities of an ordinary MDP with reward $r - \sum_i \lambda_i C_i$, so for fixed $\lambda$ the inner minimum over $V$ is that MDP's optimal value, $\max_\pi L(\pi,\lambda)$ up to the factor $1-\gamma$.

**Strong duality.** The primal LP is feasible by assumption and bounded because rewards are bounded. By LP strong duality the primal and dual optima coincide, which is the statement of the theorem; the dual variables $\lambda_i$ are exactly the Lagrange multipliers of the cost constraints.

**Complementary slackness.** At the optimum, $\lambda_i^* \bigl(\langle \nu^*, C_i\rangle - (1-\gamma) d_i\bigr) = 0$ for every $i$: $\lambda_i^* > 0$ only when the $i$-th constraint is active, $J_{C_i}(\pi^*) = d_i$. Inactive constraints have $\lambda_i^* = 0$ and do not affect the optimal policy. Because the optimal $\nu^*$ is a vertex of the polytope cut by the cost constraints, not of the flow polytope alone, the policy it defines may have to randomize. $\square$
