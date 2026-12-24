---
layout: default
title: "Chapter 13: Conclusion and Future Directions"
lang: en
ru_url: /ru/chapter13/
prev_chapter:
  url: /en/chapter12/
  title: "Offline RL for Tool-Using LLM Agents"
next_chapter:
  url: /en/appendix/
  title: "Appendix: Algorithm Selection Guide"
permalink: "/offline-rl-book/en/chapter13/"
---

# Chapter 13: Conclusion and Future Directions

> *"The goal of offline RL is not to replace online learning – it is to make the knowledge locked in historical data actionable without putting the process at risk while you learn."*

---

## What This Book Built

In Chapter 1 we started with a question: can a sequential decision-making agent learn entirely from a fixed log of past behavior, without ever interacting with the environment? The answer is yes – with caveats that turn out to be at least as interesting as the algorithms themselves.

The caveats are not engineering details. They are structural features of the offline learning problem: the extrapolation gap between what the data covers and what the policy needs to evaluate, the distribution shift between the behavior policy and any better policy, and the fundamental impossibility of testing a policy in the very regions where it is most likely to fail. Every algorithm in this book is a different answer to the same underlying challenge.

**Behavioral cloning** (Chapter 1) answers it by ignoring it: copy what the operator did in the states the operator visited. The copy takes over the operator's habits, good and bad, and makes small mistakes of its own. They add up and carry it into states the log does not show, where it has nothing to imitate – the compounding error problem. BC is not a bad algorithm; it is an honest one that makes no promises beyond the data it saw.

**Off-policy evaluation** (Chapter 3) supplies the yardstick every later chapter relies on: an estimate of a candidate policy's value from logs alone, with its own coverage limits.

**Conservative Q-Learning and IQL** (Chapters 4–5) answer it by pessimism in value space: penalize Q-values for actions not supported by the data, or design the value backup to avoid ever querying OOD actions. Both achieve the same goal – keep the policy's effective support inside the data distribution – through different algebraic routes.

**Policy-constraint methods and Decision Transformers** (Chapters 6–7) answer it from the policy side: keep the actor close to logged actions, or replace the value function with return-conditioned sequence modeling.

**MOPO and MOReL** (Chapter 8) answer it by expanding the data: learn a model of the world, generate synthetic experience, but penalize or hard-terminate transitions where the model is uncertain. Model-based methods trade compute for sample diversity – when the dynamics model is accurate, they can outperform model-free methods, especially where data are sparse.

**Physics-informed methods** (Chapter 9) answer it by borrowing structure: replace the unknown parts of the model with known physics, constrain the reward signal to respect physical laws, and enforce hard constraints via Lagrangian duality. This approach is only possible when engineering knowledge exists – but when it does, it can sharply reduce the data needed.

**The industrial case study** (Chapter 10) showed these tools composing in a setting where the stakes are real: a five-variable process with integrating dynamics, transport delay, non-uniform data coverage, and hard equipment constraints. Measured over ten seeds and compared pairwise, the simple conservative method won: CQL removed the logging policy's steady-state offsets without violating a bound; a constraint penalty added a small gain that only a paired comparison could detect; and the hybrid model-based method was unreliable as configured. A 2×2 ablation located the problem: with its uncertainty-based HALT switched off – leaving model-based SAC with no pessimism – the agent beat CQL at its default weight on both versions of the state and on ten fresh seeds, but so did SAC on the real data alone – the task needed neither the model nor any pessimism – while HALT – a percentile threshold that stopped a fifth of in-data rollouts, with a penalty large enough to dominate the critic – degraded the policy even with the true dynamics, so model error was not needed for the damage; a stricter threshold removed the catastrophic runs but still left the agent behind behavioral cloning, and a penalty sized from the data instead of the worst case recovered most, not all, of the loss. Narrowing the logs showed where pessimism may pay: model-free SAC collapsed once exploration was cut, while CQL held; model-based SAC without pessimism held too, and failed on three of twenty seeds only with long rollouts, where HALT with a penalty from the data failed on none, with no resolved difference from tuned CQL – a pattern that replicated on fresh seeds but is not a statistically established benefit. There the size of the penalty, not the threshold, decided the outcome: the worst-case penalty failed on 39 of 40 runs. The ensemble's uncertainty barely tracked the model's error one step ahead and not at all over a rollout. The lesson is less about any algorithm than about checking the state, units, physics skill and seed-to-seed variation before trusting a comparison.

**Explainability** (Chapter 11) makes these policies auditable: SHAP attributions for the critic, the actor and the dynamics model show what each component relies on, and consistency checks catch physically implausible models before deployment.

**Tool-using LLM agents** (Chapter 12) carry the same framing over to multi-turn agent traces. States are messier and rewards sparser, and the first prerequisite is infrastructure: replayable logs, verifiers and an explicit evaluation contract.

<!-- book-insert: ch13-irl-summary -->

<!-- book-insert: ch13-marl-summary -->

---

## When Not to Use Offline RL

Offline RL is not the default tool for every sequential decision problem. **Policy improvement under data support constraints** only helps when the problem is genuinely RL-shaped and the logs support the ambition.

Consider **not** using offline RL (or deferring it) when:

- **BC already meets the bar** – safe improvement over the behavior policy is unnecessary or unmeasurable.
- **The reward is poorly defined** – delayed, proxy, or confounded signals make “optimize return” meaningless.
- **Logs come from one narrow policy** – little diversity in actions or states; no better modes to extract.
- **The action space is under-instrumented** – you cannot act on the levers that matter; logs miss key controls.
- **Confounders are missing from the state** – causal structure is wrong; any policy will inherit spurious correlations.
- **Deployment risk is high and OPE is weak** – estimators disagree or coverage for the target policy is poor.
- **The real task is closer to** supervised forecasting, MPC with a known model, constrained optimization, Bayesian optimization, contextual bandits, or causal policy evaluation – not long-horizon RL from logs.

In manufacturing and process control, ask first: *Is the bottleneck data, dynamics, reward design, or intervention risk?* Often the answer points to a simpler baseline before CQL/IQL.

**Alternatives worth trying first:** strong BC + rules; model predictive control; surrogate model + constrained optimizer; offline contextual bandits when horizon is short; rigorous OPE before any value-based method.

See the [Appendix: Algorithm Selection Guide](/offline-rl-book/en/appendix.html) for method-by-method anchors.

---

## About the Code in This Book

The Python files linked from chapters are **educational scaffolding** – they clarify algorithmic skeletons on a toy environment. They are **not** benchmark-grade reference code.

Treat them accordingly: normalization, evaluation protocol, and OPE initial-state handling are easy to get subtly wrong. When embedded snippets and `code/*.py` disagree, **trust the raw code** (or fix the snippet). This resource summarizes methods and caveats; it does not replace reading the original papers or production-grade libraries (d3rlpy, CleanRL, author releases).

---

## What Offline RL Cannot Yet Guarantee

This section names what the field has not solved.

**Distribution shift at deployment.** Every offline RL algorithm trains a policy $\pi$ assuming the deployed environment matches the training environment. When the process changes – equipment wears, feed composition shifts, ambient conditions differ – the offline-trained policy has no mechanism to detect or adapt. The theoretical guarantees from Chapters 4–9 hold only as long as the test distribution resembles the training distribution. In practice, this is a calendar question: how long until the gap becomes dangerous?

**Reward specification.** Apart from behavioral cloning, the algorithms in this book assumed that the reward function is given. In many industrial settings it is not. Operators have intuitions about what good control looks like, but translating those intuitions into a scalar reward function that correctly weights competing objectives – product quality, energy efficiency, throughput, safety – is a non-trivial engineering task. A misspecified reward produces a policy that optimizes the wrong thing, often in ways that are only apparent after deployment.

<!-- book-insert: ch13-irl-reward -->

**Uncertainty quantification.** Ensemble-based uncertainty (Chapters 8–9) measures epistemic uncertainty about the dynamics model. It does not measure uncertainty about the reward, the constraint specification, or the value of the offline policy itself. A policy with high ensemble-estimated uncertainty in its rollouts may still be perfectly safe if the physical constraints are conservative enough. Conversely, a policy with low uncertainty may violate constraints that were never represented in the training data. Calibrated uncertainty about the whole pipeline remains an open problem.

**Interpretability.** The neural network policies trained in Chapters 1–10 are black boxes. Post-hoc tools such as the SHAP analysis of Chapter 11 show which inputs a policy relies on, but attribution is not justification. An operator who needs to understand *why* the policy commanded a particular setpoint at a particular moment cannot interrogate the weights. This limits deployment in regulated industries where decisions must be explainable and auditable.

**Sim-to-real gap for physics models.** The hybrid dynamics models in Chapter 9 assume the physics model and the real process share the same structure, differing only in residuals. When the physics model is structurally wrong – wrong order, wrong coupling topology, wrong conservation laws – the residual network must learn a correction that the physics term actively fights. Detecting and handling structural model mismatch is not yet systematic.

---

## Emerging Directions

The field is moving fast. The directions below are not exhaustive, but they represent the most active threads as of the time of writing.

### Decision Transformers and Sequence Models

Chapter 7 covers the Decision Transformer in detail; this section only places it among recent directions. **Decision Transformer** (Chen et al., NeurIPS 2021) reframes offline RL as a sequence modeling problem. Rather than learning a Q-function or policy gradient, it trains a causal Transformer to predict the next action given the past trajectory and a desired return-to-go:

$$a_t = \pi_\theta\!\left(R_t,\, s_t,\, a_{t-1},\, \ldots,\, R_1,\, s_1,\, a_1\right)$$

At inference time you condition on a high target return – "I want cumulative reward $\geq R^*$" – and the model generates actions to achieve it.

This approach is conceptually elegant: the entire offline RL pipeline reduces to supervised learning on sequences. No Bellman backups, no Q-functions, no explicit pessimism. The model simply learns from the data what sequences of actions lead to high returns and imitates that pattern conditioned on a high target.

The practical implications are significant. Transformers scale with data and model size in well-documented ways. Whether Q-learning scales as well was long in doubt, but recent work shows it can (scaled offline Q-learning, Kumar et al., 2023; Q-Transformer, Chebotar et al., 2023). A Decision Transformer trained on a large, diverse dataset can generalize across tasks and environments in ways a task-specific CQL agent is not designed to. This is the connection to large language models: the same architecture that learns to predict text from internet data can learn to predict actions from trajectory data.

**Trajectory Transformer** (Janner et al., NeurIPS 2021) pushes this further: model the entire trajectory $(s_1, a_1, r_1, s_2, a_2, r_2, \ldots)$ as a sequence, then use beam search over this sequence to find high-reward trajectories at inference time. This gives planning-like behavior without explicit dynamics learning.

The limitation of sequence models is the same as BC's: they do not extrapolate beyond the return distribution in the training data. If the training dataset has maximum return $R_{max}$, conditioning on $R > R_{max}$ produces distribution-shifted inputs that the model was never trained on. Several papers (including **QDT** – Yamagata et al., 2023) address this by combining sequence modeling with Q-value guidance. In stochastic environments there is a further problem: a high logged return may reflect luck rather than good actions (Chapter 7).

### Imitation Learning vs. Offline RL: A Necessary Distinction

Before examining diffusion models, it is worth clarifying a conceptual boundary that practitioners frequently blur: the difference between **imitation learning (IL)** and **offline RL**.

Both start from recorded behavior. Offline RL never touches the environment during training; imitation learning has offline methods and interactive ones. The main difference is in what the dataset contains and what the learner optimizes:

| | Imitation Learning | Offline RL |
|---|---|---|
| Dataset requires | Expert demonstrations only | Any logged transitions $(s, a, r, s')$ |
| Reward signal | Not needed – actions are the label | Required – drives optimization |
| Goal | Reproduce the behavior policy | Improve *beyond* the behavior policy |
| Failure mode | Compounding error (covariate shift) | Distribution shift + extrapolation error |
| Offline algorithms | Behavioral Cloning, ValueDICE, IQ-Learn | CQL, IQL, MOPO, MOReL |
| Need interaction | DAgger (expert labels on the learner's states), GAIL (policy rollouts) | – |

Behavioral cloning (Chapter 1) is the simplest IL algorithm: given expert state-action pairs $(s, a^*)$, train a policy to predict $a^*$ from $s$ by supervised learning. No reward is needed. The cost is compounding error: at test time, the policy visits states slightly different from the training distribution, makes slightly worse predictions, and the errors accumulate over time.

Offline RL addresses this not by better behavior cloning, but by optimizing for reward – it can in principle surpass the behavior policy by stitching together suboptimal trajectories in ways the original operators never did. This stitching capability requires a reward signal that IL does not have.

**When to use which:** if you have expert demonstrations and care about replicating the behavior exactly (surgical robots, precise manipulation, teaching from a single demonstrator), IL is simpler and often sufficient. If you have heterogeneous historical logs – multiple operators with different strategies, suboptimal episodes, partial demonstrations – offline RL can extract a policy better than any individual demonstrator.

In practice, the two approaches converge: offline RL with a behavior cloning regularizer (as in IQL and TD3+BC) uses IL as a constraint to stay close to the data distribution while optimizing reward.

### Diffusion Models for Offline RL

**Diffusion probabilistic models** have emerged as one of the most powerful generative model families, and their application to sequential decision making is an active and productive direction.

The core observation: learning a policy $\pi(a|s)$ is a conditional generation problem. Diffusion models excel at conditional generation. Why not learn the policy as a diffusion model?

### The Multimodal Action Problem

The most important failure mode of behavioral cloning – and the key motivation for Diffusion Policy – is the **multimodal action problem**. In industrial processes, operators from different shifts often develop different but valid strategies for the same upset condition. In a coating line, for example, when temperature and filler drift off setpoint, one operator may respond by lowering heat (conservative, prioritizes temperature recovery); another may increase filler feed to correct the blend. Both strategies can be correct under their respective experience and constraints. What goes wrong depends on the policy class. A **deterministic** policy trained with squared error, like the BC regressor of Chapter 1 or the TD3+BC actor, learns the conditional mean $\mathbb{E}[a|s]$ – a small change in both heat and flow that no operator would choose. A **unimodal Gaussian** $\pi_\theta(a|s)$ fitted by maximum likelihood has the same mean and stretches its variance to cover both responses. Deployed by its mean, as offline RL agents usually are, it acts like the regressor; sampled, it avoids a fixed average, but when the two strategies are far apart its density is highest in the gap between them, where the logs hold almost no actions. Only a **multimodal** model – a mixture or a diffusion policy – can put its mass on both responses and little between them. The averaged action is not always harmful, but nothing in the data vouches for it: it may violate mass balance, worsen the deviation, or drive the process toward a constraint. The policy fails not because the data are bad, but because its class cannot represent two valid answers to the same question. With both shifts equally represented in the logs, the mean lies halfway between them:

$$\text{mean-action collapse: } \hat{a} = \mathbb{E}[a | s] = \frac{a_{\text{shift A}} + a_{\text{shift B}}}{2} \notin \{a_{\text{shift A}}, a_{\text{shift B}}\}$$

<!-- book-insert: ch13-multimodal-figure -->

A model that averages operator strategies may produce an action no operator ever used – and for good reason. Diffusion models address this by modeling the full conditional distribution $p(a|s)$ rather than its mean.

### Diffusion Policy: Architecture and Temporal Horizons

**Diffusion Policy** (Chi et al., RSS 2023) applies the denoising diffusion framework to action generation. It is imitation learning for robot manipulation: trained on demonstrations, with no reward and no critic. At inference time, the policy starts from pure Gaussian noise in action space and iteratively denoises it conditioned on the current observation:

$$A^{k-1}_t = \alpha \left( A^k_t - \gamma\, \epsilon_\theta(O_t, A^k_t, k) + \mathcal{N}(0, \sigma^2 I) \right)$$

Training is supervised: take a clean action sequence $A^0_t$ from the dataset, corrupt it to $A^k_t$ by adding noise at level $k$, and train the network $\epsilon_\theta$ to predict the added noise:

$$\mathcal{L} = \mathbb{E}_{k, A^0_t, \epsilon}\left[\|\epsilon - \epsilon_\theta(O_t, A^k_t, k)\|^2\right]$$

Three temporal design choices distinguish Diffusion Policy from single-step policies:

**Observation horizon $T_o$:** how many past observations the policy receives. With $T_o = 2$, the robot sees the current and previous frame – giving velocity information without explicit state estimation.

**Prediction horizon $T_p$:** how many future action steps the diffusion model outputs in a single denoising pass. Typically $T_p = 16$. Predicting a chunk of the future rather than one step at a time creates temporally coherent action sequences and avoids high-frequency jitter.

**Action horizon $T_a$:** how many of the $T_p$ predicted actions are actually executed before replanning. Typically $T_a = 8$. The policy executes the first half of its plan, re-observes, and generates a new plan. This receding-horizon structure provides robustness: errors in the later part of the prediction are corrected by replanning rather than accumulating.

For the denoising backbone, the paper proposes two architectures: a 1D temporal convolutional network with FiLM conditioning (scales and shifts hidden activations by learned functions of the observation) as the default workhorse, and a Transformer decoder with cross-attention to observations for tasks with complex temporal structure.

**Diffuser** (Janner et al., ICML 2022) takes the trajectory-level view: model the entire $(s_1, a_1, r_1, s_2, \ldots)$ jointly as a diffusion process, then steer generation toward high-reward trajectories using classifier guidance:

$$\text{trajectory} \sim p_\theta(\tau) \cdot \exp(\beta \cdot J(\tau))$$

This is planning without an explicit dynamics model – the diffusion model encodes dynamics implicitly in its learned trajectory distribution.

**Decision Diffuser** (Ajay et al., ICLR 2023) separates return conditioning from trajectory generation, enabling test-time composition: multiple reward functions can be combined by multiplying their conditioning signals during denoising. For industrial applications where the reward trades off energy, quality, and throughput, this allows weight adjustment at deployment without retraining.

The computational cost of iterative denoising – typically 10–100 forward passes per action – is the main obstacle for fast industrial control loops. Recent work on consistency models and flow matching reduces this to one or a few steps, making diffusion-class policies practically deployable in real-time settings.

### Diffusion for Offline RL: Toward Scalable Policy Classes

The combination of diffusion and Transformer architectures is an active direction, driven by a concrete observation: the denoising network inside a diffusion model does not have to be a U-Net. **Diffusion Transformers (DiT)** (Peebles & Xie, ICCV 2023) replaced the U-Net backbone with a standard Transformer in image generation and demonstrated favorable scaling – larger models trained on more data improve predictably. The natural question for offline RL is whether the same substitution works for policy and planning networks.

Several lines of work bring diffusion into offline RL, though not yet with Transformer backbones as a rule:

**Diffusion Q-Learning (DQL)** (Wang et al., ICLR 2023) uses a diffusion model as the policy class inside an actor-critic framework for offline RL. The policy is trained with the denoising loss on dataset actions, which keeps it near the behavior policy, plus a term that maximizes $Q$ of the generated action, backpropagated through the denoising chain. On D4RL, Diffusion-QL reported the best results among the methods it compared against – Gaussian-policy methods such as CQL and IQL among them – on most of the tasks it was evaluated on, not on all of them.

**DTQL** (Chen et al., NeurIPS 2024) addresses the inference cost problem: iterative denoising is too slow for fast control loops. DTQL trains a dual-policy system – a diffusion model for behavior cloning that defines a trust region, and a fast one-step policy for actual deployment. This separation decouples expressiveness from inference speed, a practically important design for industrial applications.

**Reasoning with Latent Diffusion** (Venkatraman et al., ICLR 2024) applies diffusion in the latent space of a world model rather than in action space – combining model-based planning with diffusion's multimodal expressiveness.

<!-- book-insert: ch13-diffusion-methods -->

There is no "DiT for offline RL" result yet, and the evidence does not show either architecture dominating. Transformer backbones appear inside diffusion policies – Diffusion Policy itself offers one – and diffusion policies are a promising expressive policy class for offline RL, at a cost in inference time and tuning that Gaussian policies do not pay. Whether this combination scales the way language models do – where a single large model trained on diverse data transfers to new tasks with minimal fine-tuning – is the open empirical question that the next few years will answer.

### Offline-to-Online: Bridging the Gap

A purely offline policy is static by definition. Real deployments need adaptation: the process changes, new operating modes are introduced, constraints are revised. **Offline-to-online RL** initializes from an offline-trained policy and continues training with limited online interaction.

The challenge: naively fine-tuning an offline policy online causes catastrophic forgetting of the conservative behavior that made the offline policy safe. Methods like **IQL with online fine-tuning** (Kostrikov et al., 2022) and **Cal-QL** (Nakamoto et al., 2023) maintain the offline pessimism during early online training and gradually relax it as the online data accumulates. This is a plausible structure for industrial deployment: treat the offline policy as a **starting candidate**, then improve it only under explicit safety constraints and gated rollout – not because offline metrics alone certified it as safe.

### Safe Offline RL and Formal Verification

The Lagrangian approach of Chapter 9 provides constraint satisfaction in expectation – it minimizes expected violations but does not guarantee zero violations. For safety-critical applications, this is insufficient.

[Conservative Safety Critics](https://research.nvidia.com/labs/srl/publication/bharadhwaj-2021-conservative/) (Bharadhwaj et al., 2021) learns a conservative overestimate of catastrophic-failure risk to guide safer online exploration. If $Q_c(s,a)$ represents cost or failure risk, an action-level filter should require $Q_c(s,a)\leq d$, not a lower bound on risk. [CVPO](https://proceedings.mlr.press/v162/liu22b.html) (Liu et al., 2022) instead optimizes a constrained RL objective with an expected cumulative-cost budget, $\mathbb{E}_\pi[\sum_t\gamma^t c_t]\leq d$; this is not the same as a pointwise risk filter. Both are adjacent safe/off-policy RL methods, not purely fixed-dataset offline RL algorithms. Their guarantees depend on their assumptions and estimates; neither constitutes formal verification or an unconditional guarantee of zero violations.

Formal verification of neural network policies – proving that a policy satisfies a constraint for *all* states in a given set – remains computationally intractable for large networks. But for the low-dimensional state spaces typical of industrial process control (5–20 variables), recent work on Lyapunov-based verification (Berkenkamp et al., 2017; Chang et al., 2019) makes formal safety certificates increasingly feasible.

### Large Language Models as Reward Designers

The reward specification problem – arguably the hardest unsolved problem in applied offline RL – may be approachable through large language models. Rather than asking an engineer to write a reward function from scratch, one can ask an LLM to translate a natural language description of good control behavior into a mathematical reward function, verify it against example trajectories, and iteratively refine it based on policy performance.

**EUREKA** (Ma et al., 2023) demonstrates this loop: GPT-4 generates reward functions for robotic manipulation tasks, evaluates them on rollouts, and self-improves them over iterations, and outperforms expert-written rewards on most of the tasks studied – 83% in the paper, which describes the result as human-level reward design. Adapting this approach to industrial process control – where the desired behavior is articulable but hard to formalize – is a natural and near-term direction. <!-- full-edition: A reward written by an LLM is still a hypothesis: test it with the questions of Chapter {ch:offline-irl}, like one written by hand. -->

---

## Industrial Deployment: Gated Readiness

Industrial rollout should be treated as a **sequence of admission gates**, not a fixed algorithm recipe. No offline RL method – including CQL, IQL, or physics-informed variants – is deployable from training metrics alone. Each gate asks whether you have enough evidence to move to the next level of authority over the plant.

![Four deployment gates with growing authority over the plant and a stop or fallback at each gate](../figures/ch13/deployment_gates.svg)

### Gate 1 – Data and support

**Goal:** Confirm the problem is RL-shaped and the logs support the intended ambition (Chapters 1–3, 12).

- Document behavior-policy diversity, state/action coverage, reward definition, and hard constraints.
- Run BC and at least one OPE method; flag regions where the target policy is unsupported.

**Stop / fallback:** Do not promote a value-based offline policy. Stay on **BC + rules**, **MPC with a trusted model**, or the **current operator strategy** until data and reward quality improve.

### Gate 2 – Offline evaluation

**Goal:** Stress-test the candidate policy **before** it touches the process.

- Compare OPE estimators; disagreement is a stop signal.
- Replay or simulate constraint checks (`IndustrialEvaluator`-style metrics in Chapter 10).
- Review failure modes: OOD actions, misspecified reward, physics model gaps.

**Stop / fallback:** Keep the **behavior policy** or **BC baseline** in authority. Treat the offline-trained policy as experimental until offline evaluators align with engineering judgment.

### Gate 3 – Shadow deployment

**Goal:** Run the candidate policy **in parallel** with production control – compute recommended actions, log them, do **not** actuate (or actuate only in a high-fidelity simulator tied to live state).

- Monitor proposed vs actual actions, constraint margins, and operator overrides.
- Remember what shadow mode cannot show. The plant keeps following the current controller, so the states it visits are not the ones the candidate would produce; shadow mode checks operational compatibility and the distribution of proposed actions, not what would have happened had they been applied. Constraint margins of *proposed* actions are predictions, not observations.

**Stop / fallback:** **Current controller** remains in the loop. Shadow mode continues until stakeholders agree the candidate is stable and interpretable enough for limited trials.

### Gate 4 – Limited rollout

**Goal:** Grant **bounded** control authority with continuous monitoring.

- Cap step size, rate limits, or operating envelope; require **operator approval** for mode changes when risk warrants it.
- Monitor distribution shift and trigger **retraining or rollback** when live states leave the training support (see Chapter 10: drift detection and fallback policies).
- Optional offline-to-online fine-tuning only **after** a successful limited rollout, with constraints unchanged.

**Stop / fallback:** Automatic revert to **BC/rules**, **baseline MPC**, or **manual control** on alarm – not “let the RL policy ride through.”

<!-- book-insert: ch13-operator-in-the-loop -->

---

> **Example metrics from the Chapter 10 case study (illustrative only).**  
> In that coating-process benchmark (ten seeds, 95% $t$-intervals), CQL reaches a return of **−1.4 [−1.5, −1.4]** against **−2.7** for BC and keeps the level two to three times closer to its setpoint, with **no constraint violations observed** even from disturbed starts (which is not proof of safety); the bounds penalty adds about **0.05–0.07** in a paired comparison. HybridMOReL averages **−5.6** (interquartile mean **−3.6 [−7.5, −3.0]**) on the logged five-variable state, where one seed drives the level out of bounds in **62%** of disturbed steps; with the delayed feed commands in the state, HALT at the 80th percentile still fails on **4 of 20** seeds (seeds 0–9 and ten fresh ones) and the same agent without HALT on none; without HALT – then model-based SAC with no pessimism – the same agent reaches **−1.2** on the learned model, as with the true dynamics, ahead of CQL – and **−1.3** even on the logged state, where its physics prior is wrong on the filler loop. `diagnose_physics_coverage` gives the filler fraction an explained variance of about **−50%** on the logged state, with an MSE skill about as low – worse than predicting no change – and **+64%** with the delayed commands: the warning sign to act on before leaning on hybrid rollouts. These are numbers for one simulated process, not a universal ranking.  
> **Your** stop rules and numeric bars must be set from **process risk**: equipment damage, product quality, regulatory exposure, and reversibility of interventions. Do not import these numbers as industry-wide safety criteria.

---

## Closing Remarks

Offline RL is not a solved problem. The algorithms in this book are powerful tools with well-understood failure modes, not black boxes to be applied without thought. The most important thing a practitioner can do is understand those failure modes well enough to recognize when they are occurring.

The questions worth sitting with:

*What did the behavior policy never do?* The regions of state-action space absent from the dataset are the regions where every offline RL algorithm is speculating. Knowing them is more valuable than any algorithmic improvement.

*What does the physics model get wrong?* The residual tells you. Run `diagnose_physics_coverage` before every training run. Where the physics explains little of a key variable's increments, the residual network carries that variable, and its predictions are only as trustworthy as the data near them.

*What would violating a constraint actually mean?* The answer determines whether expected-violation methods (e.g. Lagrangian / pessimistic offline RL) or a formal safety layer (hard limits, verified backup controller) is appropriate – and which **gate** must pass before any learned policy receives authority.

The field will continue to develop – diffusion transformers will scale, offline-to-online methods will mature, LLM-based reward design will reduce the specification burden. But the fundamental structure of the problem – learning from fixed data, generalizing cautiously, respecting physics – will remain. The tools in this book are not a snapshot of a passing trend. They are the vocabulary in which the next decade of work will be written.

---

## References

**Benchmarks for Industrial and Safe Offline RL**

- Hein, D., Depeweg, S., Tokic, M., Udluft, S., Hentschel, A., Runkler, T. A., et al. (2017). *A Benchmark Environment Motivated by Industrial Control Problems (Industrial Benchmark).* IEEE SSCI. [arXiv:1709.09480](https://arxiv.org/abs/1709.09480).
- Qin, R.-J., Zhang, X., Gao, S., Chen, X.-H., Li, Z., Zhang, W., & Yu, Y. (2022). *NeoRL: A Near Real-World Benchmark for Offline Reinforcement Learning.* NeurIPS Datasets and Benchmarks. [arXiv:2102.00714](https://arxiv.org/abs/2102.00714).
- Liu, Z., Guo, Z., Lin, H., Yao, Y., Zhu, J., Cen, Z., et al. (2024). *Datasets and Benchmarks for Offline Safe Reinforcement Learning (DSRL).* Journal of Data-centric Machine Learning Research. [arXiv:2306.09303](https://arxiv.org/abs/2306.09303).

**Imitation Learning**

- Ho, J., & Ermon, S. (2016). *Generative Adversarial Imitation Learning.* NeurIPS. [arXiv:1606.03476](https://arxiv.org/abs/1606.03476). *(GAIL)*
- Kostrikov, I., Nachum, O., & Tompson, J. (2020). *Imitation Learning via Off-Policy Distribution Matching.* ICLR. [arXiv:1912.05032](https://arxiv.org/abs/1912.05032). *(ValueDICE)*
- Garg, D., Chakraborty, S., Cundy, C., Song, J., Geist, M., & Ermon, S. (2021). *IQ-Learn: Inverse soft-Q Learning for Imitation.* NeurIPS. [arXiv:2106.12142](https://arxiv.org/abs/2106.12142).

**Decision Transformers and Sequence Models**

- Chen, L., Lu, K., Rajeswaran, A., Lee, K., Grover, A., Laskin, M., Abbeel, P., Srinivas, A., & Mordatch, I. (2021). *Decision Transformer: Reinforcement Learning via Sequence Modeling.* NeurIPS. [arXiv:2106.01345](https://arxiv.org/abs/2106.01345).
- Janner, M., Li, Q., & Levine, S. (2021). *Offline Reinforcement Learning as One Big Sequence Modeling Problem.* NeurIPS. [arXiv:2106.02039](https://arxiv.org/abs/2106.02039). *(Trajectory Transformer)*
- Yamagata, T., Khalil, A., & Santos-Rodriguez, R. (2023). *Q-learning Decision Transformer: Leveraging Dynamic Programming for Conditional Sequence Modelling in Offline RL.* ICML. [arXiv:2209.03993](https://arxiv.org/abs/2209.03993). *(QDT)*
- Kumar, A., Agarwal, R., Geng, X., Tucker, G., & Levine, S. (2023). *Offline Q-Learning on Diverse Multi-Task Data Both Scales And Generalizes.* ICLR. [arXiv:2211.15144](https://arxiv.org/abs/2211.15144).
- Chebotar, Y., Vuong, Q., Irpan, A., Hausman, K., Xia, F., Lu, Y., et al. (2023). *Q-Transformer: Scalable Offline Reinforcement Learning via Autoregressive Q-Functions.* CoRL. [arXiv:2309.10150](https://arxiv.org/abs/2309.10150).

**Diffusion Models for Offline RL**

- Janner, M., Du, Y., Tenenbaum, J. B., & Levine, S. (2022). *Planning with Diffusion for Flexible Behavior Synthesis.* ICML. [arXiv:2205.09991](https://arxiv.org/abs/2205.09991). *(Diffuser)*
- Ajay, A., Du, Y., Gupta, A., Tenenbaum, J., Jaakkola, T., & Agrawal, P. (2023). *Is Conditional Generative Modeling all you need for Decision-Making?* ICLR. [arXiv:2211.15657](https://arxiv.org/abs/2211.15657). *(Decision Diffuser)*
- Chi, C., Feng, S., Du, Y., Xu, Z., Cousineau, E., Burchfiel, B., & Song, S. (2023). *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion.* RSS. [arXiv:2303.04137](https://arxiv.org/abs/2303.04137).

**Diffusion Models and Transformers for Offline RL**

- Peebles, W., & Xie, S. (2023). *Scalable Diffusion Models with Transformers.* ICCV. [arXiv:2212.09748](https://arxiv.org/abs/2212.09748). *(DiT architecture – the backbone trend)*
- Wang, Z., Hunt, J.J., & Zhou, M. (2023). *Diffusion Policies as an Expressive Policy Class for Offline Reinforcement Learning.* ICLR. [arXiv:2208.06193](https://arxiv.org/abs/2208.06193). *(DQL – diffusion as policy class)*
- Chen, T., Wang, Z., & Zhou, M. (2024). *Diffusion Policies creating a Trust Region for Offline Reinforcement Learning.* NeurIPS. [arXiv:2405.19690](https://arxiv.org/abs/2405.19690). *(DTQL – fast inference)*
- Venkatraman, S., Khaitan, S., Akella, R.T., Dolan, J., Schneider, J., & Berseth, G. (2024). *Reasoning with Latent Diffusion in Offline Reinforcement Learning.* ICLR. *(diffusion in latent world model space)*

**Flow Matching and Consistency Models**

- Lipman, Y., Chen, R.T.Q., Ben-Hamu, H., Nickel, M., & Le, M. (2022). *Flow Matching for Generative Modeling.* [arXiv:2210.02747](https://arxiv.org/abs/2210.02747).
- Song, Y., Dhariwal, P., Chen, M., & Sutskever, I. (2023). *Consistency Models.* ICML. [arXiv:2303.01469](https://arxiv.org/abs/2303.01469).

**Offline-to-Online RL**

- Kostrikov, I., Nair, A., & Levine, S. (2022). *Offline Reinforcement Learning with Implicit Q-Learning.* ICLR. [arXiv:2110.06169](https://arxiv.org/abs/2110.06169). *(IQL + online fine-tuning)*
- Nakamoto, M., Zhai, Y., Singh, A., Mark, M.S., Ma, Y., Finn, C., Kumar, A., & Levine, S. (2023). *Cal-QL: Calibrated Offline RL Pre-Training for Efficient Online Fine-Tuning.* NeurIPS. [arXiv:2303.05479](https://arxiv.org/abs/2303.05479).

**Safe Offline RL**

- Liu, Z., Cen, Z., Isenbaev, V., Liu, W., Wu, S., Li, B., & Zhao, D. (2022). *Constrained Variational Policy Optimization for Safe Reinforcement Learning.* ICML. [arXiv:2201.11927](https://arxiv.org/abs/2201.11927). *(CVPO)*
- Bharadhwaj, H., Kumar, A., Rhinehart, N., Levine, S., Shkurti, F., & Garg, A. (2021). *Conservative Safety Critics for Exploration.* ICLR. [arXiv:2010.14497](https://arxiv.org/abs/2010.14497). *(CSC)*
- Berkenkamp, F., Turchetta, M., Schoellig, A., & Krause, A. (2017). *Safe Model-based Reinforcement Learning with Stability Guarantees.* NeurIPS. [arXiv:1705.08551](https://arxiv.org/abs/1705.08551).
- Chang, Y.-C., Roohi, N., & Gao, S. (2019). *Neural Lyapunov Control.* NeurIPS. [arXiv:1905.09490](https://arxiv.org/abs/1905.09490).

**LLM-Based Reward Design**

- Ma, Y.J., Liang, W., Wang, G., Huang, D.A., Bastani, O., Jayaraman, D., Zhu, Y., Fan, L., & Anandkumar, A. (2023). *Eureka: Human-Level Reward Design via Coding Large Language Models.* [arXiv:2310.12931](https://arxiv.org/abs/2310.12931).

**Surveys and Foundations**

- Levine, S., Kumar, A., Tucker, G., & Fu, J. (2020). *Offline Reinforcement Learning: Tutorial, Review, and Perspectives on Open Problems.* [arXiv:2005.01643](https://arxiv.org/abs/2005.01643).
- Prudencio, R.F., Maximo, M.R.O.A., & Colombini, E.L. (2023). *A Survey on Offline Reinforcement Learning.* IEEE TNNLS. [arXiv:2203.01387](https://arxiv.org/abs/2203.01387).
