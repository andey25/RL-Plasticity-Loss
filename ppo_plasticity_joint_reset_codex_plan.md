# Codex implementation brief: 30-minute pilot of KL-preserving neuron reset in PPO

**Task:** Implement, execute, and report a small, reproducible experiment evaluating a joint KL-preservation + neuron-reinitialization objective against three controls. Do not stop after writing code: run the experiment, save plots and raw metrics, and write a short results report. Do not invent results. Keep the initial run within a **30-minute wall-clock budget** where feasible; CPU speed varies, so prioritize a complete one-seed run over an incomplete two-seed run.

## 1. Research question and hypothesis

We want to test whether **gradually moving low-activation actor neurons toward fresh random initialization while penalizing policy change** can (a) preserve the policy's behavior at reset time and (b) improve subsequent adaptation compared with no reset or an instantaneous reset.

The proposed objective is

\[
L(\theta) = \mathbb E_{s\sim D_A}\left[D_{\mathrm{KL}}\left(\pi_{\mathrm{old}}(\cdot\mid s)\Vert\pi_\theta(\cdot\mid s)\right)\right] + \lambda\frac{\lVert\theta_R-\theta_R^{\mathrm{fresh}}\rVert_2^2}{\operatorname{numel}(\theta_R)}.
\]

- `D_A`: states sampled from the policy on **original task A**, before the intervention.
- `pi_old`: fixed pre-intervention policy; its action probabilities are detached.
- `pi_theta`: current, modified policy.
- `theta_R`: incoming weight rows **and biases** of selected neurons in the actor's second hidden layer.
- `theta_R_fresh`: newly sampled initialization values for those same parameters, fixed throughout the intervention.
- `lambda = 0.1` for the initial pilot, and log both loss terms separately. The reset penalty is **mean squared distance**, not an unnormalized sum, for consistent scaling.

This is a **soft KL penalty, not a guaranteed KL constraint**. The experiment must report observed KL rather than claiming that a bound was enforced.

The question is not whether random weights contain useful knowledge: the random target is meant to restore unused feature-learning capacity, while PPO subsequently learns reward-relevant features.

## 2. Environment and task switch

Use `gymnasium` **CartPole-v1**, no rendering and no custom physics. This environment has a four-dimensional observation and two discrete actions.

- **Task A:** Ordinary CartPole-v1; action 0 = left, action 1 = right.
- **Task B:** Identical CartPole-v1 except a minimal `gym.ActionWrapper` maps the agent's action `a` to physical action `1-a` before each `step`.
- Keep rewards, observations, termination rules, and reset distributions unchanged.
- Implement and unit-test the action wrapper. In particular, actions 0 and 1 must swap and observations must not be transformed.
- First train on task A. At the same checkpoint, branch into four conditions. Apply intervention **before** training on task B.

This deliberate action reversal makes adaptation measurable; it does **not** automatically establish plasticity loss. Record source-task performance and whether performance actually drops on B before training. If there is no meaningful drop, describe the test as inconclusive for adaptation.

## 3. Implementation stack and exact PPO settings

Use Python 3, `torch`, `gymnasium`, `stable-baselines3`, `numpy`, `pandas`, `matplotlib`. Use current compatible installed versions; save `pip freeze` (or `requirements-lock.txt`) to the results directory. Prefer **CPU** (`device="cpu"`) and `torch.set_num_threads(1)` to reduce overhead. Avoid building a new PPO implementation: use Stable-Baselines3 for ordinary PPO learning.

Set:

```python
PPO(
    "MlpPolicy", env, device="cpu", seed=seed,
    learning_rate=3e-4,
    n_steps=128,                 # 4 envs -> 512 rollout transitions/update
    batch_size=128,
    n_epochs=4,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.01,
    vf_coef=0.5,
    max_grad_norm=0.5,
    policy_kwargs=dict(
        activation_fn=torch.nn.ReLU,
        net_arch=dict(pi=[32, 32], vf=[32, 32]),
        ortho_init=True,
    ),
    verbose=0,
)
```

Use four independent envs in `DummyVecEnv` with distinct deterministic env seeds. No subprocess vector environment. Confirm with assertions that the network has two separate 32-wide actor hidden layers, a separate critic MLP, and a categorical action head. In current SB3, actor layers are in `policy.mlp_extractor.policy_net` and the categorical head is `policy.action_net`; do not silently rely on unverified layer indices.

Timesteps: task A pretraining **30,720 transitions per seed** (60 PPO rollout batches); task B adaptation **20,480 transitions per method per seed** (40 rollout batches). Evaluate B at 0 and every 2,560 transitions (8 intervals). Try seeds `0` and `1`, but use the run-budget procedure in Section 9.

If pre-intervention mean return on task A is under 150 over 10 evaluation episodes, optionally extend task A training by 10,240 transitions, up to 40,960, and record the change. Do not pretend the checkpoint is a mature policy if it is not. Use the same saved checkpoint across all four conditions **within that seed**.

## 4. Select neurons and construct fresh targets

After training task A, collect at least **2,048 states** by running the pre-intervention policy on task A with fixed, logged seeds. Retain the raw observations (`float32`), ideally sampled from multiple episodes. These states are the fixed dataset `D_A` for calculating neuron utility and KL.

Compute post-ReLU activations `h_i(s)` of the actor's **second** hidden layer (32 neurons). For each neuron:

\[
a_i = \mathbb E_{s\in D_A}|h_i(s)|, \quad
u_i = a_i / (\operatorname{mean}_j a_j+10^{-8}).
\]

- Select the **8 neurons with lowest `nu_i`** (25% of the layer), with deterministic tie-breaking. Fix this selection for all conditions within a seed.
- Log each `nu_i` and the count of effectively inactive units, e.g. `nu_i < 0.025` and `nu_i < 0.1`. **Do not label every bottom-quartile unit dormant**: they may merely be relatively less active.
- Let `theta_R` contain selected rows of `second_actor_linear.weight` and selected elements of `.bias` (incoming parameters only). Do not include outgoing weights in the reset-target objective.
- Generate **one shared fresh target per seed** from the original initialization distribution, not from task rewards. For this SB3 setup, create a temporary 32-by-32 linear layer, initialize its weight orthogonally with gain `sqrt(2)` and its bias to zero, and take the corresponding selected rows/elements. Store this target. Each condition for that seed uses the **same** indices and target.
- Never reinitialize the critic or change the action-head bias.

Do not use the same rollout RNG state for interventions in ways that make one condition unfair; reset and log RNG seeds at the start of task B training. Use the same evaluation episode seeds for every condition, independent of the training seeds.

## 5. Four conditions

All four must branch from the **identical saved pre-intervention model** (including policy and critic weights). Make sure each has a new task-B environment and a fresh, comparable PPO optimizer state. In particular, to avoid unequal inherited Adam momentum after intervention, **clear PPO optimizer moment state for every branch immediately before B training**, including no-reset. Preserve PPO hyperparameters unchanged.

### A. `no_reset`

No parameter intervention. Evaluate task A/B, then continue PPO on B. This is the principal learning baseline.

### B. `hard_reset`

Apply a ReDo-**style** hard reset at the same selected neurons:

- Copy fresh target values directly into selected incoming weights and biases of the actor's second hidden layer.
- Set the selected neurons' outgoing weights to zero: `policy.action_net.weight[:, selected_indices] = 0`. Leave all other action-head weights and bias unchanged.
- This is a **controlled single-layer, fixed-count analogue**, not a complete faithful ReDo implementation; call it `hard_reset`, not an unqualified ReDo result.
- No extra policy fitting. Evaluate A/B immediately afterward, then continue PPO on B.

### C. `gradual_no_kl`

Start from original actor parameters and run **200 offline gradient steps** with Adam `lr=1e-3`, using only:

\[
L_{\mathrm{reset}}=\operatorname{mean}[(\theta_R-\theta_R^{\mathrm{fresh}})^2].
\]

No KL term. Update only selected incoming weights/biases (other actor parameters should remain bitwise unchanged, because this loss has no gradients through them). This is essential for attributing any effect of the joint objective to KL rather than to gradual movement alone. Use the same reset target and intervention step count as in condition D.

### D. `joint_kl_reset` — proposed method

Start from the original actor and run **200 offline gradient steps** with Adam `lr=1e-3` on:

\[
L = L_{\mathrm{KL}} + 0.1 L_{\mathrm{reset}}.
\]

- Optimize **all actor parameters**: both actor hidden layers and categorical action head. The reset loss directly acts only on selected neurons; the KL term can update the other actor parameters to compensate.
- Do not optimize the critic during this offline intervention. Verify the critic is unchanged.
- Use minibatches of 256 sampled from the **same pre-switch `D_A`**. Recompute current action probabilities each gradient step; precompute the frozen old policy probabilities once on `D_A`. Compute **exact categorical** `D_KL(pi_old || pi_current)` using `torch.distributions.kl_divergence` or the equivalent probability expression, averaging over states.
- Keep the target fixed; do not change random target each step. No PPO rewards, returns, advantages, or task-B data during the offline intervention.
- Log both loss components and their sum every 10 steps, full-dataset KL at steps 0/50/100/150/200, and reset progress. Avoid accidental gradients into the old policy.

A useful reset progress metric is

\[
P=1-\frac{\|\theta_R-\theta_R^{\mathrm{fresh}}\|_2}{\|\theta_R^{\mathrm{before}}-\theta_R^{\mathrm{fresh}}\|_2}.
\]

`P=0` means no movement toward the target, `P=1` means target reached. Report it for all methods. Do not silently enforce an arbitrary progress cutoff; a low value is a valid negative result. If `lambda=0.1` produces little progress, report that rather than replacing the method with a hand-tuned version after observing returns.

**Important:** the KL objective is used only at reset time. After the intervention, every method trains on task B with the **same ordinary PPO loss and settings**. No ongoing KL distillation during B learning.

## 6. Evaluations and metrics

Use **deterministic action selection** (`model.predict(..., deterministic=True)`) and the same fixed set of 10 evaluation episode seeds for every condition, independent of training. For efficiency, B-learning checkpoints can use 5 fixed episodes each, but use 10 episodes for pre/post reset and final comparisons.

At the shared task-A checkpoint, record `A_before` and `B_before` without intervention. Immediately after each method's intervention (before any B PPO updates), record:

1. `A_after`, `B_after`: mean episode return and per-episode returns. CartPole-v1 maximum episode length is 500.
2. `A_retention_delta = A_after - A_before` (closer to 0 means less immediate behavioral damage in A).
3. `KL_old_new`: exact mean categorical KL on all `D_A`; also log 90th percentile per-state KL, not just average.
4. `reset_progress`, mean selected neuron utility before and after, and fraction of near-zero activations.
5. `actor_parameter_change_norm` and a Boolean check that critic weights did not change during intervention.

Then train on task B for 20,480 transitions, logging mean episode return at steps **0, 2,560, 5,120, ..., 20,480**. At the end record:

- **Adaptation AUC:** trapezoidal integral of mean B evaluation return versus B training timesteps, divided by 20,480. This has units of mean episode return and rewards learning sooner, not only final outcome.
- **Final B return:** mean over 10 fixed episodes at 20,480 steps.
- **Early B return:** mean at 5,120 steps, plus optionally change since step 0.
- **Final A return:** reevaluate task A once to document forgetting; this is secondary because training B can conflict with doing A well.
- Activation/utility statistics after adaptation (at least once on final B rollouts), plus total wall-clock runtime and time spent in offline intervention.

Log raw episodes, checkpoint data and intervention curves to CSV rather than just displaying console summaries. Include per-seed results; with one or two seeds, do not claim statistical significance or plot misleading confidence intervals. If B was not initially harder than A, flag the test as weak.

## 7. Plots and tabular results

Produce these outputs under `results/`:

1. `adaptation_curves.png` — B evaluation return against post-switch training transitions, one line per method; show separate seed traces lightly if two seeds, and a thick mean line if helpful.
2. `intervention_tradeoff.png` — scatter of immediate mean KL (x) versus immediate A retention delta (y), label methods, per seed. Include an annotation with each method's reset progress or a second panel/bar plot if easier.
3. `joint_optimization.png` — for `joint_kl_reset`, KL loss, reset loss, and reset progress by offline gradient step; separate scales or plots as appropriate.
4. `summary.csv` — one row per seed and method, with at least: seed, method, pre_A_return, pre_B_return, post_A_return, post_B_return, mean_KL, p90_KL, reset_progress, early_B_return, B_auc, final_B_return, final_A_return, intervention_seconds, total_seconds.
5. `results.md` — short data-driven interpretation, including negative results and limitations.

**Do not manufacture or extrapolate curves.** If a run fails or is incomplete, save existing results and state exactly which methods and seeds completed.

## 8. Critical correctness checks

Before running the full experiment, create a quick smoke test (e.g. 1,024 A steps + 1,024 B steps for one condition) and tests asserting:

- Action reversal wrapper actually swaps left/right.
- Actor and critic MLP architecture/linear-layer shapes are as expected.
- All branches load identical pre-intervention policy/critic parameters and shared selected indices/targets.
- The `no_reset` branch yields zero KL versus the pre-intervention policy on `D_A` (up to float precision).
- `hard_reset` overwrites selected incoming rows/biases exactly and zeros only the specified outgoing action-head columns.
- `gradual_no_kl` changes only the selected incoming parameters, not unselected weights or the critic.
- `joint_kl_reset` gets nonzero gradients for selected reset parameters, leaves critic unchanged, and can update unselected actor parameters through KL.
- All KLs and losses remain finite. Old policy outputs are detached.
- Evaluating the model does not mutate its weights or PPO optimizer state.
- Every method starts B learning from its intended post-intervention checkpoint. PPO optimizer states are cleared consistently and B environments use the reversed action mapping.
- The pre-intervention policy is not accidentally modified by branch updates.

Check that reset progress is computed using the **same pre-reset weights and same target**. Inspect actual loss values; do not silently adjust coefficients or implementation to produce attractive results.

## 9. Execution protocol and time budget

Implement the full pipeline first. Suggested files:

```
requirements.txt
run_experiment.py
plasticity_pilot/envs.py
plasticity_pilot/interventions.py
plasticity_pilot/evaluation.py
tests/test_interventions.py
results/...
README.md
```

Suggested CLI:

```bash
python run_experiment.py --seeds 0 --output results/seed0
python run_experiment.py --seeds 1 --output results/seed1
python run_experiment.py --aggregate results/seed0 results/seed1 --output results/combined
```

Support an optional `--smoke-test` that uses greatly reduced step counts. Reuse the task-A checkpoint per seed; **never retrain task A for each method**.

Run a full seed-0 experiment first. If ample time remains, run seed 1. If it appears likely to exceed the 30-minute budget, finish seed 0 completely instead of leaving partial conditions across multiple seeds. The code should save results incrementally after each branch/checkpoint and be rerunnable. No expensive hyperparameter search. A single seed is enough only for an engineering sanity check, not a reliable empirical conclusion.

It is acceptable to report “no detected advantage,” “the joint method barely moved selected neurons,” or “the baseline policy did not sufficiently learn task A”; these are real preliminary results. Avoid modifying the experiment after seeing adaptation outcomes to make our method win.

## 10. Final Codex response required

Once implementation and execution finish, report:

- What was implemented and which tests passed.
- Exactly which seeds/conditions completed, measured total wall time, package versions, and any deviations from this plan.
- A compact numerical table of pre/post return, KL, progress, B AUC and final B return for each condition.
- Links/paths to CSVs, plots, and saved model checkpoints.
- A candid 1–3 paragraph conclusion: Did the joint method preserve policy better than reset-only? Did it reset neurons substantially? Did that translate into improved adaptation against no reset and hard reset? If not, what failed?
- One **specific** next experiment if the pilot is promising (more seeds or a harder nonstationary task), and one if it is inconclusive.

### Interpretation guardrails

This pilot measures **immediate policy preservation** and **learning after a task change**. It does *not* directly prove loss or restoration of plasticity. Stronger claims would require repeated task changes or long pretraining, several seeds, and tests controlling for mere parameter perturbation. Treat performance from 1–2 seeds as diagnostic evidence only.

### Sources for API and method checks

- Gymnasium CartPole: https://gymnasium.farama.org/environments/classic_control/cart_pole/
- Stable-Baselines3 PPO: https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html
- Stable-Baselines3 custom policies: https://stable-baselines3.readthedocs.io/en/master/guide/custom_policy.html
- ReDo method background: https://psc-g.github.io/posts/research/rl/redo/
