from __future__ import annotations

import numpy as np
import pytest
import torch
import gymnasium as gym

from plasticity_pilot.envs import ReverseActionWrapper, make_vec_env
from plasticity_pilot.evaluation import evaluate_model
from plasticity_pilot.interventions import (
    actor_layers,
    actor_probabilities,
    apply_hard_reset,
    assert_policy_architecture,
    kl_metrics,
    make_fresh_target,
    parameter_subset_snapshot,
    policy_snapshot,
    run_gradual_no_kl,
    run_joint_kl_reset,
    select_low_utility,
    snapshots_equal,
)
from run_experiment import make_model


class RecordingEnv(gym.Env):
    observation_space = gym.spaces.Box(-1, 1, shape=(4,), dtype=np.float32)
    action_space = gym.spaces.Discrete(2)

    def __init__(self):
        self.last_action = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32), {}

    def step(self, action):
        self.last_action = int(action)
        return np.array([0.5, 0.6, 0.7, 0.8], dtype=np.float32), 0.0, True, False, {}


@pytest.fixture()
def model():
    torch.set_num_threads(1)
    env = make_vec_env("A", 123, 4)
    instance = make_model(0, env)
    yield instance
    env.close()


@pytest.fixture()
def intervention_data(model):
    rng = np.random.default_rng(7)
    states_np = rng.normal(size=(512, 4)).astype(np.float32)
    selected, _, _ = select_low_utility(model.policy, states_np, 8)
    target = make_fresh_target(99, selected)
    states = torch.as_tensor(states_np)
    with torch.no_grad():
        old_probs = actor_probabilities(model.policy, states).detach().clone()
    return states_np, states, selected, target, old_probs


def test_action_wrapper_swaps_actions_and_preserves_observation():
    base = RecordingEnv()
    wrapped = ReverseActionWrapper(base)
    initial, _ = wrapped.reset(seed=1)
    np.testing.assert_allclose(initial, [0.1, 0.2, 0.3, 0.4], rtol=0, atol=1e-7)
    obs, *_ = wrapped.step(0)
    assert base.last_action == 1
    np.testing.assert_allclose(obs, [0.5, 0.6, 0.7, 0.8], rtol=0, atol=1e-7)
    wrapped.reset(seed=2)
    wrapped.step(1)
    assert base.last_action == 0


def test_expected_separate_actor_critic_architecture(model):
    assert_policy_architecture(model.policy)
    first, second, head = actor_layers(model.policy)
    assert first.weight.shape == (32, 4)
    assert second.weight.shape == (32, 32)
    assert head.weight.shape == (2, 32)
    actor_names = set(parameter_subset_snapshot(model.policy, "actor"))
    critic_names = set(parameter_subset_snapshot(model.policy, "critic"))
    assert actor_names.isdisjoint(critic_names)


def test_no_reset_has_zero_kl(model, intervention_data):
    _, states, _, _, old_probs = intervention_data
    mean_kl, p90_kl, _ = kl_metrics(model.policy, old_probs, states)
    assert abs(mean_kl) < 1e-8
    assert abs(p90_kl) < 1e-8


def test_hard_reset_exactly_replaces_selected_and_zeroes_outgoing(model, intervention_data):
    _, _, selected, target, _ = intervention_data
    before = policy_snapshot(model.policy)
    apply_hard_reset(model.policy, selected, target)
    _, second, head = actor_layers(model.policy)
    idx = torch.as_tensor(selected)
    mask = torch.ones(32, dtype=torch.bool)
    mask[idx] = False
    assert torch.equal(second.weight[idx], target.weight)
    assert torch.equal(second.bias[idx], target.bias)
    assert torch.count_nonzero(head.weight[:, idx]) == 0
    assert torch.equal(second.weight[mask], before["mlp_extractor.policy_net.2.weight"][mask])
    assert torch.equal(second.bias[mask], before["mlp_extractor.policy_net.2.bias"][mask])
    assert torch.equal(head.weight[:, mask], before["action_net.weight"][:, mask])
    assert torch.equal(head.bias, before["action_net.bias"])


def test_gradual_reset_changes_only_selected_incoming(model, intervention_data):
    _, _, selected, target, _ = intervention_data
    before = policy_snapshot(model.policy)
    critic_before = parameter_subset_snapshot(model.policy, "critic")
    logs = run_gradual_no_kl(model.policy, selected, target, steps=5)
    after = policy_snapshot(model.policy)
    _, second, _ = actor_layers(model.policy)
    idx = torch.as_tensor(selected)
    mask = torch.ones(32, dtype=torch.bool)
    mask[idx] = False
    assert logs[-1]["reset_progress"] > 0
    assert not torch.equal(second.weight[idx], before["mlp_extractor.policy_net.2.weight"][idx])
    assert torch.equal(second.weight[mask], before["mlp_extractor.policy_net.2.weight"][mask])
    assert torch.equal(second.bias[mask], before["mlp_extractor.policy_net.2.bias"][mask])
    allowed = {"mlp_extractor.policy_net.2.weight", "mlp_extractor.policy_net.2.bias"}
    for name in before:
        if name not in allowed:
            assert torch.equal(after[name], before[name]), name
    assert snapshots_equal(critic_before, parameter_subset_snapshot(model.policy, "critic"))


def test_joint_reset_finite_updates_actor_not_critic(model, intervention_data):
    _, states, selected, target, old_probs = intervention_data
    critic_before = parameter_subset_snapshot(model.policy, "critic")
    actor_before = parameter_subset_snapshot(model.policy, "actor")
    logs = run_joint_kl_reset(
        model.policy, states, old_probs, selected, target, steps=8, minibatch_size=128, seed=3
    )
    actor_after = parameter_subset_snapshot(model.policy, "actor")
    assert all(np.isfinite(row["kl_loss"]) and np.isfinite(row["reset_loss"]) for row in logs)
    assert logs[-1]["reset_progress"] > 0
    assert snapshots_equal(critic_before, parameter_subset_snapshot(model.policy, "critic"))
    assert any(not torch.equal(actor_before[name], actor_after[name]) for name in actor_before)
    # KL compensation should reach at least one parameter outside selected incoming rows.
    outside = [name for name in actor_before if name not in {"mlp_extractor.policy_net.2.weight", "mlp_extractor.policy_net.2.bias"}]
    assert any(not torch.equal(actor_before[name], actor_after[name]) for name in outside)


def test_evaluation_does_not_mutate_policy_or_optimizer(model):
    weights_before = policy_snapshot(model.policy)
    state_before = model.policy.optimizer.state_dict()
    returns = evaluate_model(model, "A", [1, 2])
    assert len(returns) == 2
    assert snapshots_equal(weights_before, policy_snapshot(model.policy))
    assert state_before == model.policy.optimizer.state_dict()


def test_saved_branch_is_identical_and_original_is_not_modified(model, tmp_path):
    checkpoint = tmp_path / "pre"
    before = policy_snapshot(model.policy)
    model.save(checkpoint)
    branch_env = make_vec_env("B", 900, 4)
    from stable_baselines3 import PPO

    branch = PPO.load(checkpoint, env=branch_env, device="cpu")
    assert snapshots_equal(before, policy_snapshot(branch.policy))
    _, second, _ = actor_layers(branch.policy)
    with torch.no_grad():
        second.bias[0].add_(1.0)
    assert snapshots_equal(before, policy_snapshot(model.policy))
    branch_env.close()
