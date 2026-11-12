from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class FreshTarget:
    weight: torch.Tensor
    bias: torch.Tensor


def actor_layers(policy) -> tuple[nn.Linear, nn.Linear, nn.Linear]:
    net = policy.mlp_extractor.policy_net
    if len(net) != 4 or not isinstance(net[0], nn.Linear) or not isinstance(net[2], nn.Linear):
        raise AssertionError(f"Unexpected actor network: {net}")
    first, second = net[0], net[2]
    head = policy.action_net
    if (first.in_features, first.out_features) != (4, 32):
        raise AssertionError(f"Unexpected first actor layer shape: {first}")
    if (second.in_features, second.out_features) != (32, 32):
        raise AssertionError(f"Unexpected second actor layer shape: {second}")
    if not isinstance(head, nn.Linear) or (head.in_features, head.out_features) != (32, 2):
        raise AssertionError(f"Unexpected categorical head: {head}")
    return first, second, head


def assert_policy_architecture(policy) -> None:
    actor_layers(policy)
    critic = policy.mlp_extractor.value_net
    if len(critic) != 4 or not isinstance(critic[0], nn.Linear) or not isinstance(critic[2], nn.Linear):
        raise AssertionError(f"Unexpected critic network: {critic}")
    if (critic[0].in_features, critic[0].out_features) != (4, 32):
        raise AssertionError("Unexpected first critic layer")
    if (critic[2].in_features, critic[2].out_features) != (32, 32):
        raise AssertionError("Unexpected second critic layer")
    if not isinstance(policy.value_net, nn.Linear) or policy.value_net.in_features != 32:
        raise AssertionError("Unexpected value head")
    distribution = policy.get_distribution(torch.zeros(2, 4, device=next(policy.parameters()).device))
    if not isinstance(distribution.distribution, torch.distributions.Categorical):
        raise AssertionError("Policy does not use a categorical action distribution")


def tensor_states(policy, states: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(states, dtype=torch.float32, device=next(policy.parameters()).device)


def actor_probabilities(policy, states: torch.Tensor) -> torch.Tensor:
    return policy.get_distribution(states).distribution.probs


def second_activations(policy, states: np.ndarray | torch.Tensor) -> torch.Tensor:
    if not torch.is_tensor(states):
        states = tensor_states(policy, states)
    first, second, _ = actor_layers(policy)
    return torch.relu(second(torch.relu(first(states))))


def neuron_utilities(policy, states: np.ndarray | torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    with torch.no_grad():
        activations = second_activations(policy, states)
        means = activations.abs().mean(dim=0)
        utilities = means / (means.mean() + 1e-8)
    return means.cpu().numpy(), utilities.cpu().numpy()


def select_low_utility(policy, states: np.ndarray, count: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    means, utilities = neuron_utilities(policy, states)
    indices = np.lexsort((np.arange(len(utilities)), utilities))[:count].astype(np.int64)
    return indices, means, utilities


def make_fresh_target(seed: int, selected: np.ndarray) -> FreshTarget:
    """Sample the exact SB3 orthogonal initialization without perturbing global RNG."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        layer = nn.Linear(32, 32)
        nn.init.orthogonal_(layer.weight, gain=math.sqrt(2.0))
        nn.init.constant_(layer.bias, 0.0)
    idx = torch.as_tensor(selected, dtype=torch.long)
    return FreshTarget(layer.weight.detach()[idx].clone(), layer.bias.detach()[idx].clone())


def policy_snapshot(policy) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu().clone() for name, value in policy.state_dict().items()}


def parameter_subset_snapshot(policy, subset: str) -> dict[str, torch.Tensor]:
    state = policy_snapshot(policy)
    if subset == "actor":
        return {
            name: value
            for name, value in state.items()
            if "mlp_extractor.policy_net" in name or name.startswith("action_net.")
        }
    if subset == "critic":
        return {
            name: value
            for name, value in state.items()
            if "mlp_extractor.value_net" in name or name.startswith("value_net.")
        }
    raise ValueError(subset)


def snapshots_equal(left: dict[str, torch.Tensor], right: dict[str, torch.Tensor]) -> bool:
    return left.keys() == right.keys() and all(torch.equal(left[key], right[key]) for key in left)


def parameter_change_norm(before: dict[str, torch.Tensor], after: dict[str, torch.Tensor]) -> float:
    total = 0.0
    for key in before:
        diff = after[key].double() - before[key].double()
        total += float(torch.sum(diff * diff))
    return math.sqrt(total)


def selected_vector(policy, selected: np.ndarray) -> torch.Tensor:
    _, second, _ = actor_layers(policy)
    idx = torch.as_tensor(selected, dtype=torch.long, device=second.weight.device)
    return torch.cat((second.weight[idx].reshape(-1), second.bias[idx].reshape(-1)))


def target_vector(policy, target: FreshTarget) -> torch.Tensor:
    device = next(policy.parameters()).device
    return torch.cat((target.weight.to(device).reshape(-1), target.bias.to(device).reshape(-1)))


def reset_progress(policy, selected: np.ndarray, target: FreshTarget, initial_distance: float) -> float:
    distance = float(
        torch.linalg.vector_norm(selected_vector(policy, selected) - target_vector(policy, target)).detach()
    )
    if initial_distance <= 1e-12:
        return 1.0
    return 1.0 - distance / initial_distance


def kl_metrics(policy, old_probs: torch.Tensor, states: torch.Tensor) -> tuple[float, float, torch.Tensor]:
    with torch.no_grad():
        current = actor_probabilities(policy, states)
        per_state = torch.sum(old_probs * (torch.log(old_probs.clamp_min(1e-12)) - torch.log(current.clamp_min(1e-12))), dim=1)
    values = per_state.detach().cpu().numpy()
    return float(values.mean()), float(np.quantile(values, 0.9)), per_state


def apply_hard_reset(policy, selected: np.ndarray, target: FreshTarget) -> None:
    _, second, head = actor_layers(policy)
    idx = torch.as_tensor(selected, dtype=torch.long, device=second.weight.device)
    with torch.no_grad():
        second.weight[idx] = target.weight.to(second.weight.device)
        second.bias[idx] = target.bias.to(second.bias.device)
        head.weight[:, idx] = 0.0


def _reset_loss(policy, selected: np.ndarray, target: FreshTarget) -> torch.Tensor:
    current = selected_vector(policy, selected)
    desired = target_vector(policy, target)
    return torch.mean((current - desired) ** 2)


def run_gradual_no_kl(
    policy,
    selected: np.ndarray,
    target: FreshTarget,
    steps: int = 200,
    learning_rate: float = 1e-3,
    initial_distance: float | None = None,
) -> list[dict[str, float]]:
    _, second, _ = actor_layers(policy)
    if initial_distance is None:
        initial_distance = float(
            torch.linalg.vector_norm(selected_vector(policy, selected) - target_vector(policy, target)).detach()
        )
    optimizer = torch.optim.Adam([second.weight, second.bias], lr=learning_rate)
    logs: list[dict[str, float]] = []
    for step in range(steps + 1):
        loss = _reset_loss(policy, selected, target)
        if step % 10 == 0 or step == steps:
            logs.append({
                "step": float(step),
                "kl_loss": 0.0,
                "reset_loss": float(loss.detach()),
                "total_loss": float(loss.detach()),
                "reset_progress": reset_progress(policy, selected, target, initial_distance),
                "full_dataset": 0.0,
            })
        if step == steps:
            break
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return logs


def run_joint_kl_reset(
    policy,
    states: torch.Tensor,
    old_probs: torch.Tensor,
    selected: np.ndarray,
    target: FreshTarget,
    steps: int = 200,
    learning_rate: float = 1e-3,
    reset_coefficient: float = 0.1,
    minibatch_size: int = 256,
    seed: int = 0,
    initial_distance: float | None = None,
) -> list[dict[str, float]]:
    if old_probs.requires_grad:
        raise AssertionError("Old probabilities must be detached")
    actor_parameters = [
        parameter
        for name, parameter in policy.named_parameters()
        if "mlp_extractor.policy_net" in name or name.startswith("action_net.")
    ]
    optimizer = torch.optim.Adam(actor_parameters, lr=learning_rate)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    if initial_distance is None:
        initial_distance = float(
            torch.linalg.vector_norm(selected_vector(policy, selected) - target_vector(policy, target)).detach()
        )
    logs: list[dict[str, float]] = []
    full_steps = {0, 50, 100, 150, 200, steps}
    for step in range(steps + 1):
        if step in full_steps:
            full_kl, _, _ = kl_metrics(policy, old_probs, states)
        else:
            full_kl = math.nan
        if step % 10 == 0 or step == steps:
            with torch.no_grad():
                current = actor_probabilities(policy, states)
                per_state = torch.sum(
                    old_probs * (torch.log(old_probs.clamp_min(1e-12)) - torch.log(current.clamp_min(1e-12))), dim=1
                )
                reset_value = _reset_loss(policy, selected, target)
                kl_value = per_state.mean()
                total_value = kl_value + reset_coefficient * reset_value
            logs.append({
                "step": float(step),
                "kl_loss": float(kl_value),
                "reset_loss": float(reset_value),
                "total_loss": float(total_value),
                "reset_progress": reset_progress(policy, selected, target, initial_distance),
                "full_dataset": float(full_kl),
            })
        if step == steps:
            break
        batch_size = min(minibatch_size, len(states))
        indices = torch.randperm(len(states), generator=generator)[:batch_size].to(states.device)
        batch_states = states[indices]
        batch_old = old_probs[indices]
        current = actor_probabilities(policy, batch_states)
        kl_loss = torch.sum(
            batch_old * (torch.log(batch_old.clamp_min(1e-12)) - torch.log(current.clamp_min(1e-12))), dim=1
        ).mean()
        reset_loss = _reset_loss(policy, selected, target)
        loss = kl_loss + reset_coefficient * reset_loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite joint loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return logs


def clone_target(target: FreshTarget) -> FreshTarget:
    return copy.deepcopy(target)
