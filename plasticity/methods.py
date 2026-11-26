"""Plasticity interventions for PPO.

vanilla   : no intervention
l2_init   : L2 penalty pulling all weights toward their initial values (Kumar et al., 2023)
redo      : reset low-utility actor neurons, zero their outgoing weights (Sokar et al., 2023)
joint_kl  : Eq. 2, pull low-utility actor neurons toward fresh weights while penalizing KL to the old policy
reset_kl  : Eq. 3, hard reset, then recover the old policy via KL while keeping the reset weights
            at least a margin away from their old values
shrink_kl : reset_kl + offline shrink of all weights toward their initialization, applied to the actor
            (KL recovery) and to the critic (value recovery)
reset_kl_l2   : reset_kl + l2_init
reset_kl_temp : reset_kl, but recover a softened old policy (logits / TEMP) to undo overconfidence
soften        : ablation of reset_kl_temp without the reset (only distill toward the softened policy);
                soften_t1.5 / soften_t4 use other temperatures
ent_05/ent_10 : vanilla PPO with a larger entropy bonus (0.05 / 0.1 instead of 0.01)
head_scale    : divide the action head's weights and bias by TEMP, i.e. exactly softmax(logits / TEMP), no distillation
p3o           : Plastic PPO (Zhou et al., 2025): cyclic reset of input weights, frozen reset neurons,
                alpha-weighted forward+reverse KL distillation until the loss drops below tau
"""
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical, kl_divergence

RESET_FRAC = 0.1  # fraction of lowest-utility neurons reset in each hidden layer
DORMANT_TAU = 0.1  # ReDo threshold, used only for logging the dormant fraction
KL_STEPS, KL_LR, KL_BATCH = 200, 1e-3, 256
JOINT_LAMBDA = 0.1  # Eq. 2 reset coefficient
SEP_BETA, SEP_RHO = 1.0, 0.5  # Eq. 3: margin m = SEP_RHO * initial squared distance
SHRINK_LAMBDA = 0.1  # shrink_kl: coefficient on mean squared distance to the initial weights
L2_COEF = 1e-3
TEMP = 2.0  # reset_kl_temp / soften: temperature applied to the old policy's logits
P3O_RATE, P3O_ALPHA, P3O_TAU, P3O_MAX_STEPS = 0.1, 0.4, 0.01, 1000  # alpha, tau from Zhou et al. Table 2


def actor_layers(policy):
    return [m for m in policy.mlp_extractor.policy_net if isinstance(m, nn.Linear)] + [policy.action_net]


def critic_layers(policy):
    return [m for m in policy.mlp_extractor.value_net if isinstance(m, nn.Linear)] + [policy.value_net]


def params(layers):
    return [p for layer in layers for p in layer.parameters()]


def utilities(layers, obs):
    """ReDo score per hidden neuron: mean |activation| normalized by the layer average."""
    scores, h = [], obs
    with torch.no_grad():
        for layer in layers[:-1]:
            h = torch.relu(layer(h))
            s = h.abs().mean(0)
            scores.append(s / (s.mean() + 1e-8))
    return scores


def dormant_fraction(policy, obs):
    s = torch.cat(utilities(actor_layers(policy), obs))
    return (s <= DORMANT_TAU).float().mean().item()


def select(layers, obs):
    return [s.argsort()[: int(RESET_FRAC * len(s))] for s in utilities(layers, obs)]


def reset_params(layers, idx):
    """Selected incoming weights and biases as one flat vector."""
    return torch.cat([torch.cat([layers[l].weight[i].flatten(), layers[l].bias[i]]) for l, i in enumerate(idx)])


def fresh_params(layers, idx):
    out = []
    for layer, i in zip(layers, idx):
        w = torch.empty_like(layer.weight)
        nn.init.orthogonal_(w, gain=np.sqrt(2))  # SB3's hidden-layer initialization
        out.append(torch.cat([w[i].flatten(), torch.zeros(len(i))]))
    return torch.cat(out)


def hard_reset(layers, idx, fresh):
    k = 0
    with torch.no_grad():
        for l, i in enumerate(idx):
            layer, n_in = layers[l], layers[l].weight.shape[1]
            layer.weight[i] = fresh[k : k + len(i) * n_in].view(len(i), n_in)
            layer.bias[i] = 0.0
            layers[l + 1].weight[:, i] = 0.0
            k += len(i) * (n_in + 1)


def distill(param_list, obs, loss_fn, steps=KL_STEPS, tol=None, frozen=()):
    """Minimize loss_fn(batch indices) with Adam over param_list on minibatches of obs.
    Stops early once the loss is below tol; rows listed in frozen as (layer, idx) get no updates."""
    opt = torch.optim.Adam(param_list, lr=KL_LR)
    for _ in range(steps):
        loss = loss_fn(torch.randint(len(obs), (KL_BATCH,)))
        if tol is not None and loss.item() < tol:
            break
        opt.zero_grad()
        loss.backward()
        for layer, i in frozen:
            layer.weight.grad[i] = 0.0
            layer.bias.grad[i] = 0.0
        opt.step()


def policy_kl(policy, obs, old_logits, b):
    return kl_divergence(Categorical(logits=old_logits[b]), policy.get_distribution(obs[b]).distribution).mean()


def old_logits_of(policy, obs):
    with torch.no_grad():
        return policy.get_distribution(obs).distribution.logits


def separation(layers, idx, fresh):
    """Eq. 3 hinge: keep reset weights at least a margin (squared distance) away from their old values."""
    old = reset_params(layers, idx).detach()
    margin = SEP_RHO * ((fresh - old) ** 2).mean()
    return lambda: SEP_BETA * torch.relu(margin - ((reset_params(layers, idx) - old) ** 2).mean())


def shrink(param_list, init):
    """Mean squared distance of all parameters to their initial values."""
    n = sum(p.numel() for p in param_list)
    return sum(((p - p0) ** 2).sum() for p, p0 in zip(param_list, init)) / n


def redo(policy, obs):
    layers = actor_layers(policy)
    idx = select(layers, obs)
    hard_reset(layers, idx, fresh_params(layers, idx))


def joint_kl(policy, obs):
    layers = actor_layers(policy)
    idx = select(layers, obs)
    target, old_logits = fresh_params(layers, idx), old_logits_of(policy, obs)
    penalty = lambda: JOINT_LAMBDA * ((reset_params(layers, idx) - target) ** 2).mean()
    distill(params(layers), obs, lambda b: policy_kl(policy, obs, old_logits, b) + penalty())


def reset_kl(policy, obs, temp=1.0):
    layers = actor_layers(policy)
    idx = select(layers, obs)
    fresh, old_logits = fresh_params(layers, idx), old_logits_of(policy, obs) / temp  # teacher = pre-reset policy
    hinge = separation(layers, idx, fresh)
    hard_reset(layers, idx, fresh)
    distill(params(layers), obs, lambda b: policy_kl(policy, obs, old_logits, b) + hinge())


def soften(policy, obs, temp=TEMP):
    layers = actor_layers(policy)
    old_logits = old_logits_of(policy, obs) / temp
    distill(params(layers), obs, lambda b: policy_kl(policy, obs, old_logits, b))


def head_scale(policy, obs, temp=TEMP):
    with torch.no_grad():
        policy.action_net.weight /= temp
        policy.action_net.bias /= temp


def p3o(policy, obs):
    layers = actor_layers(policy)
    old = Categorical(logits=old_logits_of(policy, obs))
    k = getattr(policy, "p3o_cycle", 0)
    idx = []
    for layer in layers[:-1]:
        m = int(P3O_RATE * layer.out_features)
        idx.append(torch.arange(k * m, (k + 1) * m))
    policy.p3o_cycle = k + 1 if (k + 2) * m <= layers[0].out_features else 0
    fresh = fresh_params(layers, idx)
    with torch.no_grad():  # reinitialize input weights only; outgoing weights are kept
        n = 0
        for l, i in enumerate(idx):
            n_in = layers[l].weight.shape[1]
            layers[l].weight[i] = fresh[n : n + len(i) * n_in].view(len(i), n_in)
            layers[l].bias[i] = 0.0
            n += len(i) * (n_in + 1)

    def dkl(b):
        new, teacher = policy.get_distribution(obs[b]).distribution, Categorical(logits=old.logits[b])
        return (P3O_ALPHA * kl_divergence(teacher, new) + (1 - P3O_ALPHA) * kl_divergence(new, teacher)).mean()

    distill(params(layers), obs, dkl, steps=P3O_MAX_STEPS, tol=P3O_TAU, frozen=list(zip(layers, idx)))


def policy_stats(policy, obs):
    """Entropy, max action probability and logit range (max - min logit), averaged over states."""
    with torch.no_grad():
        d = policy.get_distribution(obs).distribution
        return d.entropy().mean().item(), d.probs.max(1).values.mean().item(), \
            (d.logits.max(1).values - d.logits.min(1).values).mean().item()


def shrink_kl(policy, obs):
    # actor: reset_kl plus shrink toward initialization
    layers = actor_layers(policy)
    idx = select(layers, obs)
    fresh, old_logits = fresh_params(layers, idx), old_logits_of(policy, obs)
    hinge, p, p0 = separation(layers, idx, fresh), params(layers), policy.init_actor
    hard_reset(layers, idx, fresh)
    distill(p, obs, lambda b: policy_kl(policy, obs, old_logits, b) + hinge() + SHRINK_LAMBDA * shrink(p, p0))
    # critic: same reset, recovered by matching old values (MSE normalized by value variance)
    layers = critic_layers(policy)
    idx = select(layers, obs)
    fresh = fresh_params(layers, idx)
    with torch.no_grad():
        old_v = policy.predict_values(obs)
    hinge, p, p0, var = separation(layers, idx, fresh), params(layers), policy.init_critic, old_v.var() + 1e-8
    hard_reset(layers, idx, fresh)
    mse = lambda b: ((policy.predict_values(obs[b]) - old_v[b]) ** 2).mean() / var
    distill(p, obs, lambda b: mse(b) + hinge() + SHRINK_LAMBDA * shrink(p, p0))


def add_l2_init(policy):
    """Adds the gradient of (L2_COEF / 2) * ||theta - theta_init||^2 to every parameter."""
    for p in policy.parameters():
        p0 = p.detach().clone()
        p.register_hook(lambda g, p=p, p0=p0: g + L2_COEF * (p.detach() - p0))


def store_init(policy):
    policy.init_actor = [p.detach().clone() for p in params(actor_layers(policy))]
    policy.init_critic = [p.detach().clone() for p in params(critic_layers(policy))]


SETUP = {"l2_init": add_l2_init, "shrink_kl": store_init, "reset_kl_l2": add_l2_init}
INTERVENTIONS = {"redo": redo, "joint_kl": joint_kl, "reset_kl": reset_kl, "shrink_kl": shrink_kl,
                 "reset_kl_l2": reset_kl, "reset_kl_temp": lambda policy, obs: reset_kl(policy, obs, TEMP),
                 "soften": soften, "soften_t1.5": lambda p, o: soften(p, o, 1.5),
                 "soften_t4": lambda p, o: soften(p, o, 4.0), "p3o": p3o, "head_scale": head_scale,
                 # control ablations
                 "head_scale_offset": head_scale, "head_scale_keep_adam": head_scale, "adam_reset": lambda p, o: None,
                 "head_scale_quarter": head_scale}
OFFSET = {"head_scale_offset", "head_scale_quarter"}  # first intervention at K/2, so interventions never land on a task switch
KEEP_ADAM = {"head_scale_keep_adam"}  # all other interventions clear the Adam state afterwards
PER_PHASE = {"head_scale_quarter": 4}  # interventions per task (default 2)
PPO_KWARGS = {"ent_05": dict(ent_coef=0.05), "ent_10": dict(ent_coef=0.1)}
METHODS = ["vanilla", "l2_init", "redo", "joint_kl", "reset_kl", "shrink_kl", "reset_kl_l2", "reset_kl_temp", "soften",
           "soften_t1.5", "soften_t4", "ent_05", "ent_10", "p3o", "head_scale",
           "head_scale_offset", "head_scale_keep_adam", "adam_reset", "head_scale_quarter"]
