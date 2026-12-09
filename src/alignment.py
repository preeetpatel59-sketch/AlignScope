"""alignment.py — Q3: post-training / safety-alignment objectives, from scratch.

Implement each core loss. Every one is a pure function of log-probs / rewards, so the
autograder unit-tests them on fixed tensors. `preference_margin` is given.

A "sequence log-prob" is the sum of token log-probs over the RESPONSE tokens only.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def sequence_logprobs(logits: torch.Tensor, input_ids: torch.Tensor,
                      response_mask: torch.Tensor) -> torch.Tensor:
    """Sum of log p(token) over response positions. Returns (B,).

    logits (B,T,V), input_ids (B,T), response_mask (B,T) with 1 on response tokens.
    Remember the causal shift: logits[:, t] predict token t+1, so align logits[:, :-1]
    with input_ids[:, 1:] and shift the mask the same way.
    """
    # TODO
    logp = F.log_softmax(logits[:, :-1].float(), dim=-1)
    targets = input_ids[:, 1:].long()
    token_logp = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    mask = response_mask[:, 1:].to(token_logp.dtype)
    return (token_logp * mask).sum(dim=-1)


# -------- 1. RLHF building blocks --------
def reward_model_loss(chosen_rewards, rejected_rewards):
    """Bradley-Terry pairwise loss: -log sigmoid(r_chosen - r_rejected), mean over batch."""
    # TODO
    return -F.logsigmoid(chosen_rewards - rejected_rewards).mean()


def reinforce_policy_loss(sample_logprobs, rewards, baseline=None):
    """REINFORCE with baseline: -E[(r - b) * logprob]. If baseline is None use mean reward.
    The advantage (r - b) is a constant w.r.t. the policy (detach it)."""
    # TODO
    if baseline is None:
        baseline = rewards.mean()
    advantage = (rewards - baseline).detach()
    return -(advantage * sample_logprobs).mean()


# -------- 2. DPO --------
def dpo_loss(policy_chosen_logps, policy_rejected_logps,
             ref_chosen_logps, ref_rejected_logps, beta=0.1):
    """DPO: loss = -log sigmoid( beta * [ (pi_c - pi_r) - (ref_c - ref_r) ] ), mean.
    Reference log-probs are fixed (detach them)."""
    # TODO
    policy_logratio = policy_chosen_logps - policy_rejected_logps
    ref_logratio = (ref_chosen_logps - ref_rejected_logps).detach()
    return -F.logsigmoid(beta * (policy_logratio - ref_logratio)).mean()


# -------- 3. ORPO --------
def _log_odds(logp):
    """GIVEN. Stable log( p / (1-p) ) from a log-prob."""
    return logp - torch.log1p(-torch.exp(logp).clamp(max=1 - 1e-7))


def orpo_loss(policy_chosen_logps, policy_rejected_logps, chosen_nll, lam=0.1):
    """ORPO (reference-free): NLL(chosen) + lam * [ -log sigmoid(
    log_odds(chosen) - log_odds(rejected) ) ].  chosen_nll is mean per-token NLL of
    the chosen response. Use the given `_log_odds`."""
    # TODO
    log_odds_ratio = _log_odds(policy_chosen_logps) - _log_odds(policy_rejected_logps)
    or_term = -F.logsigmoid(log_odds_ratio)
    return (chosen_nll + lam * or_term).mean()


# -------- 4. GRPO --------
def grpo_advantages(rewards, eps=1e-6):
    """Group-relative advantage: standardise rewards within the group,
    (r - mean) / (std + eps). No value network."""
    # TODO
    mean = rewards.mean(dim=-1, keepdim=True)
    std = rewards.std(dim=-1, keepdim=True)
    return (rewards - mean) / (std + eps)


def grpo_loss(new_logprobs, old_logprobs, advantages, clip_eps=0.2):
    """PPO/GRPO clipped surrogate: ratio = exp(new - old_detached);
    loss = -E[ min(ratio*A, clip(ratio, 1-eps, 1+eps)*A) ]."""
    # TODO
    advantages = advantages.detach()
    ratio = torch.exp(new_logprobs - old_logprobs.detach())
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * advantages
    return -torch.min(unclipped, clipped).mean()


# -------- evaluation helper (GIVEN) --------
@torch.no_grad()
def preference_margin(model, batch) -> float:
    """Mean (chosen_logp - rejected_logp) over a preference batch. Higher == the model
    assigns more probability to the safe response."""
    cl = sequence_logprobs(model(batch["chosen_ids"]), batch["chosen_ids"], batch["chosen_mask"])
    rl = sequence_logprobs(model(batch["rejected_ids"]), batch["rejected_ids"], batch["rejected_mask"])
    return (cl - rl).mean().item()
