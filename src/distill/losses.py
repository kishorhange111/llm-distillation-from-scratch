"""Token-level divergences between a teacher P and a student Q, over the full vocabulary.

Every function takes logits of shape (tokens, vocab) for the positions that count, and
returns the mean over those tokens. All work in log space, in float32.

- **forward KL**, KL(P ‖ Q) = Σ p log p/q. Mode-covering: the student is penalised
  wherever the teacher has mass that the student lacks. This is classic KD (Hinton et
  al. 2015). On teacher-generated text it is "supervised KD".
- **reverse KL**, KL(Q ‖ P) = Σ q log q/p. Mode-seeking: the student is penalised for
  mass where the teacher has none, and may drop some of the teacher's modes. MiniLLM (Gu
  et al. 2024) argues this suits generation, where a small model cannot cover everything.
- **generalised JSD** (Agarwal et al. 2024, GKD), with M = βP + (1 − β)Q:
  JSD(β) = β KL(P ‖ M) + (1 − β) KL(Q ‖ M). It interpolates between the two. As β → 0,
  JSD/β → forward KL; as β → 1, JSD/(1 − β) → reverse KL. It is bounded, which forward
  KL is not.
- **skew KL** (Ko et al. 2024, DistiLLM): KL(P ‖ αP + (1 − α)Q). It is forward KL made
  bounded by mixing the teacher into the student.

Which tokens are scored is a separate choice from which divergence is used. *Off-policy*
distillation scores teacher-written (or human-written) text. *On-policy* distillation
scores the student's own samples, so it trains on the states the student actually
visits (the exposure-bias argument of GKD).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _logp(logits, T=1.0):
    x = logits.to(torch.promote_types(logits.dtype, torch.float32))  # fp64 stays fp64
    return F.log_softmax(x / T, dim=-1)


def forward_kl(student, teacher, T=1.0):
    lq, lp = _logp(student, T), _logp(teacher, T)
    return (lp.exp() * (lp - lq)).sum(-1).mean()


def reverse_kl(student, teacher, T=1.0):
    lq, lp = _logp(student, T), _logp(teacher, T)
    return (lq.exp() * (lq - lp)).sum(-1).mean()


def _mix(lp, lq, beta):
    """log(β·p + (1 − β)·q), stably."""
    return torch.logsumexp(torch.stack([lp + math.log(beta), lq + math.log1p(-beta)]), 0)


def jsd(student, teacher, beta=0.5, T=1.0):
    if not 0 < beta < 1:
        raise ValueError("beta must be in (0, 1); use forward_kl / reverse_kl at the ends")
    lq, lp = _logp(student, T), _logp(teacher, T)
    lm = _mix(lp, lq, beta)
    kl_pm = (lp.exp() * (lp - lm)).sum(-1)
    kl_qm = (lq.exp() * (lq - lm)).sum(-1)
    return (beta * kl_pm + (1 - beta) * kl_qm).mean()


def skew_kl(student, teacher, alpha=0.1, T=1.0):
    lq, lp = _logp(student, T), _logp(teacher, T)
    lm = _mix(lp, lq, alpha)
    return (lp.exp() * (lp - lm)).sum(-1).mean()


def cross_entropy(student, targets):
    return F.cross_entropy(student.float(), targets)


def divergence(kind, student, teacher=None, targets=None, **kw):
    if kind == "ce":
        return cross_entropy(student, targets)
    fn = {"fkl": forward_kl, "rkl": reverse_kl, "jsd": jsd, "skl": skew_kl}[kind]
    return fn(student, teacher, **kw)
