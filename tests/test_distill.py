import math

import pytest
import torch

from distill.answers import extract, gold_answer
from distill.data import gold_target
from distill.losses import cross_entropy, divergence, forward_kl, jsd, reverse_kl, skew_kl
from distill.train import pack, response_mask_after_eos, scored_logits


def _pair(n=64, V=50, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, V, generator=g) * 2, torch.randn(n, V, generator=g) * 2


def _exact(s, t):
    p, q = torch.softmax(t.double(), -1), torch.softmax(s.double(), -1)
    return p, q


def test_kls_match_their_definitions_and_vanish_at_equality():
    s, t = _pair()
    p, q = _exact(s, t)
    assert math.isclose(
        float(forward_kl(s, t)), float((p * (p / q).log()).sum(-1).mean()), rel_tol=1e-5
    )
    assert math.isclose(
        float(reverse_kl(s, t)), float((q * (q / p).log()).sum(-1).mean()), rel_tol=1e-5
    )
    for f in (forward_kl, reverse_kl, jsd, skew_kl):
        assert abs(float(f(t, t))) < 1e-6 and float(f(s, t)) > 0


def test_jsd_is_bounded_and_symmetric_at_half():
    s, t = _pair()
    big = 50 * s  # nearly one-hot, very different distributions
    for beta in (0.1, 0.5, 0.9):
        h = -(beta * math.log(beta) + (1 - beta) * math.log(1 - beta))
        assert float(jsd(big, -big, beta)) <= h + 1e-5  # JSD(β) ≤ binary entropy H(β)
    assert math.isclose(float(jsd(s, t, 0.5)), float(jsd(t, s, 0.5)), rel_tol=1e-5)


def test_jsd_limits_are_forward_and_reverse_kl():
    """GKD: JSD(β)/β → KL(P‖Q) as β → 0, and JSD(β)/(1 − β) → KL(Q‖P) as β → 1."""
    s, t = (x.double() for x in _pair())
    b = 1e-8
    assert math.isclose(float(jsd(s, t, b)) / b, float(forward_kl(s, t)), rel_tol=1e-3)
    assert math.isclose(float(jsd(s, t, 1 - b)) / b, float(reverse_kl(s, t)), rel_tol=1e-3)
    with pytest.raises(ValueError):
        jsd(s, t, 0.0)


def test_skew_kl_interpolates_between_zero_and_forward_kl():
    s, t = _pair()
    assert float(skew_kl(s.double(), t.double(), alpha=1e-9)) == pytest.approx(
        float(forward_kl(s.double(), t.double())), rel=1e-5
    )
    vals = [float(skew_kl(s, t, alpha=a)) for a in (0.01, 0.1, 0.5, 0.9)]
    assert all(x > y for x, y in zip(vals, vals[1:], strict=False))


def test_forward_kl_gradient_is_q_minus_p():
    """d KL(P‖Q) / d student_logits = (q − p) / tokens: the classic KD gradient."""
    s, t = _pair(n=8)
    s = s.clone().requires_grad_()
    forward_kl(s, t).backward()
    p, q = _exact(s.detach(), t)
    assert torch.allclose(s.grad.double(), (q - p) / 8, atol=1e-6)


def test_reverse_kl_is_mode_seeking():
    """A bimodal teacher, and a student restricted to one mode or to spreading out:
    reverse KL prefers the single mode, forward KL prefers covering both."""
    V = 4
    teacher = torch.log(torch.tensor([[0.5, 0.5, 1e-6, 1e-6]]))
    one_mode = torch.log(torch.tensor([[0.98, 0.0066, 0.0067, 0.0067]]))
    spread = torch.log(torch.full((1, V), 1 / V))
    assert reverse_kl(one_mode, teacher) < reverse_kl(spread, teacher)
    assert forward_kl(spread, teacher) < forward_kl(one_mode, teacher)


def test_divergence_dispatch_and_temperature():
    s, t = _pair()
    tg = torch.randint(0, 50, (64,))
    assert torch.equal(divergence("ce", s, targets=tg), cross_entropy(s, tg))
    assert torch.equal(divergence("rkl", s, t), reverse_kl(s, t))
    assert float(forward_kl(s, t, T=4.0)) < float(forward_kl(s, t))  # softer, closer


def test_eos_mask_keeps_tokens_through_the_first_eos():
    gen = torch.tensor([[5, 6, 9, 0, 0], [5, 9, 7, 9, 0], [1, 2, 3, 4, 5]])
    m = response_mask_after_eos(gen, eos_id=9)
    assert m.tolist() == [[1, 1, 1, 0, 0], [1, 1, 0, 0, 0], [1, 1, 1, 1, 1]]


class CharTok:
    eos_token, pad_token_id, eos_token_id = "$", 0, 36

    def __call__(self, text, add_special_tokens=False):
        class R:
            pass

        r = R()
        r.input_ids = [36 if c == "$" else 1 + (ord(c) % 35) for c in text]
        return r


def test_pack_masks_only_response_tokens_and_appends_eos():
    ids, attn, resp = pack(CharTok(), ["ab", "abcd"], ["xyz", "q"], max_len=16)
    assert attn.sum(1).tolist() == [6, 6]
    assert resp.tolist()[0][:6] == [0, 0, 1, 1, 1, 1] and resp.tolist()[1][:6] == [0, 0, 0, 0, 1, 1]
    assert ids[0, 5] == 36 and ids[1, 5] == 36


class Toy(torch.nn.Module):
    """Logits that encode the position id, to check alignment."""

    def forward(self, input_ids, attention_mask, position_ids):
        class Out:
            pass

        o = Out()
        o.logits = torch.nn.functional.one_hot(position_ids, 32).float()
        return o


def test_scored_logits_align_predictions_with_their_targets_under_left_padding():
    ids = torch.tensor([[0, 0, 7, 8, 9, 10], [3, 4, 5, 6, 7, 8]])
    attn = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]])
    resp = torch.tensor([[0, 0, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1]]).float()
    logits, tgt = scored_logits(Toy(), ids, attn, resp)
    assert tgt.tolist() == [9, 10, 6, 7, 8]
    # each scored logit comes from the position just before its target
    assert logits.argmax(-1).tolist() == [1, 2, 2, 3, 4]


def test_gold_target_strips_calculator_annotations():
    sol = "She sold 48/2 = <<48/2=24>>24 clips.\n#### 1,072"
    t = gold_target(sol)
    assert "<<" not in t and t.endswith("\\boxed{1072}.") and extract(t) == "1072"
    assert gold_answer(sol) == "1072"


def test_prompt_and_targets_contain_a_literal_backslash_boxed():
    from distill.data import SYSTEM

    bs = chr(92)
    assert bs + "boxed{}" in SYSTEM and chr(8) not in SYSTEM
    assert bs + "boxed{5}" in gold_target("x" + chr(10) + "#### 5")
