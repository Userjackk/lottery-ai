import numpy as np

from ssq.optimize import sign_permutation_pvalue, gate_dimension


def test_clear_improvement_is_significant():
    diffs = [1] * 100
    assert sign_permutation_pvalue(diffs) < 0.01


def test_noise_is_not_significant():
    rng = np.random.default_rng(0)
    diffs = rng.choice([-1, 0, 1], size=200, p=[0.34, 0.32, 0.34])
    assert sign_permutation_pvalue(list(diffs)) > 0.05


def test_negative_effect_not_significant():
    assert sign_permutation_pvalue([-1] * 100) > 0.5


def test_gate_adopts_blue_only():
    incumbent = ([1, 1, 1, 1, 1], [0, 0, 0, 0, 0])
    candidate = ([1, 1, 1, 1, 1], [1, 1, 1, 1, 1])
    out = gate_dimension(incumbent, candidate)
    assert out["red"] is None
    assert out["blue"] is not None
    assert out["blue"]["effect"] > 0


def test_gate_rejects_negative_effect():
    incumbent = ([1, 1, 1, 1, 1], [1, 1, 1, 1, 1])
    candidate = ([0, 0, 0, 0, 0], [0, 0, 0, 0, 0])
    out = gate_dimension(incumbent, candidate)
    assert out["red"] is None and out["blue"] is None
