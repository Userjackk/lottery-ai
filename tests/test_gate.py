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
    incumbent = ([1] * 20, [0] * 20)
    candidate = ([1] * 20, [1] * 20)
    out = gate_dimension(incumbent, candidate)
    assert out["red"] is None
    assert out["blue"] is not None
    assert out["blue"]["effect"] > 0


def test_gate_rejects_negative_effect():
    incumbent = ([1, 1, 1, 1, 1], [1, 1, 1, 1, 1])
    candidate = ([0, 0, 0, 0, 0], [0, 0, 0, 0, 0])
    out = gate_dimension(incumbent, candidate)
    assert out["red"] is None and out["blue"] is None


def test_fuse_matches_production_combine():
    from ssq.models.ensemble import EnsembleModel
    from ssq.optimize import fuse_model_probs

    rng = np.random.default_rng(0)
    base = rng.random(33)
    xgb = rng.random(33)
    red_t = np.stack([base, xgb])
    mask = np.array([True, True])
    w = np.array([0.3, 0.7])
    got = fuse_model_probs(red_t, mask, w)
    prod, _ = EnsembleModel({"baseline": 0.3, "xgboost": 0.7},
                            {"baseline": 1.0}).combine(
        {"baseline": (base, np.ones(16)), "xgboost": (xgb, np.ones(16))})
    np.testing.assert_allclose(got, prod, atol=1e-9)


def test_gate_alpha_is_multiple_comparison_corrected():
    from ssq.optimize import GATE_ALPHA, CANDIDATES
    assert GATE_ALPHA == 0.05 / (len(CANDIDATES) * 2)


def test_gate_rejects_weak_effect_after_correction():
    base = [0] * 60
    cand = [1] * 6 + [0] * 54
    out = gate_dimension((base, base), (cand, cand))
    assert out["red"] is None
