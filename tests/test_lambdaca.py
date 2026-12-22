import numpy as np
import pytest
from lambdaca import NBHD, Rule, one_run, rule_stats, simulate


@pytest.mark.parametrize("nb", NBHD)
def test_quiescent_state_is_stable(nb):
    r = Rule(16, 0.5, nb, 1)
    assert not r(np.zeros((20,) * r.dim, np.uint16)).any()


def test_measured_lambda_matches_target():
    r = Rule(64, 0.3, "1d3", 0)
    lam, _ = rule_stats(r, np.random.default_rng(0))
    assert abs(lam - 0.3) < 0.01


def test_max_entropy_at_lam_rel_1():
    # lam = 1-1/K is the uniform-random table: output entropy ~ log K
    r = Rule(16, 1 - 1 / 16, "vn", 0)
    assert rule_stats(r, np.random.default_rng(0))[1] > 0.99


def test_seed_determinism():
    g = np.random.default_rng(0).integers(0, 8, (30, 30)).astype(np.uint16)
    a, b, c = Rule(8, .5, "moore", 3)(g), Rule(8, .5, "moore", 3)(g), Rule(8, .5, "moore", 4)(g)
    assert (a == b).all() and (a != c).any()


def test_cycle_detection_on_known_rule():
    class Shift:
        K = 2
        def __call__(self, g): return np.roll(g, 1)
    _, _, info = simulate(Shift(), (8,), 100, np.random.default_rng(0))
    assert info["cycled"] and info["transient"] == 0 and 8 % info["period"] == 0


def test_lambda_zero_dies():
    r = one_run(16, 0.0, "vn", "uniform", 0, 0, 16, 50)
    assert r["activity"] == 0 and r["cls"] == "fixed"


def test_disordered_rule_spreads_damage():
    assert one_run(16, 1.0, "1d3", "uniform", 0, 0, 64, 50)["damage"] > 0.1


@pytest.mark.parametrize("nb", NBHD)
@pytest.mark.parametrize("K", [2, 4096])
def test_all_configs_run(nb, K):
    r = one_run(K, 0.5, nb, "skew", 0, 0, 16, 20)
    assert 0 <= r["MI_space"] <= 1.01 and r["cls"] in {"fixed", "periodic", "chaotic", "complex"}
