import numpy as np
import pytest
from lambdaca import NBHD, Rule
from reservoir import probe
from fast import fast_trials
from spread import Annealed, spread


@pytest.mark.parametrize("nb", ["1d3", "1d5", "vn", "moore"])
def test_spread_matches_full_lattice(nb):
    rule, T = Rule(16, 0.6, nb, 3), 8
    N, _ = spread(rule, T, s0=3)
    g = np.zeros((41,) * rule.dim, np.uint16)
    g[(20,) * rule.dim] = 3
    for t in range(1, T + 1):
        g = rule(g)
        assert N[t] == (g != 0).sum()


def test_lambda_zero_dies_at_step_1():
    assert spread(Rule(16, 0.0, "vn", 0), 20)[1] == 1


def test_annealed_first_step_branching():
    n = [spread(Annealed(0.5, "1d3", np.random.default_rng(i)), 1)[0][1] for i in range(2000)]
    assert abs(np.mean(n) - 1.5) < 0.1  # N * lam


def test_reservoir_dead_rule_scores_zero():
    assert probe(16, 0.0, "1d3", 0)["score"] == 0


def test_reservoir_separates_inputs_near_transition():
    assert np.mean([probe(16, 0.3, "1d3", s)["score"] for s in range(3)]) > 0.1


@pytest.mark.parametrize("nb,K,lam,T", [("1d3", 16, 0.5, 60), ("1d5", 4, 0.4, 40), ("vn", 64, 0.3, 30),
                                        ("moore", 256, 0.15, 25), ("1d3", 2, 0.6, 50)])
def test_numba_kernel_matches_numpy_reference(nb, K, lam, T):
    died, N, cps, seeds, s0s = fast_trials(nb, K, lam, 25, T, ncap=3000)
    for i in range(25):
        Nn, dn = spread(Rule(K, lam, nb, int(seeds[i])), T, 3000, int(s0s[i]))
        assert dn == died[i] and (Nn[cps] == N[i]).all()


def test_numba_annealed_first_step_branching():
    died, N, cps, _, _ = fast_trials("1d3", 2, 0.5, 20000, 1, annealed=True)
    assert abs(N[:, 0].mean() - 1.5) < 0.03


def test_spread_r2_first_step():
    # 1D radius 1, lam=0.5: expected sum of squared distances after one step = 2 outer cells * 0.5 * 1 = 1.0
    _, N, cps, _, _, S = fast_trials("1d3", 0, 0.5, 20000, 1, annealed=True, r2=True)
    assert abs(S[:, 0].mean() - 1.0) < 0.05 and abs(N[:, 0].mean() - 1.5) < 0.05


def test_mover_prediction_matches_simulation():
    from mover_test import alive_sets, pure_mover
    for sd in range(25):
        for s0 in (1, 2, 3):
            rule = Rule(4, 0.4, "1d3", sd)
            assert bool(alive_sets(rule, 4, 60)[s0]) == pure_mover(rule, s0, 60)


def test_mover_closure_model_matches_monte_carlo():
    from mover_test import alive_sets, analytic
    mc = np.mean([alive_sets(Rule(16, 0.4, "1d3", sd), 16, 300)[1:].mean() for sd in range(1500)])
    assert abs(mc - analytic(16, 0.4)) < 0.1 * analytic(16, 0.4)


def test_structure_classifier_2d_runs():
    from structures import classify, run
    out = [run(4, 0.2, sd, 1, 60, nbhd="vn") for sd in range(30)]
    assert any(h is None for h in out) and any(isinstance(h, list) and classify(h) in {"fixed", "oscillator", "glider", "other"} for h in out)


def test_kernel_supports_32bit_states():
    # K far above 65535: hashed rule should behave like the annealed limit (survival within sampling error)
    d_big, *_ = fast_trials("1d3", 2**24, 0.54, 800, 128, seed=3)
    d_ann, *_ = fast_trials("1d3", 0, 0.54, 800, 128, annealed=True, seed=3)
    assert abs((d_big > 128).mean() - (d_ann > 128).mean()) < 0.08


def test_dense_run_stationary_density():
    from dense import dense_run
    offs = np.array([(0, -1), (0, 0), (0, 1)], np.int64)
    rho = dense_run(offs, 1, 512, 0.9, 300, 1)
    assert 0.6 < rho[-100:].mean() < 0.95            # mean-field fixed point of rho = lam (1-(1-rho)^3) is ~0.88
    assert dense_run(offs, 1, 512, 0.0, 50, 1)[-1] == 0.0
