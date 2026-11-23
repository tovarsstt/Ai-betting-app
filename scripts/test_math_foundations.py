"""Propiedades matematicas de los bloques que usa toda la app (si una falla, algo se rompio de verdad)."""
import itertools, sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import count_dists as C
import devig_lab as D


@pytest.mark.parametrize("name", ["proporcional", "aditivo", "potencia", "odds-ratio", "Shin"])
def test_devig_methods_sum_to_one_and_keep_order(name):
    O = np.array([[1.80, 3.60, 4.60], [1.25, 6.0, 12.0], [2.9, 3.1, 2.5]])
    P = D.METHODS[name](1 / O)
    assert np.allclose(P.sum(1), 1.0, atol=1e-9)
    for o, p in zip(O, P):
        assert list(np.argsort(p)) == list(np.argsort(-o))              # menor cuota = mayor probabilidad
    assert np.all((P > 0) & (P < 1))


def test_power_devig_cuts_longshots_more_than_proportional():
    q = np.array([[1 / 1.30, 1 / 3.8, 1 / 9.0]])
    pp, pw = D.prop(q)[0], D.power(q)[0]
    assert pw[2] < pp[2] and pw[0] > pp[0]                               # el margen pesa mas en el longshot


def test_poisson_binomial_matches_bruteforce():
    ps = [0.3, 0.55, 0.8, 0.45]
    pmf = C.poisson_binomial_pmf(ps)
    brute = np.zeros(len(ps) + 1)
    for bits in itertools.product([0, 1], repeat=len(ps)):
        brute[sum(bits)] += np.prod([p if b else 1 - p for p, b in zip(ps, bits)])
    assert np.allclose(pmf, brute, atol=1e-12)


def test_negbin_moments_and_poisson_limit():
    mean, k = 3.2, 5.0
    pm = C.nb_pmf(mean, k, kmax=400); ks = np.arange(len(pm))
    m = float((ks * pm).sum()); v = float(((ks - m) ** 2 * pm).sum())
    assert abs(m - mean) < 1e-3 and abs(v - (mean + mean ** 2 / k)) < 5e-3
    assert np.allclose(C.nb_pmf(mean, 1e9, 60), C.poisson_pmf(mean, 60), atol=1e-6)


def test_zip_mean_preserved():
    pm = C.zip_pmf(1.4, 0.2, 100); assert abs((np.arange(len(pm)) * pm).sum() - 1.4) < 1e-6 and abs(pm.sum() - 1) < 1e-9


def test_dixon_coles_matrix_normalised_and_rho_moves_lowscores_only():
    sm = pytest.importorskip("soccer_markets")
    a, b = sm.score_matrix(1.5, 1.1, rho=0.0), sm.score_matrix(1.5, 1.1, rho=-0.1)
    assert abs(np.sum(a) - 1) < 1e-6 and abs(np.sum(b) - 1) < 1e-6
    assert b[0][0] > a[0][0] and b[1][1] > a[1][1] and b[1][0] < a[1][0] and b[0][1] < a[0][1]       # rho<0: mas 0-0/1-1, menos 1-0/0-1
    assert abs(b[3][2] - a[3][2]) < 5e-4                                                             # el resto casi no cambia


def test_kelly_closed_form_and_growth_is_concave():
    import portfolio_check as pc
    rng = np.random.default_rng(2)
    w = rng.random((300000, 1)) < 0.52
    k = pc.kelly_stakes(w, [2.1], frac=1.0, cap_total=1.0)["kelly_completo_frac"][0]
    assert abs(k - (0.52 * 2.1 - 1) / (2.1 - 1)) < 0.01
    X = (w * 2.1 - 1.0)[:, 0]
    g = lambda f: float(np.mean(np.log(1 + f * X)))
    assert g(k) > g(k * 0.5) and g(k) > g(k * 2.0)                       # el maximo esta en Kelly; apostar el doble reduce el crecimiento


def test_platt_is_monotone_and_fixes_calibration_direction():
    import line_model_service as lm
    V = lm._nfl_v2()
    ps = np.linspace(0.05, 0.95, 19)
    lg = np.log(ps / (1 - ps))
    out = 1 / (1 + np.exp(-(V["platt"]["a"] * lg + V["platt"]["b"])))
    assert np.all(np.diff(out) > 0) and abs(out[9] - 0.5) < 0.05


def test_raking_hits_all_three_marginals():
    import tennis_ticket as tt
    ms = tt.match_sim("Elina Svitolina", "Ann Li", 0.70)
    if ms is None:
        pytest.skip("sin datos de saque")
    r, off, base = ms; w = base["_tilt_w"]
    win = np.asarray(r["winner"]); assert abs(float(np.sum(w * (win == 0))) - 0.70) < 0.01
    tot = np.round(np.asarray(r["total"]) + off).astype(int)
    for L in (19, 22, 25):
        assert abs(float(np.sum(w * (tot > L))) - float(np.mean(tot > L))) < 0.01          # el total del simulador se conserva


def test_brier_decomposition_identity():
    rng = np.random.default_rng(5); p = rng.random(5000); y = (rng.random(5000) < p).astype(float)
    bins = np.minimum((p * 10).astype(int), 9); bs = np.mean((p - y) ** 2)
    rel = res = 0.0; ybar = y.mean()
    for b in range(10):
        m = bins == b
        if m.sum():
            rel += m.mean() * (p[m].mean() - y[m].mean()) ** 2; res += m.mean() * (y[m].mean() - ybar) ** 2
    unc = ybar * (1 - ybar)
    assert abs(bs - (rel - res + unc)) < 0.01                             # Brier = fiabilidad - resolucion + incertidumbre (bins finitos => ~)
