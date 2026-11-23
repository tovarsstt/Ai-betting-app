#!/usr/bin/env python3
"""
count_dists.py — distribuciones de conteo y de exitos para pricear props, parlays y mercados de goles.

  poisson_pmf / nb_pmf(mean, k)      conteos (goles, recepciones, ponches, tiros): NB cuando hay sobredispersion (var > media)
  fit_nb_k(y, mu)                    dispersion k por maxima verosimilitud dado la media predicha de cada observacion
  binom_pmf / binom_sf               exitos en n intentos (p. ej. juegos ganados al saque, legs que pegan)
  poisson_binomial_pmf(ps)           numero de piernas que pegan cuando cada una tiene su propia p (distinto de la binomial)
  at_least_k_of_n(ps, k)             "N de M" (Shield de Stake) exacto
  prob_over(line, mean, dist, k)     P(X > linea) con medio punto de push correcto para lineas enteras
  zip_pmf(mean, pi)                  Poisson inflada en cero (tiros a puerta, tarjetas)
Todo vectorizado con numpy/scipy; sin dependencias nuevas.
"""
from __future__ import annotations
import numpy as np
from scipy import stats, optimize


def poisson_pmf(mean: float, kmax: int = 80) -> np.ndarray:
    return stats.poisson.pmf(np.arange(kmax + 1), max(mean, 1e-9))


def nb_pmf(mean: float, k: float, kmax: int = 200) -> np.ndarray:
    """Binomial negativa con media `mean` y parametro de dispersion k (var = mean + mean^2/k). k -> inf => Poisson."""
    if k > 1e6:
        return poisson_pmf(mean, kmax)
    p = k / (k + mean)
    return stats.nbinom.pmf(np.arange(kmax + 1), k, p)


def zip_pmf(mean: float, pi: float, kmax: int = 80) -> np.ndarray:
    """Poisson inflada en cero: con prob pi es 0 seguro; si no, Poisson(lam) con lam tal que la media total sea `mean`."""
    lam = mean / max(1 - pi, 1e-9)
    p = (1 - pi) * stats.poisson.pmf(np.arange(kmax + 1), lam)
    p[0] += pi
    return p


def binom_pmf(n: int, p: float) -> np.ndarray:
    return stats.binom.pmf(np.arange(n + 1), n, p)


def binom_sf(n: int, p: float, k: int) -> float:
    """P(X >= k)"""
    return float(stats.binom.sf(k - 1, n, p))


def poisson_binomial_pmf(ps) -> np.ndarray:
    """pmf del numero de exitos con probabilidades distintas (convolucion exacta)."""
    pmf = np.array([1.0])
    for p in ps:
        pmf = np.convolve(pmf, [1 - p, p])
    return pmf


def at_least_k_of_n(ps, k: int) -> float:
    return float(poisson_binomial_pmf(ps)[k:].sum())


def prob_over(line: float, pmf: np.ndarray) -> dict:
    """P(X > line), P(X < line), P(push) para una pmf entera."""
    ks = np.arange(len(pmf))
    over = float(pmf[ks > line].sum()); push = float(pmf[ks == line].sum()) if float(line).is_integer() else 0.0
    return {"over": over, "under": float(1 - over - push), "push": push}


def fit_nb_k(y: np.ndarray, mu: np.ndarray) -> float:
    """MLE de la dispersion k dada la media predicha por observacion. Devuelve 1e9 (Poisson) si no hay sobredispersion."""
    y, mu = np.asarray(y, float), np.maximum(np.asarray(mu, float), 1e-6)

    def nll(logk):
        k = np.exp(logk)
        return -np.sum(stats.nbinom.logpmf(y, k, k / (k + mu)))
    r = optimize.minimize_scalar(nll, bounds=(-3, 12), method="bounded")
    k = float(np.exp(r.x))
    return k if k < 5e4 else 1e9


def dispersion_index(y, mu) -> float:
    """var/media de los residuos (>1 = sobredispersion). Con media predicha por observacion: mean((y-mu)^2 - mu)/mean(mu^2)."""
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    return float(np.mean((y - mu) ** 2 - mu) / np.mean(mu ** 2))
