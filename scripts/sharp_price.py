#!/usr/bin/env python3
"""sharp_price.py — the price gate: is the price you are offered better than the sharp book's fair price? Plus the backtest that justifies it
(pre-registered in docs/prereg_nfl_20261129.md).

  python3 scripts/sharp_price.py check --price 2.10 --sharp 1.95 1.95          # your price, then the sharp book's prices for ALL outcomes, yours first
  python3 scripts/sharp_price.py backtest --soccer-dir DIR [--tennis-dir data/tennis/raw]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

THRESHOLDS = (0.0, 0.02, 0.05)


def fair_probs(odds: list[float]) -> list[float]:
    """Remove the margin with the power method: find k with sum((1/o)^k) = 1 (longshots carry more of the margin than favourites)."""
    if len(odds) < 2 or any(o <= 1 for o in odds):
        raise ValueError("need the sharp book's decimal prices for every outcome, each > 1")
    q = np.array([1 / o for o in odds])
    lo, hi = 0.2, 5.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if (q ** mid).sum() > 1 else (lo, mid)
    p = q ** ((lo + hi) / 2)
    return (p / p.sum()).tolist()


def check(price: float, sharp: list[float]) -> dict:
    """sharp[0] must be the same outcome as `price`, at the SAME line (another line is another bet)."""
    p = fair_probs(sharp)[0]
    return {"fair_prob": p, "fair_price": 1 / p, "value": price * p - 1, "passes": price * p - 1 >= 0.02, "min_price": 1.02 / p}


def _sides(df: pd.DataFrame, sharp: list[str], book: list[str], wins: list[np.ndarray], close: list[str] | None) -> pd.DataFrame:
    """Long format: one row per (match, outcome) with the sharp fair probability, the offered price, the result and the sharp closing probability."""
    need = sharp + book
    d = df.dropna(subset=[c for c in need if c in df]) if all(c in df for c in need) else df.iloc[0:0]
    if not len(d):
        return pd.DataFrame()
    mask = df.index.isin(d.index)
    d = d[(d[need] > 1).all(axis=1)]
    mask = df.index.isin(d.index)
    fair = np.array([fair_probs(list(r)) for r in d[sharp].values])
    closing = None
    if close and all(c in d for c in close):
        closing = np.array([fair_probs(list(r)) if np.all(np.isfinite(r)) and np.all(r > 1) else [np.nan] * len(close) for r in d[close].values.astype(float)])
    return pd.concat([pd.DataFrame({"date": d.date.values, "p": fair[:, i], "price": d[book[i]].values.astype(float), "won": wins[i][mask],
                                    "p_close": closing[:, i] if closing is not None else np.nan}) for i in range(len(sharp))], ignore_index=True)


def report(s: pd.DataFrame, label: str, seed: int = 11) -> None:
    mid = s.date.sort_values().iloc[len(s) // 2]
    rng = np.random.default_rng(seed)
    print(f"\n{label}  ({s.date.min():%Y-%m} -> {s.date.max():%Y-%m}, {len(s)} precios mirados)")
    everything = np.where(s.won, s.price - 1, -1.0)
    print(f"  sin filtro (todo): ROI {everything.mean():+.1%} (n={len(s)})")
    for t in THRESHOLDS:
        b = s[s.price * s.p >= 1 + t]
        if len(b) < 30:
            print(f"  t={t:.0%}: solo {len(b)} apuestas")
            continue
        ret = np.where(b.won, b.price - 1, -1.0)
        boot = ret[rng.integers(0, len(ret), (4000, len(ret)))].mean(axis=1)
        h1, h2 = ret[(b.date < mid).values], ret[(b.date >= mid).values]
        clv = (b.price * b.p_close - 1).dropna()
        longshot = b.price >= 4
        print(f"  t={t:.0%}: {len(b):5d} apuestas | ROI {ret.mean():+.1%} IC95 [{np.percentile(boot, 2.5):+.1%}, {np.percentile(boot, 97.5):+.1%}] | mitades {h1.mean():+.1%} / {h2.mean():+.1%}"
              + (f" | vs cierre sharp {clv.mean():+.1%} ({(clv > 0).mean():.0%} le ganan)" if len(clv) else "")
              + f" | cuota<4: ROI {ret[(~longshot).values].mean():+.1%} (n={(~longshot).sum()})" + (f", cuota 4+: {ret[longshot.values].mean():+.1%} (n={longshot.sum()})" if longshot.any() else ""))


def soccer(directory: Path) -> None:
    frames = []
    for f in sorted(directory.glob("*.csv")):
        d = pd.read_csv(f, encoding="latin-1")
        if "FTR" in d and "PSH" in d:
            d = d.assign(date=pd.to_datetime(d.Date, dayfirst=True, errors="coerce"))
            frames.append(d.dropna(subset=["date", "FTR"]).copy())
    df = pd.concat(frames, ignore_index=True)
    wins = [(df.FTR == k).values for k in "HDA"]
    for book, name in ((["B365H", "B365D", "B365A"], "Bet365"), (["MaxH", "MaxD", "MaxA"], "mejor precio del mercado")):
        report(_sides(df, ["PSH", "PSD", "PSA"], book, wins, ["PSCH", "PSCD", "PSCA"]), f"FÚTBOL 1X2, apostando en {name}")


def tennis(directory: Path) -> None:
    frames = [pd.read_excel(f) for f in sorted(directory.glob("*_*.xlsx"))]
    df = pd.concat(frames, ignore_index=True)
    df = df[df.Comment.astype(str).str.lower().eq("completed")].reset_index(drop=True)
    df["date"] = pd.to_datetime(df.Date, errors="coerce")
    for c in ("PSW", "PSL", "B365W", "B365L", "MaxW", "MaxL"):
        df[c] = pd.to_numeric(df.get(c), errors="coerce")
    n = len(df)
    wins = [np.ones(n, bool), np.zeros(n, bool)]
    for book, name in ((["B365W", "B365L"], "Bet365"), (["MaxW", "MaxL"], "mejor precio del mercado")):
        report(_sides(df, ["PSW", "PSL"], book, wins, None), f"TENIS ganador, apostando en {name} (foto de cierre)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--price", type=float, required=True)
    c.add_argument("--sharp", type=float, nargs="+", required=True)
    b = sub.add_parser("backtest")
    b.add_argument("--soccer-dir")
    b.add_argument("--tennis-dir")
    a = ap.parse_args()
    if a.cmd == "check":
        r = check(a.price, a.sharp)
        print(f"{'PASA' if r['passes'] else 'NO PASA'}: justo {r['fair_prob']:.1%} (cuota justa {r['fair_price']:.2f}) | tu precio {a.price:.2f} vale {r['value']:+.1%} | mínimo aceptable {r['min_price']:.2f}")
        return
    if a.soccer_dir:
        soccer(Path(a.soccer_dir))
    if a.tennis_dir:
        tennis(Path(a.tennis_dir))


if __name__ == "__main__":
    main()
