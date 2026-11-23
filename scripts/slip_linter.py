#!/usr/bin/env python3
"""
slip_linter.py — pre-bet gate that scores a PROPOSED ticket against the user's
OWN settled record before any money goes down.

Why: heuristic rule 11 ("2-3 legs, never 5+") is the user's proven edge, but prose
isn't enforced — the linter turns it into a deterministic gate. WIN-PROB FIRST is
the directive (winning money is the focus): the high-prob chalk anchor (<1.50) is
KEPT as the leg that carries a ticket, while the 1.50-1.90 soft favourite (a
favourite, NOT a lock — and a /predict LEAN grade counts too) is flagged and capped
at one per ticket — that band is where parlays die. The ROI
thresholds are NOT invented: they're computed live from data/slips_raw.txt via
analyze_slips, so the gate adapts as fresh history is pasted. A shape the user
actually loses money in gets REJECTED with its real ROI as the reason.

Verdicts:
  ACCEPT  — every leg in a profitable band, ticket shape is a profitable shape.
  TRIM    — fixable: specific legs/legs-over-cap to cut, then it ACCEPTs.
  REJECT  — the ticket's own shape loses money in the record and can't be trimmed.

CLI:  echo '{"legs":[{"decimal":3.2,"selection":"X"},...]}' | python3 scripts/slip_linter.py --json
Pure functions, immutable outputs, no API calls. Never fabricates a number.
"""
from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from analyze_slips import parse, dedupe, odds_band  # reuse the single source of truth

MAX_LEGS = 4          # hard cap (rule 11); 2-3 is the target
TARGET_LEGS = (2, 3)
COMBINED_MIN = 1.8    # lowered: a safe all-chalk combo pays thin but WINS — that's the focus
COMBINED_MAX = 8.0
SOFT_FAV_BAND = "soft favorite (1.50-1.90)"  # favourite but NOT a lock — the trap zone
MAX_SOFT_FAV = 1      # win-prob-first: at most one soft favourite per ticket
MIN_BAND_SAMPLE = 5   # min singles before a band's per-leg ROI is trusted as a cut signal

# ── Rule 3: JUICE FILTER — reject a ticket whose cumulative vig exceeds 15%.
# This lived as prose in global_heuristics.md with NOTHING enforcing it (audited
# 2026-08-19). Vig needs BOTH sides of a market, and a leg only carries the side
# you're taking, so callers must pass `opposite_decimal` for it to be measurable.
# When they don't we report it as UNMEASURED rather than assuming a house number —
# a fabricated vig is worse than a missing one.
MAX_CUMULATIVE_VIG = 0.15

# ── Coverage gate: markets NO engine models — "no data, no bet" (rule 13).
# Jul 16 2026 audit: -94 of a -71.10 day came entirely from esports/volleyball
# slips no model would ever price. Detection is from the leg's own text (or an
# explicit "sport" field when the caller knows it): keyword markers, plus
# Stake's esports convention of a human nickname in parens ("Pacers (Mick)") —
# letters only, so numeric handicaps like "(0.5)" / "(-5.5)" never match.
# Jul 17: volleyball (FIVB fitted model), LMB (statsapi run rates) and cricket
# (ICC ratings + win-prob MLE-fitted on 900+ real T20Is via the cricsheet-derived
# results mirror) earned their way OUT of the gate. Esports sims and summer
# league stay: no data feed / no stable signal.
UNMODELLED_MARKERS = ("esport", "esoccer", "ebasket", "efootball", "virtual",
                      "summer league", "kabaddi")
COVERED_SPORTS = {"tennis", "soccer", "wnba", "nba", "nfl", "mlb", "nhl", "ufc",
                  "volleyball", "lmb", "cricket"}
ESPORTS_NICK = re.compile(r"\([A-Za-z]{2,}\)")


def _is_unmodelled(leg: dict) -> bool:
    sport = str(leg.get("sport", "")).strip().lower()
    if sport:
        return sport not in COVERED_SPORTS
    text = " ".join(str(leg.get(k, "")) for k in ("selection", "match", "market"))
    if any(m in text.lower() for m in UNMODELLED_MARKERS):
        return True
    return bool(ESPORTS_NICK.search(text))


def leg_bucket(n: int) -> str:
    if n == 1:
        return "single"
    if n <= 3:
        return "2-3 legs"
    if n <= 6:
        return "4-6 legs"
    return "7+ legs"


def roi_by(items: list, keyfn) -> dict:
    """ROI% per bucket from settled history. payout>=stake => won."""
    agg: dict[str, list] = {}
    for i in items:
        agg.setdefault(keyfn(i), [0.0, 0.0])  # [staked, returned]
        agg[keyfn(i)][0] += i["stake"]
        agg[keyfn(i)][1] += i["payout"]
    return {k: ((r - s) / s * 100 if s else 0.0) for k, (s, r) in agg.items()}


@dataclass(frozen=True)
class Verdict:
    status: str          # ACCEPT | TRIM | REJECT
    reasons: tuple       # human lines, each citing real ROI
    cut_legs: tuple      # indices of legs to drop (TRIM)
    keep_count: int      # legs remaining after trim


def _history_rois() -> tuple[dict, dict]:
    """(band_roi, shape_roi) from the user's settled slips. Empty if no file.

    band_roi is computed from SINGLES ONLY — a single bet is exactly one leg, so its
    ROI is a TRUE per-leg ROI for that price band. Parlays settle as a unit and store
    only their COMBINED odds, so bucketing them by band would mis-attribute a leg's
    record (a 4-leg @ 6.99 is not a "lottery leg"). They're excluded from band_roi;
    their SHAPE (leg count), not their leg prices, is what shape_roi captures from all.
    """
    try:
        items = dedupe(parse())
    except (FileNotFoundError, OSError):
        return {}, {}
    singles = [i for i in items if i["legs"] == 1]
    # Only trust a band's per-leg ROI as a CUT signal when it has enough singles —
    # a 1/4 fluke shouldn't nuke a whole band. Thin bands read as None → structural
    # rules only (chalk kept, soft-fav capped, lottery cut regardless).
    counts: dict = {}
    for s in singles:
        counts[odds_band(s["dec"])] = counts.get(odds_band(s["dec"]), 0) + 1
    band = {b: roi for b, roi in roi_by(singles, lambda i: odds_band(i["dec"])).items()
            if counts.get(b, 0) >= MIN_BAND_SAMPLE}

    def legs_of(i):  # analyze_slips already tagged leg count
        return leg_bucket(i["legs"])
    return band, roi_by(items, legs_of)


def _grade(leg: dict) -> str:
    """Optional pick_quality from /predict on a leg: LOCK | PICK | LEAN | PASS (or '')."""
    return str(leg.get("quality", "")).upper()


def _tag(leg: dict, idx: int) -> str:
    base = leg.get("selection", f"leg {idx+1}")
    g = _grade(leg)
    return f"{base} [{g}]" if g else base   # surface LOCK/PICK/LEAN on the leg


def _is_soft(leg: dict) -> bool:
    """Soft favourite = priced 1.50-1.90, OR graded LEAN by the model — a sub-62%
    pick is a soft favourite even if its price says otherwise. Never a parlay anchor."""
    return odds_band(float(leg["decimal"])) == SOFT_FAV_BAND or _grade(leg) == "LEAN"


def _gate_legs(legs: list[dict], band_roi: dict) -> tuple[list, list]:
    """Leg-level gate (win-prob-first). Returns (cut indices, reason lines).

    - The high-prob CHALK ANCHOR (<1.50) is the safest leg in a parlay — never cut
      it for being chalk; it carries the ticket. (If it bled historically, NOTE it.)
    - A SOFT FAVOURITE (1.50-1.90 price, or a LEAN grade from /predict) is a favourite
      but NOT a lock (~53-67%). Keep at most MAX_SOFT_FAV per ticket — two of them is
      where parlays die. Cut the highest-priced = lowest-win-prob ones first.
    - Auto-cut the lottery (≥5.0) and any non-chalk band the user actually loses in.
    - If legs carry a pick_quality grade, surface it on each leg (LOCK/PICK/LEAN).
    """
    cut: list[int] = []
    reasons: list[str] = []
    for idx, leg in enumerate(legs):
        dec = float(leg["decimal"])
        band = odds_band(dec)
        roi = band_roi.get(band)
        if _is_unmodelled(leg):                             # coverage gate beats everything
            cut.append(idx)
            reasons.append(f"CUT {_tag(leg, idx)} @ {dec:.2f} — unmodelled market "
                           f"(esports/virtual/uncovered sport): no data, no bet")
        elif dec >= 5.0:                                    # lottery is never a safe leg
            cut.append(idx)
            reasons.append(f"CUT {_tag(leg, idx)} @ {dec:.2f} — lottery (5.0+), never a safe leg")
        elif roi is not None and roi < 0 and dec >= 1.50:   # data-backed losing band (enough samples)
            cut.append(idx)
            reasons.append(f"CUT {_tag(leg, idx)} @ {dec:.2f} — {band} is {roi:+.0f}% per-leg ROI in your singles")

    # Soft-favourite cap: keep the strongest (lowest price), cut the rest.
    soft = [i for i in range(len(legs)) if _is_soft(legs[i]) and i not in cut]
    for i in sorted(soft, key=lambda j: float(legs[j]["decimal"]), reverse=True):
        if len([k for k in soft if k not in cut]) <= MAX_SOFT_FAV:
            break
        cut.append(i)
        dec = float(legs[i]["decimal"])
        reasons.append(f"CUT {_tag(legs[i], i)} @ {dec:.2f} — 2nd+ soft favourite; max "
                       f"{MAX_SOFT_FAV}/ticket (~{100/dec:.0f}% each, NOT a lock)")

    # Surface the surviving soft-favourite risk, and any kept-but-historically-weak chalk.
    for i in range(len(legs)):
        if _is_soft(legs[i]) and i not in cut:
            dec = float(legs[i]["decimal"])
            reasons.append(f"WARN {_tag(legs[i], i)} @ {dec:.2f} — soft favourite (~{100/dec:.0f}% "
                           f"implied), NOT a lock; anchor the ticket on chalk, not 1.5-1.9 favs")
    for idx, leg in enumerate(legs):
        dec = float(leg["decimal"])
        if idx in cut or dec >= 1.50:
            continue
        roi = band_roi.get(odds_band(dec))
        if roi is not None and roi < 0:
            reasons.append(f"NOTE {_tag(leg, idx)} @ {dec:.2f} — chalk bled {roi:+.0f}% "
                           f"historically, but it's your highest win-prob leg; kept as anchor")
    return cut, reasons


def _win_prob(leg: dict) -> float:
    """The leg's WIN PROBABILITY — the model's own when supplied, else the
    book's implied price as a proxy.

    Order matters: a model probability is OUR estimate; 1/decimal is the book's,
    with their margin baked in. Ranking on the model number is what makes
    "cut the least likely winner" mean what it says.
    """
    p = leg.get("prob")
    if p is not None:
        try:
            p = float(p)
            if 0.0 < p <= 1.0:
                return p
        except (TypeError, ValueError):
            pass
    try:
        dec = float(leg["decimal"])
        return 1.0 / dec if dec > 0 else 0.0
    except (TypeError, ValueError, KeyError):
        return 0.0


def ticket_vig(legs: list[dict]) -> dict:
    """Cumulative vig across a ticket (rule 3).

    Per leg, vig = (1/decimal + 1/opposite_decimal) - 1, which needs the price of
    BOTH outcomes. Legs lacking `opposite_decimal` are counted as unmeasured and
    excluded — never estimated.

    Returns {total_vig, measured, unmeasured, per_leg, exceeds}.
    """
    total, measured, unmeasured, per_leg = 0.0, 0, 0, []
    for i, leg in enumerate(legs):
        opp = leg.get("opposite_decimal")
        try:
            dec = float(leg["decimal"])
            opp = float(opp) if opp is not None else None
        except (TypeError, ValueError, KeyError):
            dec, opp = None, None
        if not dec or not opp or dec <= 1 or opp <= 1:
            unmeasured += 1
            per_leg.append({"leg": i + 1, "vig": None})
            continue
        v = (1.0 / dec) + (1.0 / opp) - 1.0
        total += v
        measured += 1
        per_leg.append({"leg": i + 1, "vig": round(v, 4)})
    return {
        "total_vig": round(total, 4) if measured else None,
        "measured": measured,
        "unmeasured": unmeasured,
        "per_leg": per_leg,
        # Only a MEASURED total can breach the cap. Unknown is never a breach.
        "exceeds": bool(measured and total > MAX_CUMULATIVE_VIG),
    }


def lint(legs: list[dict], band_roi: dict | None = None,
         shape_roi: dict | None = None, context: dict | None = None) -> Verdict:
    """Score a ticket. `legs` = [{'decimal': float, 'selection': str}]; optional `context` feeds the day/slate guard."""
    if band_roi is None or shape_roi is None:
        band_roi, shape_roi = _history_rois()
    v = _lint_core(legs, band_roi, shape_roi)
    extra = day_guard(context)
    return Verdict(v.status, tuple(v.reasons) + tuple(extra), v.cut_legs, v.keep_count) if extra else v


def _lint_core(legs: list[dict], band_roi: dict, shape_roi: dict) -> Verdict:

    # 1. Leg-level gate (win-prob-first): keep chalk anchors, cap soft favourites, cut lottery.
    cut, reasons = _gate_legs(legs, band_roi)
    keep_n = len(legs) - len(set(cut))

    # 1b. Rule 3 — cumulative juice. A ticket can be full of individually fine
    # legs and still be unplayable once the books' margins compound.
    vig = ticket_vig(legs)
    if vig["exceeds"]:
        return Verdict("REJECT",
                       tuple(reasons + [
                           f"cumulative vig {vig['total_vig']:.1%} across {vig['measured']} "
                           f"priced legs exceeds the {MAX_CUMULATIVE_VIG:.0%} cap (rule 3) — "
                           f"the books' margin eats the edge; cut legs or find better prices"]),
                       tuple(cut), keep_n)
    if vig["unmeasured"]:
        reasons.append(f"NOTE vig unmeasured on {vig['unmeasured']}/{len(legs)} legs "
                       f"(no opposite_decimal supplied) — rule 3 not verifiable for those")

    # 2. Over the hard cap — trim the LEAST LIKELY TO WIN down to 4.
    #
    # This used to rank purely on price (highest decimal cut first). Price is only
    # a PROXY for win probability, and it is the BOOK's proxy — it carries their
    # vig and their opinion, not ours. When a leg brings the model's own win
    # probability we rank on that instead, so the leg that survives is the one
    # OUR engine says is most likely to land (rule 0: winning is king, EV second).
    # Falling back to 1/decimal reproduces the old ordering exactly, so a caller
    # that supplies no probabilities loses nothing.
    if keep_n > MAX_LEGS:
        ranked = sorted(range(len(legs)), key=lambda i: _win_prob(legs[i]))
        for i in ranked:
            if i in cut:
                continue
            cut.append(i)
            keep_n -= 1
            sh = shape_roi.get("7+ legs", shape_roi.get("4-6 legs"))
            ev = f" ({sh:+.0f}% ROI)" if sh is not None else ""
            src = "model" if legs[i].get("prob") is not None else "price-implied"
            reasons.append(f"CUT leg {i+1} — over {MAX_LEGS}-leg cap, lowest win prob "
                           f"({_win_prob(legs[i])*100:.0f}%, {src}); long stacks bleed{ev}")
            if keep_n <= MAX_LEGS:
                break

    # 3. Nothing left, or shape itself is a money-loser that trimming can't fix.
    if keep_n == 0:
        return Verdict("REJECT",
                       tuple(reasons) + ("every leg cut (unmodelled / soft favourite / "
                                         "lottery / losing band) — PASS, force nothing",),
                       tuple(cut), 0)

    shape = leg_bucket(keep_n)
    sroi = shape_roi.get(shape)
    if sroi is not None and sroi < 0 and keep_n == 1:
        # singles bleed in the record; nudge toward the 2-3 lane.
        reasons.append(f"WARN single @ {sroi:+.0f}% ROI — your edge is 2-3 legs, "
                       f"pair this with another value leg")
    elif sroi is not None and sroi < 0:
        return Verdict("REJECT",
                       tuple(reasons + [f"{shape} is {sroi:+.0f}% ROI in your record — reshape to 2-3 legs"]),
                       tuple(cut), keep_n)

    # 4. Combined-odds lane check (warn only — doesn't block).
    kept = [l for i, l in enumerate(legs) if i not in cut]
    combined = 1.0
    for l in kept:
        combined *= float(l["decimal"])
    if keep_n > 1 and not (COMBINED_MIN <= combined <= COMBINED_MAX):
        reasons.append(f"NOTE combined {combined:.2f} outside {COMBINED_MIN}-{COMBINED_MAX} "
                       f"growth lane")

    if keep_n not in TARGET_LEGS and keep_n <= MAX_LEGS and keep_n > 1:
        reasons.append(f"NOTE {keep_n} legs ok, but 2-3 is your +83% lane")

    status = "ACCEPT" if not cut else "TRIM"
    if status == "ACCEPT" and not reasons:
        reasons.append(f"clean — {shape}, chalk/value legs, win-prob first")
    return Verdict(status, tuple(reasons), tuple(cut), keep_n)


# ── Day/slate guard (2026-11-13) ─────────────────────────────────────────────
# Measured on the user's last 1,015 settled Stake bets (data/stake_history/bets.csv, scripts/stake_history.py):
# Thursday ROI -19.5% (n=127) vs +5.2% other days; permutation p=0.09 (suggestive, not proof). It is NOT the day itself:
# the bets' type/legs/odds mix alone predicts -2.3%; the rest comes from (a) TNF NFL tickets -57% (n=22, 14% hit) while
# NFL on other days is +41%, (b) prop-heavy single-game tickets (32% of Thursday legs are player props vs 17% other days)
# and SGMs (22% of Thursday bets, -30.5%), and (c) bigger stakes after a winning Mon-Wed (avg $97 vs $28; corr +0.50 =
# house-money effect). The guard reads those numbers LIVE from the history file, so it switches itself off if Thursdays
# start winning.
HISTORY_CSV = Path(__file__).resolve().parent.parent / "data" / "stake_history" / "bets.csv"
DAY_MIN_N = 15


# stake_pnl.classify (month-gated) sport -> the label day_guard contexts use. stake_history's own `sport` column has NO month gating: on the real file 34 of its 151
# "NFL" tickets were NCAAF/MLB (Cardinals, Giants, Tigers, Panthers...), which polluted the "NFL on Thursday" numbers.
_SPORT_MAP = {"NFL": "NFL", "Baloncesto": None, "Béisbol": "MLB", "Tenis": "tennis", "Fútbol": "soccer", "NCAA": "NCAA", "Cricket": "cricket"}
_LEAGUE_SPORT = {"NBA": "NBA", "WNBA": "WNBA", "MLB": "MLB", "LMB (México)": "LMB"}


def _normalize_sport(df):
    """Overwrite df['sport'] with the month-gated stake_pnl.classify result when the raw leg text is available (else leave it). Never raises."""
    try:
        if "txt" not in df.columns or "date" not in df.columns:
            return df
        import stake_pnl
        df = df.copy()
        labels = []
        for t, d, old in zip(df.txt, df.date, df.get("sport", [None] * len(df))):
            sp, lg = stake_pnl.classify(str(t), str(d)[:10])
            labels.append(_LEAGUE_SPORT.get(lg) or _SPORT_MAP.get(sp) or old)
        df["sport"] = labels
        return df
    except Exception:  # noqa: BLE001
        return df


def _history_frame():
    try:
        import pandas as pd
        return _normalize_sport(pd.read_csv(HISTORY_CSV)) if HISTORY_CSV.exists() else None
    except Exception:  # noqa: BLE001
        return None


# ── data-driven leak rules (2026-11-22): the last-3-month Stake record by league / odds band / legs / type, computed live from the history file.
# Measured when written (scripts/stake_pnl.py): NCAAF -37% (n=53, 15% hit), NBA -29% (n=47), ticket odds 5-10 -22% (12% hit), 4-5 legs -11%, SGM -14%, ticket odds <1.5 -41%.
LEAK_DAYS, LEAK_MIN_N = 92, 15


def _with_league(df):
    """Adds 'league' (stake_pnl.classify on the leg text) when the frame has only the raw text; silently skips when it cannot."""
    if "league" in df.columns or "txt" not in df.columns:
        return df
    try:
        import stake_pnl
        df = df.copy()
        df["league"] = [stake_pnl.classify(str(t), str(d)[:10])[1] for t, d in zip(df.txt, df.date)]
    except Exception:  # noqa: BLE001
        pass
    return df


def _placed_odds(d):
    """Odds a ticket was placed at (cash-outs -> product of their leg prices, NaN when unreadable). Falls back to the raw column if stake_history cannot be used."""
    try:
        from stake_history import ticket_odds
        return ticket_odds(d)
    except Exception:  # noqa: BLE001
        return d.odds


def _leak_rules(context: dict, df) -> list[str]:
    """WARN lines (never blocks) from the recent record: league, ticket odds band, leg count, ticket type."""
    try:
        import pandas as pd
        if "date" not in df.columns:
            return []
        d = df.copy(); d["date"] = pd.to_datetime(d["date"], errors="coerce")
        d = d[d["date"] > d["date"].max() - pd.Timedelta(days=LEAK_DAYS)]
        d = _with_league(d)
    except Exception:  # noqa: BLE001
        return []
    roi = lambda x: (x.payout.sum() - x.stake.sum()) / x.stake.sum() if x.stake.sum() else 0.0
    hit = lambda x: (x.payout > x.stake).mean() * 100          # a hit RETURNS MORE than the stake: voids / small cash-outs are not wins
    out = []
    lg = context.get("league")
    if lg and "league" in d.columns:
        x = d[d.league == lg]
        if len(x) >= LEAK_MIN_N and roi(x) < -0.20:
            out.append(f"WARN {lg}: {roi(x)*100:+.0f}% ROI, {hit(x):.0f}% hit in your last {LEAK_DAYS} days (n={len(x)}) — pass or cut the stake")
    odds = context.get("odds")
    if odds:
        lo, hi = ((0, 1.5) if odds < 1.5 else (1.5, 2) if odds < 2 else (2, 3) if odds < 3 else (3, 5) if odds < 5 else (5, 10) if odds < 10 else (10, 25) if odds < 25 else (25, 1e9))
        placed = _placed_odds(d)       # cash-outs carry payout/stake in the odds column (0.23x): they are NOT chalk, band them by what they were placed at
        x = d[(placed >= lo) & (placed < hi)]
        if len(x) >= 2 * LEAK_MIN_N and roi(x) < -0.15:
            out.append(f"WARN ticket odds {lo:g}-{hi:g}: {roi(x)*100:+.0f}% ROI, only {hit(x):.0f}% hit (n={len(x)}) — the prime band is 2-3")
    legs = context.get("legs")
    if legs and 4 <= legs <= 5:
        x = d[(d.legs >= 4) & (d.legs <= 5)]
        if len(x) >= 2 * LEAK_MIN_N and roi(x) < -0.08:
            out.append(f"WARN {legs}-leg ticket: 4-5 legs return {roi(x)*100:+.0f}% ROI, {hit(x):.0f}% hit (n={len(x)}) — 2-3 legs are the sweet spot")
    bt = context.get("type")
    if bt == "sgm":
        x = d[d.type == "sgm"]
        if len(x) >= LEAK_MIN_N and roi(x) < -0.10:
            out.append(f"WARN same-game parlay: {roi(x)*100:+.0f}% ROI, {hit(x):.0f}% hit (n={len(x)}) — Stake's SGM margin compounds across legs")
    return out


def day_guard(context: dict | None, df=None) -> list[str]:
    """context = {'weekday':'Thu','sport':'NFL','type':'sgm|multi|single','stake':12.0,'single_game':bool}. Returns WARN lines (never blocks)."""
    if not context:
        return []
    df = _history_frame() if df is None else df
    if df is None or not len(df):
        return []
    out = []
    roi = lambda d: (d.payout.sum() - d.stake.sum()) / d.stake.sum() if d.stake.sum() else 0.0
    day, sport, btype = context.get("weekday"), context.get("sport"), context.get("type")
    if day:
        d = df[df.dow == day]
        if len(d) >= DAY_MIN_N and roi(d) < -0.10:
            out.append(f"WARN {day}: {roi(d)*100:+.0f}% ROI in your last {len(d)} {day} bets (other days {roi(df[df.dow != day])*100:+.0f}%)")
        if sport:
            ds = d[d.sport == sport]
            if len(ds) >= 10 and roi(ds) < -0.15:
                out.append(f"WARN {sport} on {day}: {roi(ds)*100:+.0f}% ROI, {(ds.payout > ds.stake).mean()*100:.0f}% hit (n={len(ds)}) — cut stake or pass")
        if btype:
            dt = d[d.type == btype]
            if len(dt) >= 10 and roi(dt) < -0.15:
                out.append(f"WARN {btype} on {day}: {roi(dt)*100:+.0f}% ROI (n={len(dt)})")
    if context.get("single_game") and btype == "sgm":
        out.append("WARN single-game slate + SGM: every ticket rides one game and Stake's SGM margin compounds — keep it to 2-3 legs")
    out += _leak_rules(context, df)
    st = context.get("stake")
    if st:
        med = float(df.stake.median())
        if st > 2 * med:
            big = df[df.stake > 2 * med]
            out.append(f"WARN stake ${st:.0f} is {st/med:.1f}x your median ${med:.0f}; bets over 2x median return {roi(big)*100:+.0f}% (n={len(big)})")
    return out


MAX_SAME_MATCH = 2    # 3+ sub-markets of one match in one slip = correlated stack


def lint_portfolio(slips: list[dict]) -> dict:
    """Cross-slip exposure gate — lints the WHOLE day's card, not one ticket.

    Two leaks the single-slip lint can't see (both cost real money, Jul 2026):
      1. SHARED LEG: the same selection cloned into 2+ slips is one bet bought
         N times — one soft leg dies, every slip dies (Jodar killed 3 at once).
      2. CORRELATED STACK: 3+ sub-markets of ONE match inside one slip (BTTS +
         totals + corners) live and die on the same game script.

    `slips` = [{"legs": [{"decimal":.., "selection":.., "match": optional}]}].
    Returns {"warnings": [..], "shared_legs": {selection: [slip indices]},
             "verdicts": [per-slip lint verdict dicts]}.
    """
    exposure: dict[str, list[int]] = {}
    for si, slip in enumerate(slips):
        for leg in slip.get("legs", []):
            sel = str(leg.get("selection", "")).strip()
            if sel:
                exposure.setdefault(sel, []).append(si)

    shared = {sel: idxs for sel, idxs in exposure.items() if len(idxs) > 1}
    warnings = [
        f"SHARED LEG: '{sel}' in {len(idxs)} slips (#{', #'.join(str(i + 1) for i in idxs)}) — "
        f"one bet bought {len(idxs)} times; if it dies, all {len(idxs)} die together"
        for sel, idxs in shared.items()
    ]

    for si, slip in enumerate(slips):
        by_match: dict[str, int] = {}
        for leg in slip.get("legs", []):
            m = str(leg.get("match", "")).strip()
            if m:
                by_match[m] = by_match.get(m, 0) + 1
        for m, n in by_match.items():
            if n > MAX_SAME_MATCH:
                warnings.append(
                    f"CORRELATED STACK: slip #{si + 1} has {n} legs on '{m}' — "
                    f"same-match sub-markets die together; cap {MAX_SAME_MATCH}/match")

    band_roi, shape_roi = _history_rois()
    verdicts = []
    for slip in slips:
        v = lint(slip.get("legs", []), band_roi, shape_roi)
        verdicts.append({"status": v.status, "keep_count": v.keep_count,
                         "cut_legs": list(v.cut_legs), "reasons": list(v.reasons)})
    return {"warnings": warnings, "shared_legs": shared, "verdicts": verdicts}


def _main() -> None:
    raw = sys.stdin.read()
    payload = json.loads(raw) if raw.strip() else {}
    if payload.get("slips"):
        out = lint_portfolio(payload["slips"])
        if "--json" in sys.argv:
            print(json.dumps(out, indent=2))
        else:
            for w in out["warnings"] or ["clean — no shared legs, no correlated stacks"]:
                print(f"  ! {w}")
            for i, v in enumerate(out["verdicts"]):
                print(f"  slip #{i + 1}: [{v['status']}] keep {v['keep_count']}")
        return
    legs = payload.get("legs", [])
    if not legs:
        raise SystemExit("no legs — pass {\"legs\":[{\"decimal\":..,\"selection\":..}]} "
                         "or {\"slips\":[{\"legs\":[..]}, ..]}")
    v = lint(legs, context=payload.get("context"))
    out = {
        "status": v.status,
        "keep_count": v.keep_count,
        "cut_legs": list(v.cut_legs),
        "reasons": list(v.reasons),
    }
    if "--json" in sys.argv:
        print(json.dumps(out, indent=2))
    else:
        print(f"[{v.status}]  keep {v.keep_count} leg(s)")
        for r in v.reasons:
            print(f"  - {r}")


if __name__ == "__main__":
    _main()
