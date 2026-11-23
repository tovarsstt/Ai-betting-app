#!/usr/bin/env python3
"""stake_har_parse.py: normaliza el GraphQL SlugFixture de Stake (HAR limpio) a filas {team, player, pos, stat, line, over, under, balanced, suspended} y mide el margen (overround) real de Stake por stat.
Uso: python3 scripts/stake_har_parse.py data/har/stake.com.clean.json   -> data/har/<juego>_stake_rows.json + data/stake_har_margin.json"""
import json, sys, re
from pathlib import Path
import numpy as np, pandas as pd
D = Path(__file__).resolve().parent.parent / "data"


def rows(clean):
    out = []
    for r in clean:
        if "graphql" not in r["url"] or not isinstance(r.get("response"), dict): continue
        f = ((r["response"].get("data") or {}).get("slugFixture")) or {}
        for t in f.get("swishGameCompetitorTeams") or []:
            def add(m, player, pos):
                st = m.get("stat") or {}
                for ln in m.get("lines") or []:
                    if ln.get("over") and ln.get("under"):
                        out.append({"fixture": f.get("id"), "team": t["name"], "player": player, "pos": pos, "stat": st.get("name"), "kind": st.get("type"), "line": ln["line"], "over": ln["over"], "under": ln["under"], "balanced": ln.get("balanced"), "suspended": ln.get("suspended"), "bet_factor": (m.get("trading") or {}).get("betFactor")})
            for m in t.get("markets") or []: add(m, None, None)
            for p in t.get("players") or []:
                for m in p.get("markets") or []: add(m, p["name"], p.get("position"))
    return pd.DataFrame(out).drop_duplicates()


def main(path):
    d = json.load(open(path)); df = rows(d)
    if df.empty: sys.exit("sin filas swish en este HAR")
    df["hold"] = 1 / df.over + 1 / df.under - 1
    fx = df.fixture.iloc[0]; (D / "har").mkdir(exist_ok=True); df.to_json(D / "har" / f"{fx}_stake_rows.json", orient="records")
    bal = df[df.balanced == True]    # noqa  linea central de cada escalera (la que Stake considera "balanceada")
    s = bal.groupby("stat").agg(n=("hold", "size"), hold_medio=("hold", "mean"), hold_min=("hold", "min"), hold_max=("hold", "max")).round(4).sort_values("n", ascending=False)
    allh = df.groupby("stat").hold.mean().round(4)
    res = {"fixture": fx, "n_filas": int(len(df)), "n_stats": int(df.stat.nunique()), "hold_balanceadas_global": round(float(bal.hold.mean()), 4), "hold_todas_global": round(float(df.hold.mean()), 4),
           "por_stat_balanceadas": json.loads(s.reset_index().to_json(orient="records")), "hold_escalera_extrema_(over>4)": round(float(df[df.over > 4].hold.mean()), 4)}
    (D / "stake_har_margin.json").write_text(json.dumps(res, indent=1)); print(json.dumps({k: v for k, v in res.items() if k != "por_stat_balanceadas"}, indent=1)); print(s.head(25).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
