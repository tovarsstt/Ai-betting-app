import sys, re, json, pickle, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'/tmp/tn2'); sys.path.insert(0,'/Users/josetovar/Documents/APP AI BETS/scripts')
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
D=pd.read_pickle('/tmp/tn2/margins.pkl'); D=D[D.avgG.notna()].copy()
D['lp']=np.log(D.pf/(1-D.pf)); D['g']=D.avgG-22.5; D['wta']=(D.tour=='wta').astype(int); F=['lp','g','indoor','wta']
MM={}
for t in np.arange(-6.5,8,1.0): MM[('m',t)]=LogisticRegression(C=10,max_iter=2000).fit(D[F],(D.marg>t).astype(int))
for L in np.arange(16.5,29,1.0): MM[('t',L)]=LogisticRegression(C=10,max_iter=2000).fit(D[F],(D.tot>L).astype(int))
M20=LogisticRegression(C=10,max_iter=2000).fit(D[F],D.fav_2_0); D20=LogisticRegression(C=10,max_iter=2000).fit(D[F],D.dog_2_0)
# historial de juegos medios por jugador (ultimos 25) hasta oct 2026
from collections import defaultdict, deque
avg={}
for tag in ('atp','wta'):
    hist=defaultdict(lambda:deque(maxlen=25))
    for y in range(2024,2027):
        d=pd.read_excel(f'/tmp/tn2/{tag}_{y}.xlsx'); d=d[d.Date.notna()].sort_values('Date')
        for _,r in d.iterrows():
            tot=0
            for i in range(1,6):
                a,b=r.get(f'W{i}'),r.get(f'L{i}')
                if pd.notna(a) and pd.notna(b):
                    try: tot+=float(a)+float(b)
                    except: pass
            if tot>0 and str(r.get('Comment','Completed')).startswith('Completed'):
                hist[str(r.Winner).strip()].append(tot); hist[str(r.Loser).strip()].append(tot)
    avg[tag]={k:float(np.mean(v)) for k,v in hist.items() if len(v)>=8}
import predict_today as pt   # reutiliza find/feats/modelos (imprime ML)
import tennis_slate_scan as ts
res=json.load(open('/tmp/tn2/today_ml.json'))
from_src=open('/tmp/tm/scan_tables.py').read(); ns={'re':re,'np':np}
def num(x):
    try: return float(x)
    except: return None
ns['num']=num; exec('def parse'+from_src.split('def parse')[1].split('allb=[]')[0],ns); parse=ns['parse']
rows=[]
for line,ml in zip([l for l in open('/tmp/tm/matches.txt').read().splitlines() if l.strip()],res):
    m=parse(line); A,B=m['A'],m['B']; pA=ml['pA']
    ven=next(v for k,v in pt.mt.items() if A.startswith(k) or B.startswith(k) or k in A); tag=pt.tours[ven]
    ka,kb=pt.find(tag,A),pt.find(tag,B); g=np.mean([avg[tag].get(ka,22.5),avg[tag].get(kb,22.5)])
    indoor=0 if ven=='Tokyo' else 1; wta=1 if tag=='wta' else 0
    Afav=pA>=0.5; pf=max(pA,1-pA)
    x=pd.DataFrame([dict(lp=np.log(pf/(1-pf)),g=g-22.5,indoor=indoor,wta=wta)])[F]
    pm=lambda t: float(MM[('m',float(t))].predict_proba(x)[0,1]) if ('m',float(t)) in MM else None
    def Pmargin_gt(side,t):   # P(margen de 'side' > t)
        sideFav=(side=='A')==Afav
        if sideFav: return float(MM[('m',float(t))].predict_proba(x)[0,1])
        return 1-float(MM[('m',float(-t-0))].predict_proba(x)[0,1]) if False else 1-float(MM[('m',float(-t))].predict_proba(x)[0,1]) if False else float(1-MM[('m',float(-t))].predict_proba(x)[0,1]) if ('m',float(-t)) in MM else None
    bets=[]
    def add(lbl,p,o,mk): 
        if p is not None: bets.append(dict(match=m['name'],bet=lbl,odds=o,pm=p,pmk=mk))
    a,b=m['ml']; dm=ts._devig(a,b)
    add(f"{A.split(',')[0]} ML",pA,a,dm); add(f"{B.split(',')[0]} ML",1-pA,b,1-dm)
    p20f=float(M20.predict_proba(x)[0,1]); p20d=float(D20.predict_proba(x)[0,1]); pAs2=(p20f if Afav else p20d); pBs2=(p20d if Afav else p20f)
    for k,o in m['set_h'].items():
        side,l=k[0],float(k[1:]); own=pAs2 if side=='A' else pBs2; opp=pBs2 if side=='A' else pAs2
        p = own if l<0 else 1-opp
        add(f"{m[side].split(',')[0]} {l:+g} sets",p,o,None)
    for L,oA,oB in m['game_h']:
        pa=Pmargin_gt('A',-L); pb=Pmargin_gt('B',L)   # A cubre L: margenA + L > 0  <=> margenA > -L
        if pa is not None: add(f"{A.split(',')[0]} {L:+g} juegos",pa,oA,ts._devig(oA,oB))
        if pb is not None: add(f"{B.split(',')[0]} {-L:+g} juegos",float(pb) if False else (1-pa if pa is not None else None),oB,ts._devig(oB,oA))
    for L,o,u in m['tot']:
        po=float(MM[('t',float(L))].predict_proba(x)[0,1]) if ('t',float(L)) in MM else None
        if po is not None: add(f"Over {L}",po,o,ts._devig(o,u)); add(f"Under {L}",1-po,u,ts._devig(u,o))
    rows+=bets
json.dump(rows,open('/tmp/tn2/final_bets.json','w'))
print(len(rows))
