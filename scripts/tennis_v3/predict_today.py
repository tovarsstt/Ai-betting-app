import sys, re, json, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'/Users/josetovar/Documents/APP AI BETS/scripts')
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import stake_tennis_board as sb, tennis_slate_scan as ts
FEATS=['mir','smir','elo','selo','fast','lrank','lpts','h2h','rest','load','gw']
models={}; states={}; lastrk={}
for tag in ('atp','wta'):
    o=pd.read_pickle(f'/tmp/tn2/feat_{tag}.pkl'); o=o[(o.date>='2021-01-01')&(o.n_a>=5)&(o.n_b>=5)]
    sc=StandardScaler().fit(o[FEATS]); m=LogisticRegression(C=1.0,max_iter=3000).fit(sc.transform(o[FEATS]),o.y); models[tag]=(sc,m)
    states[tag]=json.load(open(f'/tmp/tn2/state_{tag}.json'))
    fr=[]
    for y in (2025,2026):
        d=pd.read_excel(f'/tmp/tn2/{tag}_{y}.xlsx'); fr.append(d)
    d=pd.concat(fr); d=d[d.Date.notna()].sort_values('Date')
    lr={}
    for _,r in d.iterrows():
        lr[str(r.Winner).strip()]=(r.WRank,r.WPts); lr[str(r.Loser).strip()]=(r.LRank,r.LPts)
    lastrk[tag]=lr
def find(tag,full):
    st=states[tag]; 
    if ',' in full: sur,first=[x.strip() for x in full.split(',',1)]
    else:
        p=full.split(); first=p[0]; sur=' '.join(p[1:])
    ini=first[0].upper(); cand=[k for k in st['elo'] if re.match(rf"^{re.escape(sur)}\s+{ini}\.?",k,re.I) or re.match(rf"^{re.escape(sur.split()[-1])}\s+{ini}\.?",k,re.I)]
    cand=sorted(cand,key=lambda k:-st['n'].get(k,0)); return cand[0] if cand else None
def feats(tag,a,b,surf,rest=(0,0)):
    st=states[tag]; g=lambda d,k,dv=0.0: d.get(k,dv)
    ra,pa=lastrk[tag].get(a,(np.nan,np.nan)); rb,pb=lastrk[tag].get(b,(np.nan,np.nan))
    hh=st['h2h'].get(f'{a}|{b}',[0,0]); 
    return dict(mir=g(st['mir'],a)-g(st['mir'],b), smir=g(st['smir'],f'{a}|{surf}')-g(st['smir'],f'{b}|{surf}'), elo=g(st['elo'],a,1500)-g(st['elo'],b,1500),
        selo=g(st['sel'],f'{a}|{surf}',1500)-g(st['sel'],f'{b}|{surf}',1500), fast=g(st['fast'],a,1500)-g(st['fast'],b,1500),
        lrank=(np.log(rb)-np.log(ra)) if (pd.notna(ra) and pd.notna(rb)) else 0.0, lpts=(np.log(max(pa,1))-np.log(max(pb,1))) if (pd.notna(pa) and pd.notna(pb)) else 0.0,
        h2h=(hh[0]-hh[1])/(hh[0]+hh[1]+2), rest=0.0, load=0.0, gw=g(st['gw'],a,0.5)-g(st['gw'],b,0.5)), (ra,rb)
tours={'Vienna':'atp','Basel':'atp','Tokyo':'wta'}
mt={'Norrie':'Vienna','Paul':'Vienna','Basilashvili':'Vienna','Fery':'Vienna','Zverev':'Vienna','Cobolli':'Vienna','Vacherot':'Basel','Alex Michelsen':'Basel','Fritz':'Basel','Altmaier':'Basel','Djokovic':'Basel','Shelton':'Basel','Osaka':'Tokyo','Rybakina':'Tokyo'}
exec(open('/tmp/tm/scan_tables.py').read().split('def parse')[0].split('import stake_tennis_board as sb, tennis_slate_scan as ts')[1]) if False else None
src=open('/tmp/tm/scan_tables.py').read(); ns={'re':re,'np':np}
def num(x):
    try: return float(x)
    except: return None
ns['num']=num; exec('def parse'+src.split('def parse')[1].split('allb=[]')[0],ns); parse=ns['parse']
out=[]; allbets=[]
for line in open('/tmp/tm/matches.txt').read().splitlines():
    if not line.strip(): continue
    m=parse(line); A,B=m['A'],m['B']; ven=next(v for k,v in mt.items() if A.startswith(k) or B.startswith(k) or k in A)
    tag=tours[ven]; surf='Hard'
    ka,kb=find(tag,A),find(tag,B)
    if not ka or not kb: print('sin historial',A,B,ka,kb); continue
    f,(ra,rb)=feats(tag,ka,kb,surf); sc,mod=models[tag]; X=sc.transform(pd.DataFrame([f])[FEATS]); pA=float(mod.predict_proba(X)[0,1])
    pm=ts._devig(*m['ml'])
    S=ts._simulate(sb.ALIAS.get(A,A),sb.ALIAS.get(B,B),pA)
    out.append(dict(match=m['name'],A=A.split(',')[0],B=B.split(',')[0],pA=pA,pmkt=pm,rank=(ra,rb),ml=m['ml']))
    print(f"{m['name']:24s} MODELO {pA*100:4.0f}% / {(1-pA)*100:4.0f}% | mercado {pm*100:4.0f}% | rank {ra:.0f}/{rb:.0f} | elo {f['elo']:+.0f} selo {f['selo']:+.0f} mir {f['mir']:+.2f} h2h {f['h2h']:+.2f} gw {f['gw']:+.2f}")
    if S is None: continue
    mm=dict(m); mm['combo']=dict(Ao=1,Bo=1,Au=1,Bu=1,L=22.5); mm['double']=1.0
    bets=[b for b in ts.scan(mm,S)]
    for b in bets: allbets.append(dict(match=m['name'],bet=b['bet'],odds=b['odds'],pm=b['model'],pbl=b['p'],pmk=b['market'],basis=b['basis']))
json.dump(out,open('/tmp/tn2/today_ml.json','w')); json.dump(allbets,open('/tmp/tn2/today_bets.json','w'))
