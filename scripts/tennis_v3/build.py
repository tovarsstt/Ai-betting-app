import pandas as pd, numpy as np, re, math, json, sys
from collections import defaultdict, deque
def load(tag):
    fr=[]
    for y in range(2019,2027):
        try:
            d=pd.read_excel(f'/tmp/tn2/{tag}_{y}.xlsx'); d['tour']=tag; fr.append(d)
        except Exception as e: print('skip',tag,y,e)
    d=pd.concat(fr,ignore_index=True)
    d=d[d['Date'].notna()].copy(); d['Date']=pd.to_datetime(d['Date'])
    for c in ('WRank','LRank','WPts','LPts'): d[c]=pd.to_numeric(d[c],errors='coerce')
    d=d.sort_values(['Date']).reset_index(drop=True)
    return d
def games(row):
    w=l=0
    for i in range(1,6):
        a,b=row.get(f'W{i}'),row.get(f'L{i}')
        if pd.notna(a) and pd.notna(b):
            try: w+=float(a); l+=float(b)
            except: pass
    return w,l
def kfac(n): return 250.0/((n+5)**0.4)
def devig(a,b):
    qa,qb=1/a,1/b; lo,hi=0.3,3.0
    for _ in range(60):
        k=(lo+hi)/2
        if qa**k+qb**k>1: lo=k
        else: hi=k
    return qa**k/(qa**k+qb**k)
def run(tag,flipseed=7):
    d=load(tag); rng=np.random.default_rng(flipseed)
    mir=defaultdict(float); smir=defaultdict(float); elo=defaultdict(lambda:1500.0); sel=defaultdict(lambda:1500.0); fast=defaultdict(lambda:1500.0); n=defaultdict(int); ns=defaultdict(int)
    last=defaultdict(lambda:None); recent=defaultdict(lambda:deque(maxlen=30)); gw=defaultdict(lambda:deque(maxlen=25)); h2h=defaultdict(lambda:[0,0])
    rows=[]
    for _,r in d.iterrows():
        W,L=str(r['Winner']).strip(),str(r['Loser']).strip(); s=str(r.get('Surface','Hard')); 
        c=str(r.get('Court','')); sk=s+('I' if c=='Indoor' else 'O')
        comm=str(r.get('Comment','Completed'))
        wg,lg=games(r); 
        # features pre-match
        def feats(a,b):
            pa=(a,sk); pb=(b,sk); psa=(a,s); psb=(b,s)
            ra,rb=r['WRank'] if a==W else r['LRank'], r['LRank'] if a==W else r['WRank']
            pta,ptb=r['WPts'] if a==W else r['LPts'], r['LPts'] if a==W else r['WPts']
            da=(r['Date']-last[a]).days if last[a] is not None else 14; db=(r['Date']-last[b]).days if last[b] is not None else 14
            m7a=sum(1 for t in recent[a] if (r['Date']-t[0]).days<=7); m7b=sum(1 for t in recent[b] if (r['Date']-t[0]).days<=7)
            ga=np.mean(gw[a]) if len(gw[a]) else 0.5; gb=np.mean(gw[b]) if len(gw[b]) else 0.5
            hh=h2h[(a,b)]; 
            return dict(mir=mir[a]-mir[b], smir=smir[psa]-smir[psb], elo=elo[a]-elo[b], selo=sel[psa]-sel[psb], fast=fast[a]-fast[b],
                lrank=(math.log(rb)-math.log(ra)) if (pd.notna(ra) and pd.notna(rb) and ra>0 and rb>0) else 0.0,
                lpts=(math.log(max(pta,1))-math.log(max(ptb,1))) if (pd.notna(pta) and pd.notna(ptb)) else 0.0,
                h2h=(hh[0]-hh[1])/(hh[0]+hh[1]+2), rest=min(da,10)-min(db,10), load=m7a-m7b, gw=ga-gb,
                n_a=min(n[a],200),n_b=min(n[b],200))
        flip=rng.random()<0.5
        A,B=(W,L) if not flip else (L,W)
        f=feats(A,B); y=1 if A==W else 0
        ps=(r.get('PSW'),r.get('PSL')); pm=np.nan
        if pd.notna(ps[0]) and pd.notna(ps[1]) and ps[0]>1 and ps[1]>1: pm=devig(ps[0],ps[1]); pm = pm if A==W else 1-pm
        if comm.startswith('Completed') or comm=='nan' or 'Retired' in comm:
            rows.append(dict(date=r['Date'],A=A,B=B,y=y,surf=s,court=c,bo=r.get('Best of',3),pm=pm,tourn=r['Tournament'],**f))
        # actualiza ratings implicitos del MERCADO con partidos PASADOS (no con el precio del partido actual)
        psw,psl=r.get('PSW'),r.get('PSL')
        if pd.notna(psw) and pd.notna(psl) and psw>1 and psl>1:
            pw=devig(psw,psl); tgt=math.log(pw/(1-pw)); cur=mir[W]-mir[L]; e=(tgt-cur)*0.12; mir[W]+=e/2; mir[L]-=e/2
            cs=smir[(W,s)]-smir[(L,s)]; e2=(tgt-cs)*0.12; smir[(W,s)]+=e2/2; smir[(L,s)]-=e2/2
        # update (skip walkover)
        if 'Walkover' in comm: continue
        for st,name in ((elo,'g'),):
            pass
        ew=1/(1+10**((elo[L]-elo[W])/400)); k=min(kfac(n[W]),kfac(n[L]))
        elo[W]+=kfac(n[W])*(1-ew); elo[L]-=kfac(n[L])*(1-ew)
        sw,sl=(W,s),(L,s); es=1/(1+10**((sel[sl]-sel[sw])/400))
        sel[sw]+=kfac(ns[sw])*(1-es); sel[sl]-=kfac(ns[sl])*(1-es)
        fw=1/(1+10**((fast[L]-fast[W])/400)); fast[W]+=40*(1-fw); fast[L]-=40*(1-fw)
        n[W]+=1;n[L]+=1;ns[sw]+=1;ns[sl]+=1
        last[W]=last[L]=r['Date']; recent[W].append((r['Date'],1)); recent[L].append((r['Date'],0))
        tg=wg+lg
        if tg>0: gw[W].append(wg/tg); gw[L].append(lg/tg)
        h2h[(W,L)][0]+=1; h2h[(L,W)][1]+=1
    out=pd.DataFrame(rows)
    state=dict(mir=dict(mir),smir={f'{k[0]}|{k[1]}':v for k,v in smir.items()},elo=dict(elo),sel={f"{k[0]}|{k[1]}":v for k,v in sel.items()},fast=dict(fast),n=dict(n),last={k:str(v) for k,v in last.items() if v is not None},
               gw={k:float(np.mean(v)) for k,v in gw.items() if len(v)},h2h={f"{a}|{b}":v for (a,b),v in h2h.items()})
    return out,state
if __name__=='__main__':
    for tag in ('atp','wta'):
        o,s=run(tag); o.to_pickle(f'/tmp/tn2/feat_{tag}.pkl'); json.dump(s,open(f'/tmp/tn2/state_{tag}.json','w')); print(tag,len(o),o.date.min(),o.date.max(),'con Pinnacle',o.pm.notna().sum())
