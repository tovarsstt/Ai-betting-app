import pandas as pd, numpy as np, math, json, warnings; warnings.filterwarnings('ignore')
from collections import defaultdict, deque
from sklearn.linear_model import LogisticRegression
def devig(a,b):
    qa,qb=1/a,1/b; lo,hi=0.3,3.0
    for _ in range(60):
        k=(lo+hi)/2
        if qa**k+qb**k>1: lo=k
        else: hi=k
    return qa**k/(qa**k+qb**k)
rows=[]; roll={}
for tag in ('atp','wta'):
    fr=[]
    for y in range(2019,2027):
        d=pd.read_excel(f'/tmp/tn2/{tag}_{y}.xlsx'); d['tour']=tag; fr.append(d)
    d=pd.concat(fr); d=d[d.Date.notna()]; d['Date']=pd.to_datetime(d.Date); d=d.sort_values('Date')
    hist=defaultdict(lambda:deque(maxlen=25))
    for _,r in d.iterrows():
        W,L=str(r.Winner).strip(),str(r.Loser).strip(); comm=str(r.get('Comment','Completed'))
        g=[];wg=lg=0; nsets=0
        for i in range(1,6):
            a,b=r.get(f'W{i}'),r.get(f'L{i}')
            if pd.notna(a) and pd.notna(b):
                try: wg+=float(a); lg+=float(b); nsets+=1
                except: pass
        tot=wg+lg
        bo=r.get('Best of',3)
        if comm.startswith('Completed') and bo==3 and tot>0 and pd.notna(r.get('PSW')) and pd.notna(r.get('PSL')) and r.PSW>1 and r.PSL>1:
            pw=devig(r.PSW,r.PSL)
            ha=np.mean(hist[W]) if len(hist[W])>=8 else np.nan; hb=np.mean(hist[L]) if len(hist[L])>=8 else np.nan
            fav_is_w = pw>=0.5
            pf=pw if fav_is_w else 1-pw
            marg=(wg-lg) if fav_is_w else (lg-wg)
            sets=(len(g) if False else nsets)
            two_zero_fav = ( (nsets==2) and fav_is_w ) 
            rows.append(dict(date=r.Date,tour=tag,pf=pf,marg=marg,tot=tot,nsets=nsets,fav_won=int(fav_is_w),avgG=np.nanmean([ha,hb]) if not (np.isnan(ha) and np.isnan(hb)) else np.nan,
                indoor=int(str(r.get('Court',''))=='Indoor'),surf=str(r.Surface),fav_2_0=int(fav_is_w and nsets==2),dog_2_0=int((not fav_is_w) and nsets==2)))
        if comm.startswith('Completed') or 'Retired' in comm:
            if tot>0:
                hist[W].append(tot); hist[L].append(tot)
D=pd.DataFrame(rows); D['yr']=D.date.dt.year; D.to_pickle('/tmp/tn2/margins.pkl'); print(len(D))
# empirico por bucket de pf
D['b']=pd.cut(D.pf,[.5,.6,.7,.75,.8,.85,.9,1.0])
for L in (1.5,2.5,3.5,4.5,5.5):
    pass
print(D.groupby('b').apply(lambda g: pd.Series({'n':len(g),'fav_gana':g.fav_won.mean(),'cubre-2.5':(g.marg>2.5).mean(),'cubre-3.5':(g.marg>3.5).mean(),'cubre-4.5':(g.marg>4.5).mean(),'cubre-5.5':(g.marg>5.5).mean(),'fav 2-0':g.fav_2_0.mean(),'tot>21.5':(g.tot>21.5).mean(),'tot>22.5':(g.tot>22.5).mean(),'tot medio':g.tot.mean()})).round(3).to_string())
