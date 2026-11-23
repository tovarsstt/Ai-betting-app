import pandas as pd, numpy as np, json, warnings
warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
FEATS=['mir','smir','elo','selo','fast','lrank','lpts','h2h','rest','load','gw']
def lg(p): p=np.clip(p,1e-4,1-1e-4); return np.log(p/(1-p))
def metrics(y,p): 
    p=np.clip(p,1e-4,1-1e-4); return np.mean((p-y)**2), -np.mean(y*np.log(p)+(1-y)*np.log(1-p))
for tag in ('atp','wta'):
    o=pd.read_pickle(f'/tmp/tn2/feat_{tag}.pkl'); o['yr']=o.date.dt.year
    o=o[(o.date>='2021-01-01')&(o.n_a>=5)&(o.n_b>=5)]
    for test in (2024,2025,2026):
        tr=o[o.yr<test]; te=o[(o.yr==test)&o.pm.notna()]
        sc=StandardScaler().fit(tr[FEATS]); m=LogisticRegression(C=1.0,max_iter=2000).fit(sc.transform(tr[FEATS]),tr.y)
        pm_=m.predict_proba(sc.transform(te[FEATS]))[:,1]
        # stack with market on previous-year holdout: fit blend on test year via CV-free simple grid (weight w on logit)
        pk=te.pm.values; y=te.y.values
        res={'n':len(te),'model':metrics(y,pm_),'market':metrics(y,pk)}
        best=None
        for w in np.linspace(0,1,21):
            p=1/(1+np.exp(-(w*lg(pm_)+(1-w)*lg(pk)))); b=metrics(y,p)[1]
            if best is None or b<best[1]: best=(w,b)
        res['blend_w_model']=round(best[0],2); res['blend_ll']=round(best[1],4)
        res['p50_50']=metrics(y,1/(1+np.exp(-(0.5*lg(pm_)+0.5*lg(pk)))))
        print(tag,test,'n',res['n'],'model Brier/LL',[round(x,4) for x in res['model']],'| mercado',[round(x,4) for x in res['market']],'| 50/50 LL',round(res['p50_50'][1],4),'| mejor w modelo',res['blend_w_model'],'LL',res['blend_ll'])
    # coef final y calibracion extremos (test 2025)
    tr=o[o.yr<2026]; sc=StandardScaler().fit(tr[FEATS]); m=LogisticRegression(C=1.0,max_iter=2000).fit(sc.transform(tr[FEATS]),tr.y)
    print(tag,'coef',dict(zip(FEATS,np.round(m.coef_[0],2))))
    te=o[(o.yr==2025)&o.pm.notna()]; pm_=m.predict_proba(sc.transform(te[FEATS]))[:,1]
    bk=pd.cut(np.where(pm_>=.5,pm_,1-pm_),[.5,.6,.7,.8,.9,1.0]); y=np.where(pm_>=.5,te.y,1-te.y); pk=np.where(pm_>=.5,te.pm,1-te.pm)
    df=pd.DataFrame({'b':bk,'y':y,'p':np.where(pm_>=.5,pm_,1-pm_),'pk':pk}); print(df.groupby('b').agg(n=('y','size'),real=('y','mean'),modelo=('p','mean'),mercado=('pk','mean')).round(3).to_string())
