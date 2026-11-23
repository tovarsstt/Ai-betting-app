import pandas as pd, numpy as np, json, warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
D=pd.read_pickle('/tmp/tn2/margins.pkl'); D=D[D.avgG.notna()].copy()
D['lp']=np.log(D.pf/(1-D.pf)); D['g']=D.avgG-22.5; D['wta']=(D.tour=='wta').astype(int)
F=['lp','g','indoor','wta']; Fb=['lp']
def ll(y,p): p=np.clip(p,1e-4,1-1e-4); return -np.mean(y*np.log(p)+(1-y)*np.log(1-p))
tr=D[D.yr<=2024]; te=D[D.yr>=2025]
res={}
print('linea  n_test  LL_basico(solo pwin)  LL_con_estilo(avgG,indoor,tour)')
for name,yf in (('fav -2.5',lambda d:(d.marg>2.5)),('fav -3.5',lambda d:(d.marg>3.5)),('fav -4.5',lambda d:(d.marg>4.5)),('fav -5.5',lambda d:(d.marg>5.5)),('fav 2-0',lambda d:d.fav_2_0),('dog 2-0',lambda d:d.dog_2_0),('tot>19.5',lambda d:d.tot>19.5),('tot>20.5',lambda d:d.tot>20.5),('tot>21.5',lambda d:d.tot>21.5),('tot>22.5',lambda d:d.tot>22.5),('tot>23.5',lambda d:d.tot>23.5),('tot>24.5',lambda d:d.tot>24.5)):
    y=yf(tr).astype(int); yt=yf(te).astype(int)
    mb=LogisticRegression(C=10,max_iter=2000).fit(tr[Fb],y); m=LogisticRegression(C=10,max_iter=2000).fit(tr[F],y)
    print(f"{name:9s} {len(te)}  {ll(yt,mb.predict_proba(te[Fb])[:,1]):.4f}  {ll(yt,m.predict_proba(te[F])[:,1]):.4f}  coef g {m.coef_[0][1]:+.3f} indoor {m.coef_[0][2]:+.2f} wta {m.coef_[0][3]:+.2f}")
    res[name]=m
import pickle; pickle.dump(res,open('/tmp/tn2/margmodels.pkl','wb'))
# entrenar final con todo
fin={}
for name,yf in (('fav -2.5',lambda d:(d.marg>2.5)),('fav -3.5',lambda d:(d.marg>3.5)),('fav -4.5',lambda d:(d.marg>4.5)),('fav -5.5',lambda d:(d.marg>5.5)),('fav -1.5',lambda d:(d.marg>1.5)),('fav -0.5',lambda d:(d.marg>0.5)),('fav 2-0',lambda d:d.fav_2_0),('dog 2-0',lambda d:d.dog_2_0)):
    fin[name]=LogisticRegression(C=10,max_iter=2000).fit(D[F],yf(D).astype(int))
for L in (17.5,18.5,19.5,20.5,21.5,22.5,23.5,24.5,25.5): fin[f'tot>{L}']=LogisticRegression(C=10,max_iter=2000).fit(D[F],(D.tot>L).astype(int))
pickle.dump(fin,open('/tmp/tn2/margfinal.pkl','wb')); print('guardado')
