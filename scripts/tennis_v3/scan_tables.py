import sys, re
sys.path.insert(0,'/Users/josetovar/Documents/APP AI BETS/scripts')
import numpy as np
import stake_tennis_board as sb, tennis_slate_scan as ts
def num(x):
    try: return float(x)
    except: return None
def parse(line):
    hdr,txt=line.split('||',1); A,B=hdr.split('|'); t=[x for x in txt.split('~') if x]
    m={'A':A,'B':B,'name':f"{A.split(',')[0]} v {B.split(',')[0]}"}
    def idx(title): 
        return next((k for k,x in enumerate(t) if x==title),None)
    i=idx('Ganador'); m['ml']=(num(t[i+2]),num(t[i+4]))
    i=idx('1st set - ganador'); m['set1']=(num(t[i+2]),num(t[i+4]))
    ws={}
    for side,nm in (('A',A),('B',B)):
        k=idx(f'Gana un set {nm}')
        if k is not None: ws[side]=(num(t[k+2]),num(t[k+4]))
    m['wins_set']=ws
    def rows(title,n_hdr):
        i=idx(title); out=[]; j=i+3+n_hdr
        while j+3<len(t) and re.match(r'^-?[\d.]+$',t[j]) and re.match(r'^-?[\d.]+$',t[j+2]):
            out.append((float(t[j]),num(t[j+1]),float(t[j+2]),num(t[j+3]))); j+=4
        return out
    sh={}
    for l1,o1,l2,o2 in rows('Hándicap de Set',2): sh[f"A{l1:+g}"]=o1; sh[f"B{l2:+g}"]=o2
    m['set_h']=sh
    m['game_h']=[(l1,o1,o2) for l1,o1,l2,o2 in rows('Hándicap de juego',2)]
    m['tot']=[(L,o,u) for L,o,L2,u in rows('Partidos totales',2)]
    m['s1tot']=[(L,o,u) for L,o,L2,u in rows('1st set - total juegos',2)]
    m['combo']=None; m['double']=None
    return m
allb=[]
for line in open(sys.argv[1]).read().splitlines():
    if not line.strip(): continue
    m=parse(line); bets,_=sb.scan_match(m)
    if not bets: print(m['name'],'SIN DATOS de saque'); continue
    ml=[b for b in bets if b['bet'].endswith(' ML')]
    print(f"\n== {m['name']} | ML {m['ml']} | modelo P({m['A'].split(',')[0]}) {ml[0]['model']:.2f} mercado {ml[0]['market']:.2f}")
    mk=[b for b in bets if ('games' in b['bet'] or 'sets' in b['bet'] or 'Over' in b['bet'] or 'Under' in b['bet']) and 'ML' not in b['bet']]
    for b in sorted(mk,key=lambda x:-x['ev'])[:4]: print(f"   EV {b['ev']:+.0%} P {b['p']*100:4.1f}% (mod {b['model']*100:4.1f} / mkt {b['market']*100:4.1f}) cuota {b['odds']:.2f} {b['bet']}")
    for b in sorted([b for b in mk if b['odds']>=1.25 and b['odds']<=2.2 and b['p']>=0.6],key=lambda x:-x['p'])[:3]: print(f"   [prob alta] P {b['p']*100:4.1f}% cuota {b['odds']:.2f} EV {b['ev']:+.0%} {b['bet']}")
    allb+=[dict(b,match=m['name']) for b in mk]
import json; json.dump(allb,open('/tmp/tm/allbets.json','w'))
