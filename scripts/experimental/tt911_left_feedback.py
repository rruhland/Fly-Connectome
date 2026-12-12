"""Does the learned TT888 corrective response generalize to a separate movement?"""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt888_direct_credit as Q, tt898_bilateral_memory as B, tt873_extended_games as Z
from .tt4_transfer_trial import _read,_write,_hash

H,W,N,U = B.D,Q.W,Q.N,B.U
margins = Q.margins
ROOT = Path('artifacts/tt911_left_feedback')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    groups = B.inputs()[:3]+[[Z.path(i) for i in range(12)]]
    files = [Path(v.__file__) for v in (Q,B,H,Z,Q.E.W,W,N,U,U.R)]
    files += [Path(__file__),Q.PLAN,Q.PRIOR,B.PLAN,Z.PLAN,U.E.F.CPP,*sum(groups,[])]
    pins = _read(Q.PLAN)['pins']
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,groups=[[str(f) for f in g] for g in groups],
        method='TT822 phase imitation currently bypasses learned ordinary '
        'response. On every actual left specialist activation from TT859, '
        'TT864, TT877 prior and TT873 replay original TT822 to +10. Apply '
        'only the TT888 three-way final correction from standard play '
        'to the current TT822 ten-drive suffix. Compare same-size reverse. '
        'TT670 nominal body and fixed optical history. Historical assignments '
        'with known outcomes. No current evaluation data or new parameters.',
        gate='Require original grade agreement >=85%, >=4 net additional '
        'wins, gains on two panels, <=2 spoiled and better than reverse. '
        'Only then spend on native intervention. No magnitude tuning.'))


def correction(m,x,q,prev,ref,d):
    t,path,off,_ = W.feature(m,x,q,prev,ref,d)
    v = margins(m,x,path,off)
    if max(v)<-1.:
        return d,0
    group = int(np.argmax(v))+1
    action = m.rule[group]
    if action==1:
        scale = 1./max(1.e-10,float(np.linalg.norm(off)))
        u = W.response(m,t,path,off*scale,0.)[1]
    elif action==2:
        u = N.response(m,x,q,prev,ref,d)[0]
    elif action==3:
        u = W.response(m,t,path,np.zeros(3),4.)[1]
    else:
        assert action==0
        u = 0.
    return d+u,action


def samples(groups):
    for n,group in enumerate(groups):
        for i,f in enumerate(group):
            z = _read(Path(f))
            for j,pt in enumerate(z.get('points',[z.get('point')])):
                for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
                    if not ((c['eligibility'] or {}).get('route') or {}).get('use'):
                        continue
                    assert Q.E.W.cue(w['ticks'][0]['x'])
                    h = w['pre']+w['ticks'][:11]
                    yield dict(n=n,i=i,j=j,k=k,paid=c['legal']),h


def stats(rows):
    y = np.array([r['legal'] for r in rows],dtype=bool)
    a,b,c = y.T
    agree = int(sum(a==np.array([r['paid'] for r in rows])))
    net = [sum(int(r['legal'][1])-int(r['legal'][0]) for r in rows if r['n']==i) for i in range(4)]
    lost = int(sum(a&~b))
    ok = agree>=.85*len(rows) and sum(net)>=4 and sum(v>0 for v in net)>=2 and lost<=2 and sum(b)>sum(c)
    return dict(n=len(rows),agree=agree,legal=y.sum(axis=0).tolist(),net=net,
                lost=lost,advance=bool(ok))


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    now = process_time()
    H.motor = m = Q.Motor(_read(Q.PRIOR)['rule'])
    U.E.F.compiled()
    U.init()
    rows = []
    for r,h in samples(p['groups']):
        assert len(h)==25 and all(v['x'] is not None and v['x'][4]<-.85 for v in h[14:])
        early = np.stack([m.wing.read(j,v['x'])[0] for j,v in enumerate(h[14:24])])
        body = H.prepare(h,early)
        x = h[-1]['x']
        d = m.wing.read(10,x)[:10]
        u,action = correction(m,x,*body,d)
        grades = H.grades(body,[d,u,2*d-u])
        rows.append(dict(r,action=action,legal=[bool(a[1]) for a in grades]))
    s = stats(rows)
    print(s)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,stats=s,cpu=process_time()-now))


if __name__=='__main__':
    globals()[sys.argv[1]]()
