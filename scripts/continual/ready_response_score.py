"""CL902. Reproduce every servo receipt and check learned initial response."""
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from . import ready_response as run
from .ready_response import ROOT, ROLES, job, sim, verify, prior, study, audit


def check_response(movement, view, role):
    """Independent batch fit on the quantized public calibration history."""
    tr=movement['trace']
    q=np.round(np.array([r['measured'][1:4] for r in tr])/verify.TICK)*verify.TICK
    u=np.array([r['issued'][1:4] for r in tr])
    assert len(q)==180 and not np.any(u[-1]) and abs(u).max()<=3
    du=np.diff(u,axis=0,prepend=0.)
    assert abs(du).max()<=8*verify.TICK
    base=np.array([0,.25,.5,.25,0,0,0,0])
    fit=[]
    for j in range(3):
        x=np.lib.stride_tricks.sliding_window_view(np.pad(du[:-1,j], (7,0)),8)[:,::-1]
        fit.append((x.T@x, x.T@np.diff(q[:,j])))
    # The table-derived controller can issue commands before the first pitch
    # readout. Include their observed consequences before comparing weights.
    tr=[r for r in view['trace'] if r['started'] and not r['stopped']]
    if not tr:
        return
    q=np.round(np.array([r['measured'][1:4] for r in tr])/verify.TICK)*verify.TICK
    du=np.diff(np.array([r['issued'][1:4] for r in tr]),axis=0,prepend=0.)
    x=np.lib.stride_tricks.sliding_window_view(np.pad(du,((7,0),(0,0))),8,axis=0)[:,:,::-1]
    for k,t in enumerate(tr):
        if not t.get('readout'):
            continue
        expected=[]
        for j in range(3):
            A,b=.25*np.eye(8),.25*base
            if role!='cold':
                a0,b0=fit[(j+int(role=='cross'))%3]
                A+=a0
                b+=b0
            if role!='locked':
                design=x[:k,j]
                A+=design.T@design
                b+=design.T@np.diff(q[:k+1,j])
            expected.append(np.linalg.solve(A,b))
        np.testing.assert_allclose(t['readout']['weights'],expected,rtol=0,atol=1.e-10)


def group(g, files):
    data=audit.load(run.path(g),files)
    for sign in (-1,0,1):
        run.move(g%2,sign)
    rows=iter(data['rows'])
    results=[]
    with run.setup(g):
        cases=list(run.calibrated(g,files))
        assert [c[4] for c in cases]==data['calibration']
        for role in ROLES:
            with run.player(g,role) as engine:
                for key,level,angle,j,raw,estimate in cases:
                    r=next(rows)
                    sign=key['sign']
                    with patch.object(study.ready,'prepared',lambda *args:job.prepared(*args,sign)):
                        v,info=prior.verify(r,key,level,angle,j,role,estimate,engine)
                    seen=[t['readout']['weights'] for t in r['trace'] if t.get('readout')]
                    check_response(run.move(g%2,sign),v,role)
                    if level is None:
                        m=dict(seed=v['seed'],allowed=any(t['started'] for t in v['trace']),
                               wrote=any(any(t['issued']) for t in v['trace']))
                    else:
                        m=verify.panel_score.metrics(v)
                        m['motion']=prior.measured_motion(v)
                    results.append((role,level,dict(m,group=g,offer=j,readouts=len(seen),
                                   updated=bool(seen and seen[-1]!=seen[0]),**info)))
    assert next(rows,None) is None
    return results,data['cpu']


def grade(groups,waits):
    scores={r:verify.panel_score.summary(groups[r]) for r in ROLES}
    effects={r:verify.comparison(groups['warm'], groups[r]) for r in ROLES[1:]}
    conditions={r:min(e['net'],e['triple'])>=0 and max(e['net'],e['triple'])>0 and e['pair_losses']<=1
                for r,e in effects.items()}
    conditions.update(motion=verify.audit.movement(scores['warm'],scores['cold']),
        holds=not any(x['allowed'] or x['wrote'] for x in waits['warm']))
    timing={}
    for lag in (0,1):
        timing[str(lag)]={}
        for k,rows in groups.items():
            panel=[r for r in rows if r['group']%2==lag]
            timing[str(lag)][k]=dict(pair=sum(r['active'][1:3]==[True]*2 for r in panel),
                triple=sum(r['triple'] for r in panel),active=sum(sum(r['active']) for r in panel),
                misses=sum(r['gate'] is None for r in panel))
    return dict(scores=scores,effects=effects,timing=timing,checks=conditions,passed=all(conditions.values()))


def main():
    import cv2
    cv2.setNumThreads(1)
    files={Path(__file__), Path(verify.panel_score.__file__), Path(verify.audit.__file__)}
    start=process_time()
    cpu=0.
    groups,waits=({k:[] for k in ROLES} for _ in range(2))
    for g in range(4):
        rows,cost=group(g, files)
        cpu+=cost
        for role,level,m in rows:
            (groups if level is not None else waits)[role].append(m)
    data=grade(groups, waits)
    for role,s in data['scores'].items():
        print(role, s['active'],s['pair'],s['triple'],s['all_active'],s['target_hits'],s['misses'],
              s['ends'],s['reversals_per_s'],s['motion']['actual']['jerk_per_speed'])
    print(data['timing'],data['checks'])
    data.update(groups=groups,waits=waits,cpu=cpu+process_time()-start,
                pins={str(p.resolve().relative_to(Path.cwd())):audit.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(data,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
