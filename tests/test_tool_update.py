from hashlib import sha256
import json
from unittest.mock import patch
import numpy as np
from scripts.continual import third_speed as speed, tool_update_score as audit

base,run=audit.base,audit.study
TICK=audit.scoring.TICK


def fit(parent,shift):
    q=np.array([r['measured'][1:4] for r in parent['trace']])
    z=(np.rint(q/TICK)*TICK-parent['prefix']['origin'][1:4])@(speed.LEVER*1000)
    frames=[(stamp,mark) for t in parent['trace'] for stamp,mark in t['obs']['frames'] if mark]
    center=np.median([x for _,x in frames[:5]],axis=0)
    t=np.array([(stamp+.50-.05)*30 for stamp,x in frames[5:]])
    height=np.array([(center[1]-x[1])*76/center[2] for stamp,x in frames[5:]])
    position=lambda j:np.interp(j,np.arange(len(z)),z)
    u=t[:,None]-np.arange(8)-shift
    X=position(u)-position(u-1)
    return X.T@X+36*np.eye(8),X.T@(height-position(t))


def test_all_surface_filters_conditioned_on_original_views():
    for g in range(4):
        observed=iter(audit.sim.play.read(run.path(g)))
        for parent,*_ in base.cases(g):
            for role in run.ROLES:
                r=next(observed)
                assert r['role']==role and r['previous']==parent['seed']
                A,b=fit(parent,4 if role=='shift' else 0)
                expected=np.linalg.solve(A,(b+36*speed.BANK).T).T
                np.testing.assert_allclose(r['trace'][0]['filters'],expected,rtol=0,atol=1e-10)


def test_no_conditioning_matches_previous_carry():
    parent,key,level,_,_,camera,room=next(base.cases(0))
    r=next(v for v in audit.sim.play.read(base.path(0)) if v['role']=='carry')
    assert r['seed']==key['seed']
    with patch.object(audit.sim.motor.long_offer,'LAST',59),base.scenes.view(camera,room), \
         audit.sim.play.engine(run.SCRIPT) as engine:
        def unchanged(header,sample):
            out=engine(header,sample)
            out.pop('filters',None)
            out.pop('samples',None)
            return out
        audit.audit.verify(parent,r,level,'unchanged',run.attach(unchanged,parent))


def test_scores_and_hashes():
    d=json.loads((run.ROOT/'results.json').read_text())
    for p,digest in d['hashes'].items():
        assert sha256(run.Path(p).read_bytes()).hexdigest()==digest
    assert all(d[k]==v for k,v in audit.grade(d['groups'],d['waits']).items())
    assert d['effects']['carry']['net']==1 and d['motion'] and not d['behavior']


def test_same_command_replay():
    from scripts.continual import tool_update_replay as frozen
    d=json.loads((run.ROOT/'replay.json').read_text())
    assert list(frozen.read())==d['rows']
    assert frozen.grade(d['rows'])==d['scores'] and d['scores']['improved']==23
