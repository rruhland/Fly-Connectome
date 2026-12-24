from hashlib import sha256
import json
import numpy as np
from scripts.continual import second_drop_score as audit

study=audit.study
tick=audit.audit.TICK


def batch(ticks,axis):
    # First local encoder precedes the first local command. Reconstruct
    # public observations independently from the 4096-count convention.
    cmd=np.array([r['issued'][axis] for r in ticks])
    pos=np.array([r['measured'][axis] for r in ticks])
    movement=np.diff(np.rint(pos/tick)*tick)
    change=np.diff(cmd)[:-1]
    source=np.r_[0.,change] if len(movement) else np.zeros(0)
    x=np.zeros((len(movement),8))
    for j in range(min(8,len(movement))):
        x[j:,j]=source[:len(movement)-j]
    return x.T@x,x.T@movement


def test_online_weights_from_public_encoders():
    prior=np.array([0,.25,.5,.25,0,0,0,0])
    scored=0
    for g in range(4):
        rows=iter(study.sim.play.read(study.path(g)))
        for parent,*_ in study.cases(g):
            for role in study.ROLES:
                r=next(rows)
                assert r['previous']==parent['seed'] and r['role']==role
                t=next((u for u in r['trace'] if u['readout']),None)
                if not t:
                    continue
                active=[u for u in r['trace'] if u['started'] and u['i']<=t['i']]
                previous=parent['prefix']['prep']+parent['trace']
                if role=='return':
                    previous=[previous[-1]]
                else:
                    previous=[dict(issued=[0.]*5,measured=[0.]*5)]+previous
                # Include a duplicate of the first position so the design
                # uses the actual previous receipt for its first difference.
                history=previous+r['recovery']+[r['trace'][0]]
                history[0]=dict(history[0],measured=history[1]['measured'])
                current=[dict(issued=r['origin'],measured=active[0]['measured'])]+active
                for i,w in enumerate(t['readout']['weights']):
                    axis=1+((i+1)%3 if role=='rotated' else i)
                    A,b=batch(history,axis)
                    C,d=batch(current,i+1)
                    f=float(role!='reset')
                    value=np.linalg.solve(.25*np.eye(8)+f*A+C,.25*prior+f*b+d)
                    np.testing.assert_allclose(value,w,rtol=0,atol=1e-10)
                scored+=1
    assert scored==4*23


def test_replay_scores_and_broken_association():
    d=json.loads((study.ROOT/'results.json').read_text())
    for g in range(4):
        p=study.path(g)
        assert sha256(p.read_bytes()).hexdigest()==d['hashes'][str(p)]
    assert all(d[k]==v for k,v in audit.grade(d['groups'],d['waits']).items())
    assert d['effects']['carry']['reset']['net']==0
    assert d['effects']['return']['reset']['net']==2
    assert all(not v['behavior'] and v['held_ok'] for v in d['tests'].values())
    assert all(len(r)==24 for r in d['groups'].values())
