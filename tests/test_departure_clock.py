from hashlib import sha256
import json
import numpy as np
from scripts.continual import departure_clock_score as audit, third_speed as speed
from test_tool_update import fit,TICK

study=audit.study


def test_clock_reconstructed_from_raw_marks_and_encoders():
    gravity=-json.loads(study.Path('artifacts/cl666_motion_frame/results.json').read_text())['symmetric'][0][3]
    count=0
    for g in range(4):
        rows=iter(audit.previous.sim.play.read(study.path(g)))
        for parent,*_ in audit.previous.base.cases(g):
            A,b=fit(parent,0)
            coeff=np.linalg.solve(A,b)
            for role in study.ROLES:
                r=next(rows)
                if role!='departure':
                    continue
                q=np.array([v['measured'][1:4] for v in r['trace']])
                z=(np.rint(q/TICK)*TICK-r['origin'][1:4])@(speed.LEVER*1000)
                for i,v in enumerate(r['trace']):
                    c=v['effect']['cue']
                    if not c or abs(c['at']-v['i']/30-.5)>1e-8:
                        continue
                    j=c['index']
                    assert 1<=j<i
                    dz=np.diff(z[:i+1],prepend=z[0])
                    h=z[:i+1]+np.convolve(dz,coeff)[:i+1]
                    estimate=.015*(h[j+1]-h[j-1])
                    proposal=c['rawTime']+2*(1+c['ratio'])*(estimate-c['speed'])/gravity
                    expected=proposal if 0<proposal-c['at']<14/30 else c['rawTime']
                    np.testing.assert_allclose([c['bladeSpeed'],c['time']],[estimate,expected],atol=1e-10,rtol=0)
                    count+=1
    assert count>=21


def test_paired_change_and_scoring():
    d=json.loads((study.ROOT/'results.json').read_text())
    assert all(sha256(study.Path(p).read_bytes()).hexdigest()==digest for p,digest in d['hashes'].items())
    assert all(d[k]==v for k,v in audit.grade(d['groups'],d['waits']).items())
    assert d['timing']['departure']['improved']==19
    assert d['effects']['carry']['net']==2 and d['motion'] and not d['behavior']
    for g in range(4):
        rows=iter(audit.previous.sim.play.read(study.path(g)))
        for a in audit.previous.sim.play.read(audit.previous.base.path(g)):
            if a['role']=='carry':
                for role in study.ROLES:
                    r=next(rows)
                    assert r['seed']==a['seed'] and r['role']==role
                    study.check(r,a)
