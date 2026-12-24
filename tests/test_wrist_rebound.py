import json
import numpy as np
from scripts.continual import wrist_rebound_score as audit

study=audit.study


def test_missing_measurements_and_camera_age():
    assert audit.wrist([])['missing']
    assert not audit.side([],[],[],[])['learned']
    t=np.arange(24)/30
    host=np.arange(-4,23)/30+.002
    y=np.sin(12*t)
    image=1.05*np.interp(host-.055,t,y)+3.
    d=audit.align(host,image,t,y)
    assert abs(d['age']-.055)<1.e-10 and abs(d['scale']-1.05)<1.e-10 and d['error']<1.e-10


def test_preparations_and_paired_switches():
    data=study.panel.sim.play.read(study.ROOT/'frames.json.gz')
    assert len(data['rows'])==24
    for g in range(6):
        base=[r for r in study.panel.sim.play.read(study.panel.path(g)) if r['role']=='body']
        for b,r in zip(base,data['rows'][4*g:4*g+4],strict=True):
            assert r['seed']==b['seed'] and r['origin']==b['prefix']['origin']
            q=np.array([t['measured'][1:4] for t in b['prefix']['prep']])
            np.testing.assert_array_equal(study.motion.native.logs.counts(q),r['q'])
            for k,marks in r['obs'].items():
                assert len(marks)==37 and marks[-1][0]<1.
                assert all(a[0]<b[0] for a,b in zip(marks,marks[1:]))
                same=r['obs']['side0' if k.startswith('side') else 'wrist00']
                assert marks[:8]==same[:8]
                if not any(r['origin']):
                    assert marks==same


def test_observation_scores():
    d=audit.report()
    assert d['counts']==json.loads((study.ROOT/'results.json').read_text())['counts']
    assert not d['passed']['wrist'] and not d['passed']['side']
    assert d['passed']['bank'] and d['passed']['joint']
    assert d['counts']['wrist']['01']['tilt']['positive']==12
