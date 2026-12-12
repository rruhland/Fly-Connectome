from pathlib import Path

import numpy as np

from scripts.experimental import tt1230_rebound_normal as pilot
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_rebound_derivative_and_public_gate():
    v = np.array([.6,-4.,1.])
    n = np.array([0.,.8,.6])
    e = .77
    out, slope = pilot.rebound(v,n,e)
    blade = np.array([0.,1.,.5])
    np.testing.assert_allclose((out-blade)@n, -e*((v-blade)@n))
    for d in np.eye(3)*1.e-5:
        up = pilot.rebound(v,n+d,e)[0]
        down = pilot.rebound(v,n-d,e)[0]
        np.testing.assert_allclose((up-down)/2, slope@d,atol=1.e-12)
    assert pilot.eligible([0.,-1.,.95,0.,-3.8,1.])
    assert not pilot.eligible(None)
    assert not pilot.eligible([0.,-1.,.96,0.,-4.,1.])
    assert not pilot.eligible([0.,-1.,.90,0.,4.,1.])


def test_paired_archives_and_public_reconstruction():
    p = _read(pilot.PLAN)
    z = _read(pilot.ROOT/'summary.json')
    source = _read(pilot.replay.PLAN)
    for plan in (p,source):
        assert all(_hash(Path(f))==h for f,h in plan['pins'].items())
    assert z['protocol']==_hash(pilot.PLAN)
    m = pilot.T.motor('prior')
    m.correction = pilot.Correction(m.limits,m.actor.gain)
    scores = {1189:[],1187:[]}
    delta = []
    active = []
    for i,r in enumerate(source['rows']):
        g = _read(Path(r['path']))
        pt = g['points'][r['j']]
        w = pt['windows'][r['k']]
        assert r['k']>0
        if len(w['ticks'])<=pilot.AT or not pilot.eligible(w['ticks'][pilot.AT]['x']):
            scores[r['panel']].append([r['paid']]*2)
            continue
        active.append(i)
        path = pilot.path(i)
        assert z['files'][path.name]==_hash(path)
        pair = _read(path)
        assert pair['row']==i and pair['protocol']==z['protocol']
        old,new = pair['base'],pair['test']
        assert old['legal']==r['paid'] and old['contact']==r['contact'] and old['exit']==r['exit']
        assert new['observed'][:pilot.AT+1]==old['observed'][:pilot.AT+1]==w['ticks'][:pilot.AT+1]
        assert new['tape'][:pilot.AT]==old['tape'][:pilot.AT]
        if old['exit'] is not None and new['exit'] is not None:
            delta.append(new['exit']-old['exit'])
        scores[r['panel']].append([old['legal'],new['legal']])
        for branch,cls in ((old,pilot.T.Select),(new,pilot.Select)):
            m.pre = w['pre']
            move = cls(m,pilot.memory(g,r))
            prev = np.asarray(m.pre[-1]['q'])
            tape = np.asarray(branch['tape'])
            assert np.max(abs(tape))<=.8 and not np.any(tape[:,5])
            for j,tick in enumerate(branch['observed']):
                x = None if tick['x'] is None else np.array(tick['x'])
                if x is not None and x[4]>.85:
                    assert not np.any(tape[j:])
                    break
                q = np.asarray(tick['q'])
                u = move.step(j,x,q,prev,np.asarray(tick['ref']),m.limits)
                np.testing.assert_array_equal(u,tape[j])
                prev = q
            if branch is new:
                assert move.note==new['note']
    assert active==p['active'] and len(active)==len(z['files'])
    assert z['pairs']==len(delta) and np.median(delta)==z['median_delta']
    for result in z['results']:
        x,y = np.array(scores[result['panel']]).T
        assert len(x)==result['n'] and [x.sum(),y.sum()]==result['legal']
        assert (~x&y).sum()==result['gains'] and (x&~y).sum()==result['losses']
    a,b = z['results']
    assert z['advance']==(a['gains']-a['losses']>=2 and a['losses']<=1
                          and b['gains']>=b['losses'] and z['median_delta']>0.)


def test_estimated_pose_before_first_contact():
    arm = pilot.bounce.A.Arm()
    diffs = []
    for name in _read(pilot.ROOT/'summary.json')['files']:
        pair = _read(pilot.ROOT/name)
        branches = (pair['base'],pair['test'])
        # Compare the last common pre-contact frame. The referee is used
        # here to select the analysis frame, never to choose a command.
        t = min(b['contact'] for b in branches)-1
        pose = arm.pose(np.array([b['observed'][t]['q'] for b in branches]))
        angle = np.degrees(np.arctan2(-pose[:,5],-pose[:,4]))
        diffs.append([angle[1]-angle[0],1000*(pose[1,2]-pose[0,2])])
    angle,height = np.array(diffs).T
    assert len(angle)==12 and np.all(angle<0.)
    np.testing.assert_allclose(np.median(angle),-1.78,atol=.01)
    np.testing.assert_allclose(np.median(height),6.3,atol=.1)
    np.testing.assert_allclose(max(height),40.5,atol=.1)
