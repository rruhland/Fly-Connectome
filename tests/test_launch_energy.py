import json
from unittest.mock import patch
from scripts.continual import launch_energy_score as score, strike_margin as cap


def test_paired_releases():
    data=json.loads((score.sim.ROOT/'results.json').read_text())
    groups,hashes=score.records(False)
    assert all(len(items)==16 for items in groups.values())
    assert dict(score.score(groups),hashes=hashes)==data
    assert data['effects']['second-low']['passed']
    assert data['effects']['second-low']['pair_losses']==0


def test_impulse_only_changes_vertical():
    sim=score.sim
    groups,_=score.records(False)
    with sim.play.engine(sim.SCRIPT) as engine:
        for k in ('second','later','both'):
            r=groups[k][0]
            with patch.object(sim.play.desk,'World',sim.law(k)),patch.object(sim.motor.long_offer,'LAST',59):
                score.audit.verify(r,engine)
        for i in (0,1):
            # An independent full high restitution world must agree in z at
            # hit two before the pure vertical intervention diverges in x/y.
            r=groups['low'][i]
            w=sim.old.study.change.law(.84)(sim.motor.prior.rig_for(r['mode'],r['flex'])[0],r['seed'],'drop')
            if r['swap']:
                w.flex.omega*=1.27
            step=sim.motor.prior.exchange(engine,r['sign'],r['swap'])
            for t in r['trace']:
                out=step('gradual' if t['i']==-15 else None,t['obs'])
                w.advance(t['i'],out['steps'])
                if len(w.hits)==2:
                    break
            v=groups['second'][i]['contacts'][1]['outgoing']
            assert abs(v[2]-w.hits[1]['outgoing'][2])<1.e-10
            assert v[:2]==r['contacts'][1]['outgoing'][:2]


def test_strike_margin():
    d=json.loads((cap.ROOT/'results.json').read_text())
    assert cap.report()==d
    for r in d['records']:
        assert r['actual']<=r['peak']+1e-7
        assert r['actual']<=r['ceiling']+1e-7 and r['ceiling']<=r['free']+1e-7
        assert r['later_motion']>r['later_write']>=r['first_obs']>0
