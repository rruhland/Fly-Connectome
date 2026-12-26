"""CL1454. Causality, coasting, optical error and archival checks."""
from hashlib import sha256
import json
from pathlib import Path

import pytest

from scripts.continual import departure_envelope as study


def sample(stamp, y=None, *, face=(320.,320.,76.)):
    mark = None if y is None else dict(y=y,z=.090,vz=.5)
    return dict(now=stamp,frames=[[stamp,face]],samples=[mark])


def observations(ys):
    return [sample(i*.030,y) for i,y in enumerate([None]*5+ys)]


def test_transient_alert_does_not_latch_before_renewal():
    obs = observations([.075,.09,.105,.090,.070])
    # Both see a large outward sequence. No inward intervention at the later write.
    alerts, starts = study.decisions(obs,{9},0.,1.,0)
    assert alerts==dict(fixed=6,envelope=7)
    assert starts==dict(fixed=9)
    # Eligibility at the peak changes the answer, without access to future marks.
    assert study.decisions(obs[:8],{7},0.,1.,0)[1]['envelope']==7
    assert study.decisions(obs,{7,9},0.,1.,0)[1]['envelope']==7


def test_offset_scaling_and_face_motion():
    for sign in (-1,1):
        obs = observations([sign*v for v in (.050,.055,.061)])
        _, starts = study.decisions(obs,{7},sign*.010,1.10,0)
        assert starts==dict(fixed=7)
        farther = observations([sign*v for v in (.055,.070,.085)])
        assert study.decisions(farther,{7},0.,1.,0)[1]['envelope']==7
        # Blade moves toward the apparent exit.
        farther[-1]['frames'][0][1]=(320.+sign*35.,320.,76.)
        assert study.decisions(farther,{7},0.,1.,0)[1]==dict(fixed=7)


def test_gap_age_order_and_missing_camera():
    obs = observations([.080,.095,.110])
    eye = study.Envelope()
    for item in obs:
        stamp,face = item['frames'][0]
        eye.add(stamp,face,item['samples'][0],item['now'])
    assert eye.ready(.260) and not eye.ready(.281)
    for t,now in ((.209,.240),(.260,.240)):
        with pytest.raises(ValueError):
            eye.add(t,face,None,now)
    eye.add(.241,None,None,.242)
    assert not eye.ready(.242)
    assert study.decisions(obs,{7},0.,1.,1)==({},{})
    assert 'envelope' not in study.decisions(obs,{7},0.,1.,3)[1]
    assert study.decisions(obs,set(),0.,1.,0)[1]=={}


def test_eligibility_after_second_forecast_and_expiry():
    def tick(now,n,at,active=True):
        e = dict(n=n,request=dict(time=at+.5))
        return dict(choice=active,started=True,stopped=not active,effect=e,obs=dict(now=now))
    trace = [tick(.1,1,.05),tick(.2,2,.25),tick(.3,2,.25),tick(.4,3,.50),tick(.5,3,.50,False)]
    assert study.eligibility(trace,False)=={2,3}


def test_position_and_velocity_limits():
    # Upper absolute and lower relative bounds on the same step.
    assert study.coast((33,-23,2),(25,-15,0),(10,10,-4))==(34,-24,2)
    assert study.coast((-33,23,4),(-25,15,11),(-10,-10,4))==(-34,24,1)


def test_powered_prefix_and_strict_future():
    cs = [dict(time=i*.1,speed=v,rise=.045) for i,v in enumerate((0.,.051,.050,.16))]
    assert study.grade(cs,[0.],0)['powered']==1
    assert study.grade(cs,[.1],0)['powered']==0
    assert study.grade(cs,[.1],0)['physical']==2


def test_preserved_results_and_exposures():
    report = json.loads((study.ROOT/'results.json').read_bytes())
    for path,expected in report['pins'].items():
        assert sha256(Path(path).read_bytes()).hexdigest()==expected
    assert not report['gate']
    assert len(report['exposures'])==4
    for history in report['stats'].values():
        for scenario in history['overall'].values():
            assert scenario['envelope']['eligible']['later']==0
    summary = report['stats'][study.PLAYERS[0]]['overall'][study.NOMINAL]
    assert [(summary[k]['change']['issued'],summary[k]['change']['measured'])
            for k in ('fixed','envelope')]==[(63,13),(36,6)]
