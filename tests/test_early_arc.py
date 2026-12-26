import json
import pytest
from scripts.continual import early_arc as study


def test_known_arc():
    pts = [(t,.01+.1*t,.026+t-4.905*t*t) for t in (.03,.06,.09)]
    for n in (2,3):
        p = study.project(study.fit(pts[:n]),.13,[0]*3,[0]*3)
        assert p['speed'] == pytest.approx(1.)
        assert p['when'] == pytest.approx(2/9.81-.04)
        assert p['offset'] == pytest.approx(.01+.1*2/9.81)


def test_public_prefix():
    def packets():
        for j,v in enumerate([-1,1,.8,.5]*3):
            yield j*.03,True,[0]*3,[0.]*3,[dict(t=.5+j*.03,z=.05,y=.0,vz=v)]
        raise AssertionError('read past decision')
    full = study.predict(packets())
    short = study.predict([p for i,p in zip(range(11),packets())])
    assert full[2]['2']==short[2]['2'] and '3' not in short[2]


def test_invalid_and_sparse():
    def packet(t,v):
        return (t,True,[0]*3,[0]*3,[dict(t=.5+t,z=.05,y=0.,vz=v)])
    assert '2' not in study.predict([packet(0,-1),packet(.03,1),packet(.13,.6)])[0]
    with pytest.raises(ValueError):
        study.predict([packet(0,-1),packet(0,1)])


def test_alert_without_pair_or_lead():
    def record(i,expected):
        p = dict(expected=expected,offset=.08)
        return dict(pair=False,seed=i,arc={'2':dict(read=.3,vy=.3,reference=p)})
    result = study.report([record(0,2),record(1,1)])
    assert result['public_alerts']==dict(all=[0],without_pair=1,on_touch=0)
    assert result['missing']==0 and result['no_pair']==2


def test_pins_and_scores():
    prior = json.loads((study.ROOT/'results.json').read_text())
    replay = study.run()
    assert prior.pop('cpu')>0 and replay.pop('cpu')>0
    assert prior==replay
