import json
from scripts.continual import first_authority as study


def test_receipt_requires_all_contributing_marks():
    d=[dict(gate=dict(stamp=.1,verified=False),wrist={'stamp':.11}),
       dict(gate=dict(stamp=.12,verified=True,read=.15),wrist={'stamp':.14})]
    assert study.available(d[:1])==(None,None)
    assert study.available(d)==(.15,.14100000000000001)
    d[1]['wrist']=None
    assert study.available(d)==(.15,.129)


def test_scores_reproduce_and_time_consistent():
    data=json.loads((study.ROOT/'results.json').read_text())
    assert data==study.report()
    assert len({r['seed'] for r in data['records']})==28
    for r in data['records']:
        c=r['clocks']
        assert c['decision']['ms']<=c['receipt']['ms']+1e-7
        if c['receipt']['ms']<32:
            assert c['receipt']['maximum']==0
        assert r['actual_mm_s']<=50


def test_zero_opportunity_before_actuator_delay():
    rig=study.room.old.rig_for('roll',False)[0]
    w=study.room.Account(rig,76901,'drop')
    for s in (False,True):
        assert study.peak(w,s,.031)==0
        assert study.peak(w,s,.033)>50
