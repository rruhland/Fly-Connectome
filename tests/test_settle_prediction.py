import numpy as np
from scripts.continual import settle_prediction as study,play_settling as play


def test_still_prediction_and_late_threshold_are_not_authority():
    taps = np.ones((3,8))/8
    params = dict(w=10.,d=1.,gain=.65)
    assert study.risk(np.zeros((31,3)),np.zeros((30,3)),taps,params)==0.
    record = dict(values=dict(a=[.51]*13,b=[.51]*12+[.5]))
    assert study.delay(record,'a') is None
    assert study.delay(record,'b')==12


def test_forecast_audit_includes_all_abstentions_and_null_trials():
    d = study.load(study.ROOT/'results.json',set())
    for part,n in zip(d['parts'].values(),(52,44),strict=True):
        rows = part['rows']
        assert len(rows)==n and study.grade(rows)==part['metrics']
        for r in rows:
            assert len(r['actual'])==13
            assert all(a['flag']==(a['path']>1 or a['speed']>50) for a in r['actual'])


def test_learning_excludes_current_play_and_reproduces_errors():
    d = study.load(play.ROOT/'results.json',set())
    part = d['parts']['nearest']
    records = study.sim.play.read(study.novel.run.path(0))[:4]
    first = part['rows'][0]['models']['initial']
    seq = play.history(records,first)
    for i,m in enumerate(seq):
        assert all(m[k]==part['rows'][i]['models'][k] for k in m)
    assert play.history(records[:-1]+[records[0]],first)==seq
    for v in d['parts'].values():
        assert play.grade(v['rows'])==v['metrics']
