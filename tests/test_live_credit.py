from types import SimpleNamespace
import numpy as np
from scripts.continual import live_credit as live


def test_direction_uses_information_from_all_available_labels():
    p = SimpleNamespace(track=[])
    stream = live.Stream(p)
    control = live.study.separation.policy.Stream('empirical')
    rng = np.random.default_rng(362)
    for n in range(1,21):
        f,d,y = rng.normal(size=6),rng.normal(size=(6,2)),rng.normal(size=6)
        stream.write(f,d,y,None)
        control.write(f,d,y,None)
        assert stream.memory.n==n
        np.testing.assert_allclose(stream.read(f,d)[1],control.read(f,d)[1])


def test_one_big_revision_has_partial_credit():
    p = SimpleNamespace(track=[[-.306,.15,1.075,-.215,-1.913,.279],
                               [-.302,.009,1.049,-.065,-4.559,-.417],
                               [-.303,-.067,1.041,-.065,-4.534,-.578]])
    stream = live.Stream(p)
    revision = live.study.separation.transient(p.track)
    assert np.linalg.norm(revision)>1
    f,d = np.zeros(6),np.column_stack([revision,[0.,1.,0.,0.,0.,0.]])
    control = live.study.separation.policy.Stream('empirical')
    for model in (stream,control):
        model.write(f,d,revision,None)
    assert 0<stream.read(f,d)[1][0]<control.read(f,d)[1][0]


def test_active_credit_results():
    from scripts.continual import live_credit_score as score
    assert score.report()==live._read(live.ROOT/'results.json')


def test_rally_losses_include_opponent_restarts():
    from scripts.continual import rally_losses as attrition
    d = attrition.report()
    saved = live._read(attrition.ROOT/'results.json.gz')
    del d['cpu'],saved['cpu']
    assert d==saved
    for k,v in d['rows'].items():
        current = [r for r in v if r['number']==1]
        assert len(current)==len({r['start'] for r in v})==24
        assert sum(not r['legal'] for r in v)==24
        assert d['scores'][k]['later']['n']==sum(r['legal'] for r in v)
