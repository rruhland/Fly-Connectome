import json
from collections import Counter
from scripts.continual import delayed_timing as study


def test_rosters_and_saved_scores():
    result=json.loads((study.ROOT/'results.json').read_text())
    assert result.pop('counterbalanced')==study.report(True)
    assert result==study.report()
    for history in study.histories(True):
        assert len(set(r['seed'] for r in history))==12
        assert list(Counter((r['mode'],r['level']) for r in history).values())==[3]*4


def test_no_future_teaching():
    for history in study.histories():
        m=study.Readout('online')
        for r in history:
            import copy
            prefix=copy.deepcopy(m)
            p=m.episode(study.stream(r))
            assert p==prefix.episode(x for x in study.stream(r) if x[0]<=p['at'])
            assert m.updates>=p['updates']
