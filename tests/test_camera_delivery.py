import json
from scripts.continual import camera_delivery_score as audit


def test_only_first_upward_mark_affected():
    for i in range(4):
        original=audit.sim.play.read(audit.study.path('original',i))
        for kind in audit.study.MODES:
            rows=audit.sim.play.read(audit.study.path(kind,i))
            for r,b in zip(rows,original,strict=True):
                assert audit.verify_marks(r,b,kind)==(r['level'] is not None and kind!='cadence')


def test_preserve_failed_release_and_missing_evidence():
    d=json.loads((audit.study.ROOT/'results.json').read_text())
    for k,g in d['groups'].items():
        assert len(g)==24 and audit.summary(g)==d['scores'][k]
    assert d['scores']['cadence']['misses']==1
    assert d['scores']['missing']['2']['timely']==0
