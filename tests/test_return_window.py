import numpy as np

from scripts.continual import return_window as study,reference_drift as drift
from scripts.continual import encoder_anchor as anchor


def test_next_cue_time_cannot_enter_prediction():
    d = study.worker._read(study.ROOT/'results.json')
    for k,rows in d['rows'].items():
        assert study.grade(rows)==d['scores'][k]
        before = study.forecast(d['practice'],rows[:8])
        after = study.forecast(d['practice'],rows[:7]+[dict(rows[7],window=9999)])
        assert [v['prediction'] for v in before]==[v['prediction'] for v in after]
        assert before[0]['prediction']['cold']==0.


def test_drift_classification_and_early_warnings():
    d = study.worker._read(drift.ROOT/'results.json')
    for k,rows in d['rows'].items():
        values = drift.grade(rows)
        assert values==d['scores'][k]
        assert values['mistaken']==values['stable']
    q = np.tile(np.deg2rad([0.,2.,0.]),(18,1))
    center = np.zeros_like(q)
    home = center[0]
    assert drift.warnings(q,home,center)==11
    assert drift.warnings(q[:11],home,center) is None
    assert drift.warnings(q,home,q) is None


def test_reference_anchor_starts_after_observed_hold_and_preserves_offset():
    home = np.zeros(5)
    a = anchor.Anchor(home)
    assert a.correction(home,home,home,False,home[1:4]) is None
    q = np.deg2rad([0.,2.,-1.,0.,0.])
    for _ in range(11):
        assert a.correction(q,home,home,True,home[1:4]) is None
    move = [a.correction(q,home,home,True,home[1:4]) for _ in range(6)]
    np.testing.assert_allclose(np.sum(move,axis=0),anchor.live.base.encoder(q[1:4]))
    assert a.correction(q,home,home,True,home[1:4]) is None
    for _ in range(20):
        assert a.correction(q,home,home,False,home[1:4]) is None
        assert a.correction(q,home,q,True,home[1:4]) is None


def test_anchor_screen_checks_task_loss_and_matching_prefix():
    d = study.worker._read(anchor.ROOT/'results.json')
    for a,b in [('anchored','current'),('remembered','recent')]:
        x,y = (d['summaries'][k] for k in (a,b))
        assert drift.grade(x['cues'])==x['drift']
        c = d['contrasts'][a+'_'+b]
        assert c['checks']['fewer'] and not c['passed']
        assert c['delta']==x['total']-y['total']
        changed = [r for r in c['rows'] if r['first_exact'] is not None]
        assert changed[0]['next']['same']
        assert changed[0]['next']['new']['error']<changed[0]['next']['old']['error']
