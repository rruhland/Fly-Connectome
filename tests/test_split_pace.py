import numpy as np

from scripts.continual import split_pace_score as score
from scripts.continual.split_pace_score import ROLES,ROOT,model,archive


def test_only_first_packet_controls_earlier_rates():
    rng = np.random.default_rng(1609)
    history = [(rng.normal(size=6),rng.normal(0.,.01,5)) for _ in range(36)]
    x = np.array([.1,.3,.9,.4,-3.,-.3])
    predicted = {k:model.intent(history,x,k) for k in ROLES}
    np.testing.assert_array_equal(predicted['lateral']+predicted['pitch'],predicted['full'])
    f = np.array([.1,1.,.4,.4,-3.,-.3])
    bank = (f+rng.normal(0.,.01,(32,6)),rng.normal(0.,.01,(32,11)),None)
    limits = np.array([[.08]*5,[-1.7]*5,[1.75]*5])
    ref = np.zeros(5)
    rev = dict(changed=True,length=3,delta=[.05]*6,gain=.5,weight=.6)
    for role,rate in predicted.items():
        def tape(key,lead,revision):
            return model.commands(bank,key,ref,limits,revision,lead,rate,role)
        a = tape(f,5,rev)
        b = tape(f+.01,18,dict(length=5,changed=False))
        np.testing.assert_array_equal(a[:5],b[:5])
        np.testing.assert_array_equal(a[:9],tape(f,5,dict(length=5,changed=False))[:9])
        assert np.max(abs(a))<=.8


def test_selection_needs_no_cue_or_transfer_outcomes():
    sample = dict(x=[.1,.2,.3,.4,-2.,-.6])
    y = [False]*len(ROLES)
    practice = [dict(sample,wins=[y]*3)]
    assert score.choices(practice,[sample])['paired']==[0]
    y[3] = True
    assert score.choices(practice,[sample])['paired']==[3]


def test_native_grades_and_first_packet_learner():
    data = archive.read(ROOT/'results.json')
    native = archive.read(ROOT/'trials.json.gz')
    for d in (native,data):
        assert all(archive.digest(k)==v for k,v in d['pins'].items())
    assert native['practice']==159
    assert len(native['rows'])==len(data['rows'])==228
    rows = data['rows']
    assert score.summarize(rows)==data['stats']['all']
    for raw,r in zip(native['rows'],rows,strict=True):
        assert score.compact(raw,r['wide'])==r
    if data['transfer'] is not None:
        assert score.uptake(rows[:113],rows[113:])==data['transfer']
