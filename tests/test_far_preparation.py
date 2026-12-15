import numpy as np
from scripts.continual import far_preparation_score as audit


def test_late_and_early_prefix_and_reconstruction():
    r = audit.report()
    assert r==audit._read(audit.ROOT/'results.json')
    assert r['calls']==480 and not r['passed']
    for p in r['panels']:
        early = p['scores']['early']
        assert early['error']<p['scores']['late']['error']
        assert early['nominal']['total']<=p['scores']['scrambled']['nominal']['total']


def test_early_commands_do_not_depend_on_later_cue():
    with np.load(audit.ROOT/'trial-0.npz') as f:
        limits = f['limits']
    ref = np.zeros(6)
    a = np.array([.21,1.2,.5,.2,-3.,.7])
    b = np.array([-.09,1.1,.3,.3,-4.,.6])
    recorded = np.zeros((26,5))
    left,_ = audit.trial.prepare(ref,limits,recorded,15,a,a,b)
    right,_ = audit.trial.prepare(ref,limits,recorded,15,a,b,b)
    np.testing.assert_array_equal(left[:,:15],right[:,:15])
    np.testing.assert_array_equal(right[1,:15],recorded[:15])
    assert (left[2,:15]!=right[3,:15]).any()
    assert (left[:,15:]!=right[:,15:]).any()
