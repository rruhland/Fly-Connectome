import numpy as np
from scripts.continual import midflight as m,midflight_score as study,timing_score as repeat
from scripts.continual import opening_limits as opening


def test_opening_ceiling_includes_unchosen_outcomes():
    data = opening._read(opening.ROOT/'results.json')
    assert all(opening.digest(p)==h for p,h in data['pins'].items())
    s = opening.summary(data['rows'])
    assert s==data['summary']
    assert s['ceiling']==s['stock']+s['rescued']==s['early']+s['displaced']


def test_correction_must_follow_descent_and_two_rising_packets():
    x = np.array([.0,-.75,.91,.5,-3.,-2.])
    y = x.copy()
    y[-1] = 2.
    assert m.cue([y,y]) is None
    assert m.cue([x,y,None,y]) is None
    assert m.cue([x,y,None,y,y,x])==4
    for i,v in ((1,-1.34),(4,.15)):
        z = y.copy()
        z[i] = v
        assert m.cue([x,y,z,y]) is None


def test_shift_only_clock_and_cancel_mirror():
    a,b = np.arange(6.),np.arange(6.)+1
    for sign in (1,-1):
        c = repeat.job.retime(a,b,sign)
        np.testing.assert_array_equal(c-a,[0,0,sign,0,0,0])
    np.testing.assert_array_equal(a,np.arange(6.))


def test_identical_prediction_preserves_suffix():
    model = m.motor.Motor(False)
    q = np.array([.1,.2,.1,0.,0.])
    packet = np.array([.08,.12,1.2,.45,-4.,-.85])
    tape,j,f = model.choose(packet,q,q)
    stride,lo,hi = model.limits[:,:5]
    ref = q.copy()
    for u in tape[:13]:
        ref = np.clip(ref+stride*u,lo,hi)
    new = m.revise(model.params,j,f,ref,13,len(tape))
    np.testing.assert_allclose(new,tape[13:],rtol=0.,atol=1.e-10)


def test_causal_choices_match_across_harnesses():
    player = m.motor.Motor(False)
    seen = 0
    for _,_,g in repeat.job.capture.entries(set()):
        a,b = m.History(),m.History()
        for p in g['points']:
            for k in range(1,len(p['windows'])):
                x,u = study.job.proposals(player,a,p,k)
                y,v = repeat.job.proposals(player,b,p,k)
                assert x['prior']==y['prior'] and x['decision']==y['decision']
                for role in ('stock','direct','online','reset','time'):
                    np.testing.assert_array_equal(u[study.ROLES.index(role)],v[repeat.ROLES.index(role)])
                seen += 1
    assert seen==29


def test_reconstruct_both_native_scores():
    for module in (study,repeat):
        assert module.report()==module._read(module.ROOT/'results.json')
