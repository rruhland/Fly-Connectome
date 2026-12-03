import numpy as np
from collections import Counter

from scripts.experimental import tt431_reward_feedback as t


def test_seeded_training_validation_and_full_game_ids_are_disjoint():
    p=t.seal();g=p['source_roles'];assert [len(g[k]) for k in ('train','validate')]==[12,6]
    a=[x for v in g.values() for x in v];h=p['held']['assessment']
    assert len({x['id'] for x in a+h})==34
    assert len({x['input_sha256'] for x in a})==18
    assert Counter((x['archive_paid'],bool(x['leg'])) for x in g['train'])=={
        (True,False):3,(True,True):3,(False,False):3,(False,True):3}
    assert all(x['id']%16==10 for x in h)
    assert all(t.can_latch(x['optical']) and t.family(x['optical'])>.82 for x in a)


def test_zero_map_is_same_signed_reference_on_public_record():
    d=t._read(t.source.ARCHIVE);a=t.Feedback();b=t.source.earlier.Carried(t.source.BASE)
    storage=d['rows'][0]['tt386']['sensor']
    strides=np.r_[np.repeat(t.D.STRIDE,5),.1];lo=np.full(6,-10.);hi=np.full(6,10.)
    for _,x,q,ref,_ in storage[:155]:
        x=None if x is None else np.asarray(x);q=np.asarray(q);ref=np.asarray(ref)
        assert np.array_equal(a.command(x,q,ref,strides,lo,hi)[0],b.command(x,q,ref,strides,lo,hi)[0])
    assert not a.delta


def test_depth_feedback_alters_early_and_late_actions_and_returns_to_base():
    w=np.zeros(t.SHAPE);w[0,0]=.40;w[2,0]=-.40
    a=t.Feedback(w);b=t.Feedback();q=a.home;strides=np.r_[np.repeat(t.D.STRIDE,5),.1]
    x=np.array([0.,-.66,.84,.1,-3.8,1.8]);lo=np.full(6,-10.);hi=np.full(6,10.)
    d=[]
    for y in (-.66,-.78,-1.12,-1.47,-1.65):
        x[1]=y
        a0=a.command(x,q,q,strides,lo,hi)[0]
        b0=b.command(x,q,q,strides,lo,hi)[0]
        d.append(a0[0]-b0[0])
    assert d[1]>.10 and d[3]<-.10
    x[4]=2.
    assert np.array_equal(a.command(x,q,q,strides,lo,hi)[0],b.command(x,q,q,strides,lo,hi)[0])


def test_reward_and_protection_use_real_power_before_optical_progress():
    def outcome(p,a,o):return dict(paid=p,answer=a,optical_credit=o,censored=False)
    old=[outcome(True,True,0.),outcome(False,False,1.)]
    exact=[outcome(True,True,0.),outcome(True,True,0.)]
    bad=[outcome(False,False,1.),outcome(True,True,1.)]
    assert t.verify(old,exact)['eligible']
    assert not t.verify(old,bad)['eligible']
    assert t.score(exact[1],old[1])>1.
    assert t.score(bad[0],old[0])<-1.
