import numpy as np

from scripts.experimental import tt435_sequential_effects as t, tt435_encoder_compat as fix


def test_new_course_and_final_are_disjoint_and_independently_seeded():
    p=t.seal();all_=[r for v in p['decks'].values() for r in v['assessment']]
    assert len(all_)==28 and len({r['id'] for r in all_})==28
    s=[r[k] for r in all_ for k in ('seed','reply_seed')]
    assert len(s)==len(set(s))
    assert all(r['id']%16==10 for r in all_)


def test_missing_optical_flight_stays_missing_and_reward_stays_independent():
    assert t.measured(dict(crossings=[None,None],clock=None,observed_forward_m=None))==[None,None,None]
    known=t.measured(dict(crossings=[None,[22.,.12,1.08]],clock=18,observed_forward_m=.67))
    assert known==[1.08,4*t.MP.DT,.67]
    k=dict(paid=False,answer=False,optical=dict(crossings=[None,None],clock=None,observed_forward_m=.39))
    z=t.effect(np.zeros(12),np.zeros(t.t.SHAPE),k,k)
    assert not z['plus']['paid'] and z['plus']['departure']==[None,None,.39]


def test_archival_encoder_padding_changes_no_legacy_action_response():
    d=t.initial();b=d['body'];r=d['outcome']
    x=np.asarray(r[0]['key']);y=np.asarray(b[0]['key'])
    a,_=t.Effect(r,b).act(x,y);c,_=fix.Compatible(r,b).act(x,y)
    assert np.allclose(a,c,atol=1e-15,rtol=0.)
    assert np.array_equal(t.Effect([],[]).act(x,y)[0],np.zeros(5))


def test_current_joint_rails_allow_no_outward_request():
    d=t.initial(); b=d['body'];r=d['outcome'];n=fix.Compatible(r,b)
    q=np.asarray(b[0]['key']); k=np.asarray(r[0]['key'])
    control=n.act(k,q,base=np.zeros(5),rails=(np.zeros(5),np.zeros(5)))[0]
    assert np.array_equal(control,np.zeros(5))
