import numpy as np

from scripts.experimental import tt232_early_flow as flow


def packet(y, speed):
    return np.array([.0,y,1.09,.0,speed,.0])


def test_authority_starts_after_two_distinct_fresh_outward_observations():
    s = flow.Clock()
    assert not s.update(0,packet(.57,3.),0.)
    assert not s.update(2,packet(.62,3.),2*flow.DT)
    assert not s.update(3,packet(.67,3.),2*flow.DT)
    assert s.update(4,packet(.72,3.),4*flow.DT)
    assert not s.update(6,packet(.82,3.),6*flow.DT)
    assert not s.update(7,packet(.81,-3.),7*flow.DT)


def test_feedback_changes_only_mode_axes_and_releases_on_inward_observation():
    c = flow.Flow([0,0,.476,-1.,0],.22,np.zeros(6))
    q, ref, plain = np.zeros(6), np.zeros(6), np.arange(6.)*.02
    assert np.array_equal(c.step(2,packet(.62,3.),2*flow.DT,q,ref,plain,False),plain)
    y = c.step(4,packet(.72,3.),4*flow.DT,q,ref,plain,False)
    assert np.array_equal(y[[0,1,4,5]],plain[[0,1,4,5]])
    assert y[2] > 0 > y[3]
    q[3] = -.004
    assert np.array_equal(c.step(6,packet(.74,-3.),6*flow.DT,q,ref,plain,False),plain)
    assert c.receipts[0]['handoff']['reason'] == 'inbound'


def test_credit_indices_are_current_sent_reference_through_21_and_never_pre_anchor():
    stream = [(t, packet(.5 if t<22 else -.8,-2. if t<=39 else 3.)) for t in range(62)]
    _, anchors, windows = flow.credit(stream,54)
    assert anchors and all(i>=22 for i in anchors)
    assert all(i==v[0] and len(v)<=21 and v[-1]<=54 for i,v in zip(anchors,windows,strict=True))


def test_good_pulse_alone_no_promotion_without_two_releases_and_guard():
    def row(k,a,b):
        return dict(case=dict(id=k),pair=dict(shared_first_offer=True,paid=[a,b],answered=[a,b],
                    first_lead_ms=200.,early_encoder_authority_rad=.09))
    assert not flow.decide([row(1,False,True),row(2,True,True)])['study_reproduced']
    assert not flow.decide([row(1,False,True),row(2,False,True),row(3,True,False)])['study_reproduced']
    assert flow.decide([row(1,False,True),row(2,False,True),row(3,True,True)])['study_reproduced']
