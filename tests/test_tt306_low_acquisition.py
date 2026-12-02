import numpy as np

from scripts.experimental import tt306_low_acquisition as exp, tt306_low_through as motion
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_hermite_propagates_nonzero_rates_at_both_endpoints():
    q=np.ones(5); v=np.arange(5.)
    for t,target,rate in ((0.,q,v),(.3,-q,-v)):
        x,u=motion.segment(q,v,-q,-v,t,.3)
        np.testing.assert_array_equal(x,target)
        np.testing.assert_array_equal(u,rate)


def test_dry_rehearsal_is_real_body_authority_not_a_scored_lesson():
    p=_read(motion.DRY); a=p['actual_rehearsals']
    assert p['code']==_hash(exp.Path(motion.__file__)) and len(a)==5
    assert p['pass_distinct_attained_authority'] and p['legal_reward_or_credit_count']==0
    assert sum(r['clearance']['samples'] for r in a)==1160
    assert all(not r['clearance']['penetration_samples'] and not r['learned_outcomes'] for r in a)
    c=np.asarray(p['contrast_rows_by_columns'])
    assert c[0,0]<-.008 and c[1,1]>.1 and c[0,1]==0.


def mock_observations(was_visible=True):
    rows=[]
    for i in range(2):
        for u,v in ((-1,-1),(-1,1),(1,-1),(1,1)):
            z=dict(outbound=[0.,2.9+1.5*v,2.8],signed_gap=.015+.02*u) if was_visible else {}
            rows.append(dict(tt306=dict(first=60,context=[-.185,1.025,-3.23,.285],level=[u,v],sign=[u,v],
                                        public_outcome=z,actual_first_paid=bool(i))))
    return rows


def test_update_uses_signed_observation_not_native_credit_and_stays_bounded():
    a=mock_observations(); y=exp.level_fit(a)
    assert y['center'][1]>0 and max(abs(v) for v in y['center'])<=.4
    for r in a:
        r['tt306']['actual_first_paid']=not r['tt306']['actual_first_paid']
    assert exp.level_fit(a)==y
    assert exp.level_fit(mock_observations(False))['center']==[0.,0.]


def test_rotated_assessment_does_not_borrow_practice_or_opponent_curriculum():
    p=exp.checked(); k=list(p['practice'])+list(p['assessment'])
    assert len(k)==20 and len({r['id'] for r in k})==20
    assert all(i['id']%16==14 for i in k)
    assert all('tt306_block' not in i for i in p['assessment'])
    assert len({exp.rotation.vector(r) for r in p['shots'].values()})==20
    assert len({r[s] for r in k for s in ('seed','reply_seed')})==40


def test_played_acquisition_did_not_pass_on_stock_fallbacks_or_optical_proxies():
    p=exp.checked(); g=_read(exp.GATE); d=_read(exp.TRAIN)
    assert d['cards']==p['practice'] and len(d['rows'])==12
    assert g['tape_sha256']==_hash(exp.TRAIN)
    assert (g['legit_opening_offers'],g['first_commits'],g['first_signed_outcomes'])==(12,9,9)
    assert g['scorable_opening']==4 and g['actuated_answered']==1 and not g['advance']
    assert sum(w['tt306']['first'] is not None for w in d['rows'][8:])==1
    assert g['learned_public_center']['center']==[-.4,-.4]
    a=[r for r in d['rows'] if r['tt306']['actual_first_authority'] and r['tt306']['actual_first_answered']]
    assert [(r['shot']['id'],r['score']['learner'],r['score']['opponent']) for r in a]==[(10126,30,31)]
    assert g['physical']['delivery']['far_failure_after_legal_feed']==0
