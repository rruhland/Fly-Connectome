from collections import Counter

import numpy as np

from scripts.experimental import tt475_impact_policy as t, tt475_impulse_learning as fit
from scripts.experimental.tt4_transfer_trial import _hash, _read
from scripts.experimental.tt475_effect_report import reporting_profile, summarize_scores, held


def test_scored_winners_and_observed_failures_are_not_confused():
    unknown=dict(status='no_confirmed_outward',crossings=[None,None],observed_forward_m=None)
    promising=dict(status='observed_outward',crossings=[[2,.05,1.24],[5,.04,1.40]],observed_forward_m=1.)
    winner=dict(actual=dict(reward=1.,powered=False),outgoing=unknown)
    failure=dict(actual=dict(reward=0.,powered=False),outgoing=promising)
    assert fit.value(winner,False)==1.0
    assert 0.<fit.value(failure,False)<.12
    assert fit.value(failure,True)<0.
    assert fit.quality(unknown)==0.


def test_current_observed_approach_only_and_physical_rails():
    b,_=t.body();q=np.r_[b.mean,0.];p=b.predict(q)[0];x=np.r_[0.,np.clip(p[1]+.44,-1.60,-.74),1.06,0.,-3.,.1]
    u=np.full(6,.71);ref=q.copy();stride=np.full(6,.12);lo=q-.08;hi=q+.09
    assert t.physical_rate(None,q,q,ref,u,stride,lo,hi,np.ones((2,3)))[0] is u
    v,info=t.physical_rate(x,q,q,ref,u,stride,lo,hi,np.ones((2,3)))
    assert info is not None and np.any(v!=u)
    assert np.all((ref+stride*v<=hi)&(ref+stride*v>=lo))
    assert v[5]==u[5] and np.max(np.abs(v[:5]-u[:5]))<=t.MAX_RATE
    x[4]=1.2
    assert t.physical_rate(x,q,q,ref,u,stride,lo,hi,np.ones((2,3)))[0] is u


def test_immutable_protocol_and_physically_matched_practice():
    p=t.seal();fit.seal();a=_read(t.BASELINE);cuts=t.enroll()
    assert a['plan']==cuts['plan']==_hash(t.PLAN)
    assert cuts['archive']==_hash(t.BASELINE)
    ids={k:{z['id'] for z in b['assessment']} for k,b in p['rounds'].items()}
    assert len(ids['practice'])==24 and len(ids['transfer'])==16
    assert not ids['practice'] & ids['transfer']
    assert {x['id'] for x in cuts['cases']} <= ids['practice']
    assert len({x['id'] for x in cuts['cases']})==len(cuts['cases'])
    assert Counter(q['classification'] for q in cuts['cases'])==cuts['selected']
    s=summarize_scores(a['rows'])
    assert sum(s['own'])==s['counts']['own_return']
    assert s['counts']['own_return']==s['counts']['powered_return']+s['counts']['winning_return']


def test_rejected_automatic_transfer_does_not_touch_reserved_games():
    if not t.MODEL.exists():return
    policy=fit.derive()
    if not policy['requires_physical_retest']:
        assert fit.play([1], 'sense') is None and fit.play([1], 'held') is None
        assert not fit.WITNESS.exists() and not fit.EXAM.exists()


def test_no_playable_opening_is_not_a_failed_opening_or_later_request():
    if not fit.EXAM.exists():return
    a={(r['role'],r['id']):r['game'] for r in _read(fit.EXAM)['rows']}
    absent=reporting_profile(a['base',6600]); played=reporting_profile(a['base',9512]); win=reporting_profile(a['base',5048])
    assert absent['no_feed']==1 and absent['opening_fault']==0 and absent['eligible_far_fail']==0
    assert played['no_feed']==0 and played['opening_fault']==1 and played['eligible_far_fail']==0
    assert win['no_feed']==0 and win['opening_fault']==0 and win['eligible_far_fail']==1
    h=held(save=False)
    for i,k in enumerate(('base','learned')):
        c=h['physical'][k]['counts']
        assert c['no_opening']==2 and c['playable_opening']==14 and c['opening_fault']==(9,7)[i]
        assert c['opening_fault']+c['opening_legal']==c['playable_opening']
    assert h['paired']['actual_exact']['initial_answer_01']==4
