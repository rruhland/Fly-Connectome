from collections import Counter

import numpy as np

from scripts.experimental import tt479_rally_choice as t, tt479_rally_readout as p
from scripts.experimental.tt4_transfer_trial import _hash, _read
from scripts.experimental.tt_rally_credit import rally_outcomes


def reply(legal, powered=False, winner=False):
    return dict(reward=float(legal), legal=bool(legal), powered=powered, won_on_return=winner)


def sample(i, have, new, key=None):
    return dict(id=i, key=np.zeros(15) if key is None else key,
                roles=[[reply(j) for j in have], [reply(j) for j in new]])


def test_both_first_returns_can_pay_but_credited_continuation_differs():
    v=sample(1,[1,1,1,1,0],[1,0]);scores,d=p.targets(v)
    assert scores[0]['first']==scores[1]['first']==1 and d < -1.
    assert p.outcome([reply(1,winner=True)])['utility']==1.
    assert p.outcome([reply(1,powered=True)])['utility']==1.
    assert p.targets(sample(2,[1],[0]))[1]<-1.


def test_decision_has_public_support_and_keeps_trusted_outside_it():
    known=np.zeros(15);far=np.full(15,3.)
    s=[sample(i,[0],[1,1,0],key=known) for i in range(5)]
    frozen=p.Readout(p.learn(s));assert frozen(known)[0]
    assert not frozen(far)[0]
    assert not p.Readout(p.learn([s[0],s[0],sample(9,[0],[0])]))(known)[0]
    bad=[sample(i+10,[1,1,1,1,1,0],[1,0],key=known) for i in range(5)]
    assert not p.Readout(p.learn([*s,*bad]))(known)[0]


def test_public_receive_rearms_only_on_new_apparent_approach():
    r=t.Receive();bp,_=t.p475.body();q=np.r_[bp.mean,0.];u=np.zeros(6)
    assert r.state(None,q,q,q,u) is None
    assert r.state([.1,-.8,1.1,0.,-3.,.2],q,q,q,u) is not None
    assert r.state([.1,-1.01,1.1,0.,-3.,.2],q,q,q,u) is None
    assert r.state([.1,-.9,1.1,0.,-3.,.2],q,q,q,u) is None
    assert r.n==1
    assert r.state([.1,-.65,1.1,0.,2.,.2],q,q,q,u) is None
    assert r.state([.1,-.9,1.1,0.,-3.,.2],q,q,q,u) is not None
    assert r.n==2


def test_no_measured_release_leakage_and_real_comparison_is_one_receive():
    d=t.seal();ids={k:{c['id'] for c in v['assessment']} for k,v in d['decks'].items()}
    disclosed={c['id'] for c in _read(t.BEFORE)['rounds']['transfer']['assessment']}
    assert not ids['held'] & (ids['practice']|disclosed)
    assert all(len(v)==24 for v in ids.values())
    if t.BRANCH.exists():
        a=_read(t.BRANCH)
        for q in a['rows']:
            v=[c for c in q['trial']['decision'] if c['chosen']];assert len(v)==1
            assert all(z['observable_index']==v[0]['observable_index'] for z in q['trial']['impulse'])
            assert len(q['prefix_reward'])==q['leg']
        if len(a['rows'])==len(t.cuts()['rows']):
            assert Counter(q['leg']>0 for q in a['rows'])[True]>=10


def test_fresh_completed_roles_have_real_stable_scoring_and_exact_phase_activation():
    if not t.ASSESS.exists():return
    a=_read(t.ASSESS);d=t.seal()['decks']['held']['assessment'];cores={x['id'] for x in d}
    assert a['source']==_hash(t.MODEL) and a['plan']==_hash(t.PLAN)
    for r in a['rows']:
        g=r['game'];role=r['role'];C=r['id'];
        assert C in cores and g['state']=='point'
        assert len(g['placements']['delivered'])==g['far']
        assert [q['near_landed'] for q in g['placements']['delivered']]==[q['legal'] for q in rally_outcomes(g['events'])]
        if role=='trusted':assert g['impulse']==[]
        if role=='adaptive':
            chosen={x['observable_index'] for x in g['decision'] if x['chosen']}
            assert all(x['observable_index'] in chosen for x in g['impulse'])
    if len(a['rows'])==len(d)*3:
        assert Counter(r['role'] for r in a['rows'])=={k:len(d) for k in t.ROLES}
    if p.RESULT.exists():
        v=_read(p.RESULT)['comparisons']['always']['actual_exact']
        assert sum(v.get('initial_pay_'+k,0) for k in ('00','01','10','11'))==23
        assert v['initial_pay_10']==1 and v['initial_answer_10']==2
