from collections import Counter

import numpy as np

from scripts.experimental import tt433_seed_isolation as isolate, tt433_local_seed_learning as t


def test_one_point_switches_use_the_original_physical_receipts():
    p=isolate.seal();d=isolate._read(isolate.ROOT/'isolation-results.json')
    assert d['protocol']==isolate._hash(isolate.PLAN)
    assert {k:[q['own'] for q in i['rows']] for k,i in d['seed_roles'].items()}=={'5':[2,0],'6':[3,0]}
    for _,o in d['seed_roles'].items():
        assert o['rows'][0]['switch_tick']>0
        assert o['rows'][1]['switch_tick'] is None
        assert [e['role'] for e in o['rows']]==p['roles']


def test_enrollment_and_deployment_use_separate_release_groups():
    p=t.seal(); roles=[r['assessment'] for r in p['decks'].values()]
    a=[m['id'] for d in roles for m in d]
    assert sorted(map(len,roles))==[12,16,32]
    assert len(set(a))==len(a)==60
    s=[m[k] for d in roles for m in d for k in ('seed','reply_seed')]
    assert len(set(s))==len(s)
    assert all(i%16==10 for i in a)


def test_continuous_local_rule_abstains_on_no_evidence_far_away_or_loo():
    z=np.zeros(12);near=np.r_[.1,np.zeros(11)];far=np.r_[3.,np.zeros(11)]
    items=[dict(id=10,key=z.tolist(),signed=1.75,gain=True),
           dict(id=11,key=near.tolist(),signed=1.50,gain=True),
           dict(id=12,key=far.tolist(),signed=-1.30,gain=False)]
    g=t.Gate(items)
    assert g(z)>.90 and g(far)==0.
    assert t.Gate(items[:1])(z,except_id=10)==0.
    assert not t.Gate([])(z)
    v=np.array([g(np.r_[x,np.zeros(11)]) for x in np.linspace(0,2,101)])
    assert max(np.abs(np.diff(v)))<.12


def test_matched_return_progress_never_credits_geometry():
    a=dict(paid=False,answer=False,powered=0,own=0,actual_touch=dict(fake=1))
    b=dict(a,paid=True,own=1)
    c=dict(b,answer=True,powered=1)
    d=dict(c,own=3,powered=3)
    assert t.case_reward(a)==0 and t.case_reward(a)<t.case_reward(b)<t.case_reward(c)<t.case_reward(d)
