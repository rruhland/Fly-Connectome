import pytest

from scripts.experimental import tt282_delayed_wing_choices as t
from scripts.experimental.tt4_transfer_trial import _read


@pytest.mark.parametrize('bits,terminal,capped,want,reason',[
    ([1],True,False,None,'no_first_delivery'),
    ([1,-1],True,False,None,'first_not_paid'),
    ([1,-1,1],True,False,None,'missing_second_delivery'),
    ([1,-1,1,-1],False,True,None,'second_unresolved'),
    ([1,-1,1,-1],True,False,False,'next_missed'),
    ([1,-1,1,-1,1],False,False,True,'next_paid'),
])
def test_public_labels_never_negatively_credit_missing_or_unresolved_far2(bits,terminal,capped,want,reason):
    e=t.Episode(t.Selector(),False)
    e.receive(bits,terminal,capped)
    outcome=e.outcome()
    assert outcome['next_own'] is want and outcome['reason']==reason


def test_balanced_public_exploration_does_not_prefer_no_reply():
    m=t.Selector()
    key='right'
    seen=[]
    for _ in range(8):
        choice,phase=m.choose(key)
        assert phase=='forced_balanced'
        seen.append(choice)
        m.update({'context':key,'role':choice},dict(first_own=True,second_far=False,next_own=None))
    assert all(seen[i:i+4].count('dose12')==2 for i in (0,4))
    assert all(r['resolved']==r['next']==0 for r in m.stats[key].values())
    assert all(r['n']==r['first']==4 for r in m.stats[key].values())


def test_public_wing_choice_is_one_first_context_until_own_pay():
    import numpy as np
    e=t.Episode(t.Selector(),False)
    right=np.array([.28,-.5,1.,.15,-3.,0.])
    left=np.array([-.28,-.5,1.,-.15,-3.,0.])
    choice=e.gate(60,right)
    assert choice in t.OPTIONS and e.choice['context']=='right'
    e.receive([-1],False,False)
    assert e.gate(66,left)==choice and e.choice['context']=='right'
    e.receive([1],False,False)
    assert e.gate(130,left)=='incumbent'


def test_rosters_distinct_and_public_cap_respected():
    p=_read(t.PLAN)
    seen=set()
    for c in p['assessment']:
        assert c['id'] not in seen
        seen.add(c['id'])
    assert len(seen)==24
    draws={c[k] for c in p['assessment'] for k in ('seed','reply_seed')}
    assert len(draws)==48
    assert p['paired']['assessment']==p['assessment'][:12]
    assert p['cap']==4
    assert not set(seen)&{8129,3361}


def test_archived_reception_gain_and_sparse_delayed_comparison():
    q=_read(t.RESULTS)
    s=q['paired_summary']
    assert s['exact_actual_first']==10 and s['no_first_delivery']==2
    assert s['eligible']==6 and s['changed_issued_commands']==[7113,4227]
    assert s['first_pay_counts']==s['second_pay_counts']==[6,7]
    assert s['first_pay_gains']==[4227] and s['first_pay_losses']==[]
    assert s['both_legal_changed_first_flight']==[]
    assert q['no_confirmation_authorized'] and q['resolved_coverage_by_public_context']=={'left':False,'right':False}
    assert sum(v['next_paid'] for v in q['pilot'].values())==11
    assert q['totals']['mixed']['paid_then_no_second']==0
    assert q['totals']['mixed']['far_fault_after_paddle_contact']==0
    v=_read(t.ROOT/'native-witness.json')
    assert v['case']==4227 and len({r['incoming'] for r in v['rows']})==1
    assert [r['own'] for r in v['rows']]==[0,2]
    assert [r['returns'] for r in v['rows']]==[1,4]
    assert all(not r['clearance']['penetration_samples'] for r in v['rows'])
