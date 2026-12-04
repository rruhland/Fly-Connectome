import numpy as np

from scripts.experimental import tt501_early_equilibrium as q
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_body_displacement_requires_a_current_optical_inbound_approach():
    p=q.arr(_read(q.stock.source.PLAN)['ready']);x=q.arr([.25,-.65,1.15,0.,-4.,0.]);
    assert q.phase(-.65)>.9 and not q.phase(-1.42)
    a,e=q.displaced(x,p,p,1);b,f=q.displaced(x,p,p,0)
    assert e[0]>0 and f[0]<0 and np.max(abs(b-a))>.2
    assert np.count_nonzero(abs(a-p)>.01)>=2
    assert np.max(abs(a-p))<=.6+1.e-10
    late=x.copy();late[1]=-1.48
    exit=x.copy();exit[4]=1.5
    assert q.displaced(late,p,p,1)[0] is p and q.displaced(exit,p,p,1)[0] is p
    assert q.displaced(x,p,p,-1)[0] is p


def test_actual_earned_return_and_retention_change_ordinal_mode_learning():
    key=np.zeros(14)
    actual=dict(key=key,utility=[0.,1.,-1.,.34],new_legal=[0.,1.,0.,0.],lost_legal=[0.,0.,1.,0.]);
    assert q.reader(key,dict(examples=[actual]))==1
    assert q.reader(4.+key,dict(examples=[actual]))==-1
    negative=dict(key=key,utility=[0.,-1.,0.,0.],new_legal=[0.,0.,0.,0.],lost_legal=[0.,1.,0.,0.]);
    assert q.reader(key,dict(examples=[actual,negative]))==-1


def test_protocol_nonoverlap_and_every_actual_candidate_has_protected_counterfactuals():
    if not q.PLAN.exists():return
    plan=q.seal();a,b=[{v['id'] for v in plan[k]} for k in ('practice','held')]
    assert not a&b and len(b)==16 and all(i%16==4 for i in b)
    assert sum(v['paid'] for v in plan['practice'])==4
    if not q.GRADE.exists():return
    g=_read(q.GRADE);assert g['plan']==_hash(q.PLAN) and g['actual']==_hash(q.BRANCH)
    assert sum(s['total'] for s in g['proposal_counts'].values())==g['eligible']*4
    assert sum(v['raw']['legal'] and not v['chosen']['legal'] for v in g['decisions'])==g['counts']['lost']
    if g['advance']:assert g['counts']['powered_gain']>=2 and g['counts']['lost']==0
    else:assert not q.FIT.exists()


def test_native_witness_is_real_old_fault_to_new_answer_not_later_identity():
    f=q.ROOT/'native-witness.json'
    if not f.exists():return
    s=_read(f);v=s['comparison'];
    assert s['clear'] and v['id']==12725 and v['leg']==7
    assert not v['baseline']['legal'] and v['candidate']['powered']
    assert v['latest_to_actual_impact']>4.
    assert [s['verification'][r]['stats']['answered'] for r in ('stock','early')]==[7,13]
    assert not q.EXAM.exists()
