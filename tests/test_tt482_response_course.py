import numpy as np

from scripts.experimental import tt482_measured_actuation as plant
from scripts.experimental import tt482_response_course as t, tt482_response_search as s
from scripts.experimental.tt482_response_transfer import assigned
from scripts.experimental.tt482_response_witness import OUT
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_achieved_response_uses_matched_actual_rollouts_and_generalizes_by_release():
    p=_read(plant.PLANT)
    assert p['advance'] and p['releases']>=12
    for h in ('4','7'):
        z=p['scores'][h];assert z['rms']<z['zero'] and z['signed']>z['material']*.70
    b=np.array(p['B']);u=np.zeros((8,5));assert not plant.rollout(b,u).any()
    u[:3,2]=.3;q=plant.rollout(b,u);assert np.max(abs(q))>.001
    assert np.array_equal(-q,plant.rollout(b,-u))


def test_zero_arm_field_is_exact_and_search_coordinates_prefer_fault_and_use_public_state():
    d=s.subspace();u=np.asarray(d['matrix']);board,_=t.base.body();q=np.r_[board.mean,0.];b=board.predict(q)[0];
    x=np.r_[b[0]+.10,-.90,b[2]-.065,0.,-3.,.10];A=t.transform(x,q,q)
    assert A is not None and A.shape==(5,50) and np.array_equal(A@np.zeros(50),np.zeros(5))
    assert t.transform(None,q,q) is None
    x[4]=1.50;assert t.transform(x,q,q) is None
    assert u.shape==(50,3) and all(a>b for a,b in zip(d['fault']['rms'],d['paid']['rms']))


def test_actual_streak_transfer_is_separate_and_reissued_future_seed_keeps_opening_request():
    p=t.seal();existing=set()
    for k,d in p['rounds'].items():
        ids={r['id'] for r in d['assessment']};assert len(ids)==t.N[k] and not existing&ids;existing.update(ids)
    for extra,original in zip(p['extra_lotteries'],p['rounds']['practice']['assessment'],strict=False):
        assert extra['id']==original['id'] and extra['future_seed']!=original['reply_seed']
        assert t.draw(extra,0)==t.draw(original,0)
        assert any(t.draw(extra,j)!=t.draw(original,j) for j in range(1,4))
    a,x=assigned(p,0,0);b,y=assigned(p,0,1)
    assert a['id']==x['id'] and b['id']==y['id'] and a['id']!=b['id']
    assert s.utility(dict(own=1))==1.12 and s.utility(dict(own=0))==0.
    assert s.utility(dict(own=100))==s.utility(dict(own=10))


def test_measured_subspace_pins_unchanged_native_controls():
    p=_read(t.SUB)
    assert p['controls']==_hash(t.BASE) and p['rules']==_hash(s.RULE)
    if s.MODEL.exists():
        m=_read(s.MODEL);assert m['subspace']==_hash(t.SUB)
        assert m['advance']==bool(np.any(m['coordinates']))


def test_fresh_physical_rescue_and_induced_extension_are_not_conflated():
    if not OUT.exists():return
    fresh=_read(s.HELD);report=_read(s.REPORT);rescue=_read(t.ROOT/'independent-witness-7842.json');extension=_read(OUT)
    assert all(q['physical']==_hash(s.HELD) and q['all_clear'] for q in (rescue,extension))
    assert (extension['baseline'],extension['trained'])==(3,9) and (rescue['baseline'],rescue['trained'])==(0,4)
    assert extension['causal_comparison']['exact_new_legal']==[] and extension['causal_comparison']['matched_flight_prefix']==1
    r=rescue['causal_comparison']['exact_new_legal'];assert len(r)==1 and r[0]['leg']==0 and r[0]['answered']==[False,True]
    assert report['first_points']['actual_exact']['initial_pay_01']==1
    for q in report['comparison'].values():assert q['completed']==24 and q['official']['powered']==q['own']
    assert len(fresh['rows'])==48
