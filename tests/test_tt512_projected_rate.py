import numpy as np

from scripts.experimental import tt512_protected_capture as corpus
from scripts.experimental import tt512_projected_rate as t
from scripts.experimental.tt4_transfer_trial import _hash,_read


def synthetic(rows,delta):
    f=np.array(rows,dtype=float); n=len(f);a=np.zeros((n,6));d=np.tile(delta,(n,1));
    return dict(F=f,t=np.ones(n),D=d,R=a,base=a,rails=[np.ones(6),np.full(6,-3),np.full(6,3)])


def test_nonvacuous_nullspace_keeps_a_known_command_and_can_still_move():
    earned=synthetic([[.00,.1],[.25,.1]],[.3,-.2,0,0,0]);old=synthetic([[.56,.1]],[0]*5)
    p,d=t.model([earned],[old]);u,v=t.prediction(old,p['constrained']);u0,v0=t.prediction(old,p['unconstrained']);
    assert d['1']['rank']>0 and d['1']['free']>0
    assert np.array_equal(u,old['base']) and not np.array_equal(u0,old['base'])
    w,_=t.prediction(earned,p['constrained']);assert w[0,0]>.25
    outside=synthetic([[9.,3.]],[0]*5)
    x,dx=t.prediction(outside,p['constrained']);assert not dx.any() and np.array_equal(x,outside['base'])


def test_pinned_physical_sources_and_release_excluded_gate():
    if not t.OUT.exists():return
    s=_read(t.OUT);p=corpus.seal();assert s['protocol']==_hash(t.RULE) and s['tapes']==_hash(corpus.DATA)
    assert len({q['id'] for q in p['cases']})==15
    J=s['comparisons']['constrained'];U=s['comparisons']['unconstrained']
    assert sum(q['clocks'] for q in J['paid_protected'].values())==1115
    assert all(q['clocks']==q['exact_zero_rows'] for q in J['paid_protected'].values())
    assert sum(q['clocks']-q['exact_zero_rows'] for q in U['paid_protected'].values())==42
    assert all(x['advance'] for x in J['known_training'].values())
    assert all(not x['applied_nonzero'] for f in (J,U) for x in f['leave_release_out'].values())
    assert not s['advance'] and not t.MODEL.exists()


def test_reissue_backend_and_original_action_equality():
    if not corpus.DATA.exists():return
    d=_read(corpus.DATA);assert len(d['rows'])==24
    assert all(r['backend_calls']>0 and r['exact_baseline_error']==0. for r in d['rows'])
