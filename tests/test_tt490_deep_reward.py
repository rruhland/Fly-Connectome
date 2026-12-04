import numpy as np

from scripts.experimental import tt490_deep_reward as c, tt490_reward_fit as fit
from scripts.experimental import tt490_reward_transfer as t
from scripts.experimental.tt490_resume import NumericCounter
from scripts.experimental.tt4_transfer_trial import _hash,_read


def test_raw_absent_correction_reproduces_the_exact_old_deepfield_command():
    p=c.seal();old=c.raw.Player('raw');c.Actor.ACTIVE=[];c.Actor.READER=None;c.Actor.PULSE=None;new=c.Actor('raw')
    h=new.raw.home; f=np.full(6,.14); lo=h-.6;hi=h+.6;ref=h.copy()
    for x in (None,np.array([.07,-.61,1.16,.1,-3.2,.25]),np.array([.08,-.94,1.19,.1,-3.,.11]),None,
              np.array([.07,-.81,1.22,.1,3.1,.45])):
        z=old.command(x,h,ref,f,lo,hi);v=new.command(x,h,ref,f,lo,hi)
        assert np.array_equal(z,v)
        ref=np.clip(ref+v*f,lo,hi)
    assert not new.moves and new.calls==5


def test_reward_mixture_needs_acquisition_and_preserves_explicit_paid_anchors():
    a=np.zeros(13);b=np.full(13,.92);k=np.full(13,.20)
    r=dict(active=True,keys=[a,b],vectors=[[1,0],[0,1]],trusted=[a],hazards=[])
    f=fit.Response(r);assert np.array_equal(f(a),np.zeros(2));x=f(k);assert x[0]>0 and x[1]>0
    assert np.array_equal(f(np.full(13,3.2)),np.zeros(2))
    assert np.array_equal(fit.Response(dict(r,active=False))(k),np.zeros(2))


def test_fresh_release_splits_and_no_shape_selected_during_test():
    p=c.seal();seen=set()
    for k,d in p['rounds'].items():
        ids={r['id'] for r in d['assessment']};assert len(ids)==c.N[k] and not ids&seen
        seen.update(ids)
    assert not {r['id'] for r in p['protected']['assessment']}&seen
    fit.seal()


def test_native_compared_receipts_and_material_reward_counts():
    n=NumericCounter();n.update(dict(material=np.bool_(True)));n.update(dict(material=np.bool_(True)));assert n['material']==2
    f=fit.stage_name('p1','audit')
    if f.exists():
        a=_read(f);assert a['physical']==_hash(fit.stage_name('p1','actual'))
        assert a['counts']['material']==sum(q['motion']>.09 for r in a['training'] for q in r['branches'])
        for r in a['training']:
            if not r['cue']['paid'] and r['accepted']:
                assert any(b['legal'] and b['motion']>.09 for b in r['branches'])


def test_independent_legal_pay_flips_and_scored_retention_are_correctly_separate():
    if not t.OUT.exists():return
    r=_read(t.OUT); f=_read(fit.POINTS)
    assert r['held']==_hash(fit.POINTS) and len(f['rows'])==48
    assert r['first_points']['actual_exact']['initial_pay_01']==2 and r['first_points']['actual_exact']['initial_pay_10']==5
    assert r['old_retention']['actual_exact']['initial_pay_10']==2
    assert r['roles']['raw']['own']==72 and r['roles']['learned']['own']==36 and not r['promoted']
    w=_read(c.ROOT/'native-witness-5845.json');assert w['all_clear'] and w['outcome']==[0,2]
    assert w['exact_causal']['exact_new_legal'][0]['answered']==[False,True]
