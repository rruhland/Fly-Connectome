import numpy as np

from scripts.experimental import tt452_dyna_course as d
from scripts.experimental import tt452_short_model as f


def test_factual_inward_windows_do_not_relabel_an_outgoing_ball():
    n=13;x=np.repeat([[.1,-1.,.95,.02,-3.25,1.1]],n,axis=0)
    x[:,1]=np.linspace(-.815,-1.64,n);x[10:,4]=2.
    z=f.pack([[i,x[i],np.zeros(6),np.zeros(6),np.zeros(6)] for i in range(n)])
    assert f.windows(z,5).tolist()==[2,3,4]


def test_measured_motion_and_power_are_separate_model_checks():
    p=f.seal();a=f._read(f.METRICS)
    assert a['protocol']==f._hash(f.PLAN)
    assert p['horizons']==[3,5,8] and a['model']==f._hash(f.MOD)
    assert a['advancement']==dict(factual=True,action=True,power=True)
    assert a['statistics']['held_action']['rolled_correct']==2
    assert a['statistics']['held_action']['actual_state_correct']==3
    assert set(x['stage'] for x in a['counterfactuals'])=={'validation','held'}
    for z in a['counterfactuals']:assert f.split(z['id'])==z['stage']


def test_no_unseen_physical_assessment_release_enters_distillation():
    plan=d.seal(); fit=f._read(d.OUT)
    assert fit['artifact']==f._hash(d.FIELD)
    r={k:{x['id'] for x in v['assessment']} for k,v in plan['decks'].items()}
    assert len(r['practice'])==12 and len(r['held'])==16 and not (r['practice']&r['held'])
    assert not ({z['id'] for z in fit['predictions']}&(r['practice']|r['held']))
    assert all(f.split(z['id'])=='train' for z in fit['predictions'])


def test_field_reads_current_public_key_and_bounds_all_rates():
    s=d.Field();assert np.all(np.abs(s.predict(s.x[0]))<=d.A)
    assert np.array_equal(s.predict(np.full(len(d.SCALE),100.)),np.zeros(5))
    assert d.gate(-.90)>.99 and d.gate(-1.5)==0.


def test_zero_adapter_issues_identical_original_direct_actions_on_public_stream():
    w=np.asarray(f._read(d.T.b.BASE)['weights']);original=d.BASE(w.copy());wrapped=d.Actor(w.copy(),None)
    row=f._read(f.SOURCES[0])['rows'][0];n=6
    stride=np.full(n, .0866666666666667);lo=np.full(n,-2.0);hi=np.full(n,2.0)
    for _,x,q,ref in row['public'][:160]:
        xx=None if x is None else np.asarray(x);args=xx,np.asarray(q),np.asarray(ref),stride,lo,hi
        assert np.array_equal(original.command(*args)[0],wrapped.command(*args)[0])
    assert not wrapped.acted
