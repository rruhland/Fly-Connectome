import numpy as np

from scripts.experimental import tt446_late_footprint as t


def test_late_signed_probes_are_balanced_and_fresh_independent():
    d=t.seal();a=d['training']
    assert len(a)==10 and sum(r['prior_paid'] for r in a)==5
    assert len({r['id'] for r in a})==10
    for r in a:
        b,c=r['phases']
        assert b['tick']<c['tick'] and b['x'][1]<t.DEPTH[0] and c['x'][1]<t.DEPTH[1]
        assert all(len(set(p))==2 for p in r['axes'])
    q=d['held']['assessment']
    assert len({v['id'] for v in q})==16 and not ({v['id'] for v in q}&{v['id'] for v in a})


def test_no_missing_optical_reading_becomes_training_formal_target():
    a=dict(footprint=None,exit=[None,None,.55],paid=True,answered=True,stop='subsequent_power')
    b=dict(footprint=[0.,.1],exit=[1.1,.08,.25],paid=False,answered=False,stop='point')
    z=t.difference(a,b)
    assert z[:4]==[None]*4 and z[-2:]==[.5,.5]
    assert np.isclose(z[4],.15)
    assert t.difference(dict(a,stop='censored'),b)[-2:]==[None,None]


def test_score_segmentation_uses_only_official_events():
    e=[dict(kind='legal_return',side=1,time=.5),dict(kind='contact',side=-1,time=.61),
       dict(kind='legal_return',side=-1,time=1.0),dict(kind='legal_return',side=1,time=1.6),
       dict(kind='point',time=2.2)]
    far,near,end=t.plain_referee(e)
    assert len(far)==len(near)==len(end)==1
    assert np.isclose(far[0],60.) and np.isclose(near[0],96.)


def test_present_joint_rails_only_bound_selected_axes():
    u=np.zeros(6);ref=np.zeros(6);q=np.zeros(6);stride=np.ones(6)
    p,h=t.available(q,ref,stride,u,np.full(6,-.02),np.full(6,.04))
    assert np.allclose(p,-.02) and np.allclose(h,.04)


def test_physical_authority_reduction_does_not_or_numpy_bool_counts():
    from scripts.experimental.tt446_archive_fit import IntegerCounts
    c=IntegerCounts()
    for _ in range(4):c.update({'material':np.bool_(True)})
    assert c['material']==4


def test_saved_fit_cleared_actual_material_and_optical_support():
    m=t._read(t.MODEL)
    assert m['counts']['pairs']==40 and m['counts']['material_effect']==40
    assert m['counts']['power_flip']==8 and m['counts']['visible_exit_height_pair']==28
    assert m['held_open']


def test_released_experience_keeps_all_pairs_but_no_native_labels():
    out=t.ROOT/'public-contrasts.json.gz';p=t._read(out)
    assert p['source']==t._hash(t.BRANCH)
    q=[s for r in p['rows'] for s in r['phases']]
    assert len(q)==20 and sum(len(s['pairs']) for s in q)==40
    controls=[s['control'] for s in q]
    pairs=[pair for s in q for pair in s['pairs']]
    assert all(a['axis']==b['axis'] and {a['sign'],b['sign']}=={-1,1} for a,b in pairs)
    assert all(set(r)=={'axis','sign','paid','answered','stop','footprint','exit','controls','issued','empirical_action'}
               for r in controls+[a for pair in pairs for a in pair])
