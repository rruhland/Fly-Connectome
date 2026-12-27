from pathlib import Path

import numpy as np

from scripts.continual import rise_reserve as study


def test_key_uses_ready_response_only_and_clips():
    a = np.zeros(600)
    a[:24:8] = .45
    assert abs(study.key(a))<1.e-10
    a[24:] = 1.e6
    assert abs(study.key(a))<1.e-10
    a[0] = 3
    assert study.key(a)==1.5


def test_only_first_forecast_can_change_new_basis():
    f = [dict(choice=dict(originalH=6.))]+[{}]*9
    ref = study.basis(dict(frames=f))
    for k in range(1,len(f)):
        assert np.array_equal(ref[:k],study.basis(dict(frames=f[:k])))
    x = np.zeros((10,35))
    w = np.zeros((2,*study.SHAPE))
    w[:,:,1] = 3.
    y = study.apply(x,ref,np.zeros(3),[0.,1.],w)
    assert not y[0].any()
    assert np.array_equal(np.flatnonzero(y[1].any(0)),[2,13,24])


def test_screen_counts_and_reference():
    d = study.pair.read(study.ROOT/'results.json.gz')
    assert study.src.pins(list(map(Path,d['pins'])))==d['pins']
    archive = study.pair.read(study.study.ROOT/'results.json.gz')
    weak = [r for r in d['rows'] if r['level']<.70]
    assert len(weak)==len(archive['rows'])==56
    for r,t in zip(weak,archive['rows'],strict=True):
        assert r['seed']==t['seed'] and r['pitch'][0]==t['pitch'][0]
        for k in ('power','heights'):
            assert (np.array(r[k])[:,0]==np.array(t[k])[:,0]).all()
    assert d['stats']['weak']['tall'][:3]==[10,14,10]
    assert d['stats']['all']['power'][:3]==[139,111,131]
