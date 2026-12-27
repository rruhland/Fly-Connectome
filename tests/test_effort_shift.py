from pathlib import Path

import numpy as np

from scripts.continual import effort_shift as study


def test_signal_is_available_on_each_read_only():
    frames = [dict(choice=dict(originalH=7.,ratio=r)) for r in (.55,.55,.55,.73,.80)]
    e = dict(frames=frames)
    b,m = study.basis(e),study.signal(e)
    for j in range(1,len(frames)):
        f = dict(frames=frames[:j])
        assert np.array_equal(b[:j],study.basis(f))
        assert np.array_equal(m[:j],study.signal(f))
    assert m[0]==m[2]==0 and 0<m[3]<m[4]==1
    x = np.zeros((5,35))
    w = np.zeros((1,*study.SHAPE))
    w[:,:,1] = 8.
    out = study.apply(x,b,m,w)
    assert not out[0,:3].any() and np.all(out[0,3:,2::11]>0)


def test_matched_actions_and_erasures():
    d = study.pair.read(study.ROOT/'results.json.gz')
    assert study.src.pins(list(map(Path,d['pins'])))==d['pins']
    assert len(d['rows'])==40
    for r in d['rows']:
        u = np.asarray(r['pitch'])
        if r['use']:
            assert (u[1:3]==u[3:5]).all()
        else:
            assert (u[1:3]==u[0]).all() and (u[8:]==u[7]).all()
        assert (u[1:3,:r['cut']]==u[5:7,:r['cut']]).all()
    assert d['stats']['weak']['pairs'][:3]==[3,2,5]
    assert d['stats']['all']['power'][:3]==[49,50,46]
