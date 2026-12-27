from pathlib import Path

import numpy as np

from scripts.continual import flight_floor as study


def test_height_is_contiguous_independent_of_drive_and_strict_on_expiry():
    h = np.zeros((2,6,7))
    h[:,:,3] = [.01,.05,.10,.14,.19,.20]
    h[:,:,1] = .050
    h[0,2,1] = .04499
    h[1,3,0] = .05
    h[:,:3,0] = .051
    low,power = study.height(h,.19)
    assert ((low>=45).sum(-1)==[1,3]).all()
    assert (power==[1,2]).all()


def test_only_pitch_offsets_after_cue():
    x = np.zeros((12,35))
    w = np.ones((1,len(study.KNOTS),3))
    y = study.changes(x,3,w)[0]
    assert not y[:3].any() and y[3:,2::11].min()>0.
    assert np.array_equal(np.flatnonzero(y.any(0)),[2,13,24])
    assert not study.changes(x,12,w).any()


def test_replay_constraints_and_results():
    d = study.pair.read(study.ROOT/'results.json.gz')
    assert study.src.pins(list(map(Path,d['pins'])))==d['pins']
    assert len(d['rows'])==56
    for r in d['rows']:
        u = np.asarray(r['pitch'])
        assert max(abs(u.flatten()))<=34
        for i,start in enumerate(r['cues']):
            assert r['quiet'][2*i+2]
            k = r['start']+start
            assert (u[1+i*2:3+i*2,:k]==u[0,:k]).all()
    x = np.array([r['heights'] for r in d['rows']])
    np.testing.assert_array_equal((x.min(1)>=2).sum(0),[5,18,15,15,9,16,8])
    np.testing.assert_array_equal(x,[r['power'] for r in d['rows']])
