from pathlib import Path

import numpy as np

from scripts.experimental import tt1040_shared_swing as S, tt1041_movement_yield as M
from scripts.experimental import tt1042_rendered_shifts as V
from scripts.experimental.tt4_transfer_trial import _hash, _read


def verified(module):
    stats = _read(module.ROOT/'summary.json')
    assert stats['protocol'] == _hash(module.PLAN)
    plan = _read(module.PLAN)
    assert all(_hash(Path(f)) == h for f,h in plan['pins'].items())
    return stats, plan


def test_swing_screen():
    s, plan = verified(S)
    assert _hash(S.AUDIT) == s['archive']
    with np.load(S.AUDIT) as archive:
        arr, xy, test = archive['proposals'], archive['xy'], archive['test']
        measured, truth = archive['actual_velocity'], archive['labels']
        assert arr.shape == (64,81,7) and truth.shape == (64,5)
        assert archive['rows'][:,1].sum() == 11
    np.testing.assert_array_equal(xy,S.grid())
    np.testing.assert_allclose(xy[test],plan['shifts'])
    offered = arr[:,test,0] > 0
    assert offered.sum() == 159 and truth.sum() == 162
    assert truth[offered].all() and s['precision'] == 1.
    errors = np.linalg.norm(arr[:,test,2:5]-measured,axis=2)
    assert np.max(errors[offered]) == s['max_speed_error'] < 6e-12
    assert (offered==truth).mean() == s['accuracy'] and s['advance']


def test_movement_yield():
    s, plan = verified(M)
    assert _hash(M.BANK) == s['bank'] and _hash(M.AUDIT) == s['audit']
    with np.load(M.BANK) as archive, np.load(M.AUDIT) as records:
        labels, xy = archive['credit'], archive['xy']
        central, more, commands = records['central'], records['extra'], records['commands']
        assert labels.shape == (45,17,25)
        np.testing.assert_array_equal(xy,plan['train'])
        offsets = np.asarray(plan['test'])
        assert not np.any(np.all(xy[:,None]==offsets,axis=-1))
        assert (labels[:,:,12]==central).sum() == s['central_agree'] == 749
        assert (more>=0).sum() == 168 and not (more< -1).any()
        i,j = np.where(more>=0)
        assert not central[i,j].any() and labels[i,j,more[i,j]].all()
        won = central | (more>=0)
        counts = np.array([[M.unique(r[1:],mask[1:]) for mask in (a,b)]
                           for r,a,b in zip(commands,central,won,strict=True)])
        np.testing.assert_array_equal(records['counts'],counts)
        assert counts.sum(0).tolist() == s['unique_changed'] == [424,584]
        assert counts[~central[:,0]].sum(0).tolist() == [24,139]
        menu = np.stack([M.select(y,xy,offsets) for y in labels])
        np.testing.assert_array_equal(records['menu'],menu)
        assert records['labels'].sum((0,1)).tolist() == s['held'] == [182,199,202,192]
        assert not s['advance']


def test_additive_camera_model():
    s, plan = verified(V)
    assert _hash(V.PUBLIC) == s['observations']
    with np.load(V.PUBLIC) as f, np.load(V.P.OBS) as obs:
        assert f['ids'].tolist() == [j['i'] for j in plan['jobs']]
        np.testing.assert_array_equal(f['original'],obs['observations'][f['ids'],1:8,:6])
        assert V.compare(f['original'],f['xy'],f['shifted']) == s['stats']
        assert s['stats']['6']['n'] == 96
        assert s['advance'] == (s['stats']['6']['good'] >= .9*96)
