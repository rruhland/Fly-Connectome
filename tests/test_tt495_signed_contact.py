import numpy as np

from scripts.experimental import tt495_signed_contact as t
from scripts.experimental import tt495_archive_readout as report
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_public_geometry_conserves_the_shared_axes_and_masks_departures():
    H = t.corpus.frame([.4, -3.4, -.65])
    assert np.allclose(H @ H.T, np.eye(3))
    assert H[1] @ np.array([.4, -3.4, -.65]) < 0.
    assert H[2, 2] > 0.
    r = {'optics': {'observed_velocity': None}, 'shared_frame': H}
    assert t.measure(r) is None
    sample = [{'t': i, 'x': np.r_[[0., -1.36-.005*i, .8+.002*i],[0., -.3,.12]]}
              for i in range(10)]
    assert t.corpus.departure(sample, 0, 10)['status'] == 'no_confirmed_outward'
    assert t.corpus.departure(sample, 0, 10)['observed_velocity'] is None


def test_published_comparisons_share_start_and_exclude_the_full_held_release():
    t.corpus.seal(); t.seal()
    A = _read(t.corpus.OUT)
    assert A['plan'] == _hash(t.corpus.PLAN)
    assert sum(z['legal'] for z in A['factual']) == 154
    B = A['signed']
    assert len(B)==30 and len({z['id'] for z in B})==20
    assert sum(len(z['options']) for z in B)==100
    for g in B:
        z = g['control'];s = z['start']
        for a in g['options']:
            assert a['shared_frame']==z['shared_frame']
            assert all(np.allclose(a['start'][key],s[key]) for key in ('tick','q','x','ref','previous_q'))
            assert a['actual_action_mag']>0.
    nom,pairs = t.whole_group(A)
    for i in {g['id'] for g in B}:
        ords,played,weights=t.observation_rows(nom,pairs,i)
        assert i not in weights and all(j!=i for j,_ in ords)
        held = {id(g['control']) for g in pairs if g['id']==i}
        assert all(id(z) not in held for z,_,_ in played)


def test_sparse_direction_gate_stops_despite_real_achieved_ranking():
    d = _read(t.RESULT)
    assert d['protocol']==_hash(t.RULE)
    primary = d['decision_totals']['impulse']['observed']
    assert primary['new_powered']==3 and not primary['lost_legal']
    assert primary['full_raw']==24 and primary['full_selected']==62
    assert d['contrasts']['observed']['forward']['material_releases']==2
    assert not t.interpretation(d['contrasts']['observed'],primary)['advance']
    assert all(q['new_powered']<=q['new_legal'] for r in d['decision_totals'].values() for q in r.values())
    p = _read(report.OUT)
    assert p['provenance']['identification']==_hash(t.RESULT)
    assert p['novel_award_counts_provided_by_referee']['True|False']>=1
    cut = next(q for q in p['long_point_pairs'] if q['source']=='observed' and q['id']==8845)
    assert [z['point_legal'] for z in cut['rows']]==[3,3,20,8]
    assert cut['rows'][2]['powered'] and cut['choices']['impulse']==1
