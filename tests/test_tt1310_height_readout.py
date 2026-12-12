from pathlib import Path

import numpy as np

from scripts.experimental import tt1310_height_readout as H, tt1311_forward_gap as G
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_public_shift_only():
    packets = [dict(x=[1., 2., .8, 0., -5., 1.]) for _ in range(12)]
    packets[7]['x'] = None
    packets[9]['x'][4] = 1.
    shifted = H.shifted(dict(ticks=packets), (.03, 6, 10))['ticks']
    assert H.active(packets[6]['x']) and not H.active(None) and not H.active(packets[9]['x'])
    for j, original in enumerate(packets):
        if j in (6, 8, 10):
            np.testing.assert_allclose(np.subtract(shifted[j]['x'], original['x']),
                                       [0., 0., .03, 0., 0., 0.])
        else:
            assert shifted[j] == original


def test_rehearsal_reproduces_original_separation():
    p = _read(H.PLAN)
    assert p['modes'] == list(map(list, H.MODES))
    assert all(_hash(Path(f)) == h for f, h in p['pins'].items())
    s = _read(H.ROOT / 'summary.json')
    assert s['protocol'] == _hash(H.PLAN)
    src = _read(G.SRC)['rows']
    records = s['records']
    assert len(records) == 44 and sum(r['active'] for r in records) == 30
    for i, (r, x) in enumerate(zip(records, src, strict=True)):
        assert r['index'] == i and r['legal'][0] == x['paid']
        assert r['active'] == H.active(x['x'])
        if not r['active']:
            assert len(set(r['legal'])) == 1
        pt = _read(Path(x['f']))['points'][x['j']]
        t = pt['windows'][x['k']]['t']
        e = next((e for e in pt['events'] if e['step'] >= t and e['kind'] == 'separation'
                  and e.get('collider') == 'learner_racket'), None)
        if e:
            np.testing.assert_allclose(r['velocity'][0], e['velocity'], atol=1e-8, rtol=0.)
        else:
            assert r['velocity'][0] is None
    assert s['stats'] == H.stats(records)
    assert s['stats']['saved'] == [0, 2, 0, 0, 0, 2]
    assert s['stats']['lost'] == [0, 6, 4, 4, 5, 2]


def test_forward_accounting():
    s = _read(G.ROOT / 'summary.json')
    assert all(_hash(Path(f)) == h for f, h in s['pins'].items())
    seen = set()
    for row in s['records']:
        assert row['repeat'] == (row['source'] in seen)
        seen.add(row['source'])
    assert len(seen) == 51
    for group in (1280, 1286):
        unique = [r for r in s['records'] if r['group'] == group and not r['repeat']]
        for tag, data in s['stats'][str(group)].items():
            rows = [r for r in unique if r['contact'] and
                    (tag == 'all' or r['contact']['height'] < 1.04)]
            assert G.compare(rows) == data
            wins, losses = [[r['contact']['outgoing'][1] for r in rows if r['paid'] == paid]
                            for paid in (True, False)]
            gap = data['difference']
            np.testing.assert_allclose(gap['total'], np.mean(wins)-np.mean(losses))
            np.testing.assert_allclose(gap['total'], gap['incoming']+gap['size']+gap['direction'])
            np.testing.assert_allclose(data['legal']['closing']-data['faults']['closing'],
                                       np.sum(list(data['closing'].values())))
