"""CL1566 followup. Audit the first changed stroke and the very next return."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import signed_response_archive as archive
from .motion_witness import ROOT, ROLES, K


def first(a, b):
    p, = a['points']
    q, = b['points']
    assert p['card'] == q['card'] and p['shot'] == q['shot']
    for tick, (u, v) in enumerate(zip(p['actions'], q['actions'])):
        if u != v:
            assert p['obs'][:tick+1] == q['obs'][:tick+1]
            leg = max(i for i, r in enumerate(a['requests']) if r['tick'] <= tick)
            assert a['requests'][leg]['tick'] == b['requests'][leg]['tick'] == tick-K
            return leg
    assert p['actions'] == q['actions'] and p['events'] == q['events']
    return None


def check(g, leg, row, role):
    i = ROLES.index(role)
    p, = g['points']
    r = g['requests'][leg]
    t = r['tick']
    assert r['revision']['length'] <= 4
    n = min(row['steps'][i], len(p['actions'])-t, r.get('recovery', t+46)-t)
    assert n > K
    np.testing.assert_array_equal(np.array(row['rates'][i][:n]), np.array(p['actions'][t:t+n])[:, :5])
    np.testing.assert_allclose(np.array(row['q'][i][:n]), [v[2] for v in p['obs'][t:t+n]],
                               atol=1.e-10, rtol=0.)
    assert (leg < g['returns']) == row['trials'][0]['legal'][i]


def comparison(games, rows, unit):
    index = {(r['game'], r['leg']): r for r in rows if r['short']}
    records = []
    for i, pair in enumerate(zip(*games, strict=True)):
        a, b = pair
        leg = first(a, b)
        if leg is None:
            assert a['returns'] == b['returns']
            continue
        row = index[i, leg]
        assert row['id'] == a['points'][0]['card']['id']
        check(a, leg, row, 'rolling')
        if unit:
            check(b, leg, row, 'unit')
        scores = [g['returns'] for g in pair]
        paid = [leg < n for n in scores]
        item = dict(id=row['id'], leg=leg, scores=scores, paid=paid)
        if all(paid):
            follow = [g['requests'][leg+1]['revision']['length'] for g in pair]
            bounce = [g['points'][0]['placements']['delivered'][leg+1]['near_bounce']['ball'][:2]
                      for g in pair]
            item.update(next_paid=[leg+1 < n for n in scores], length=follow,
                        bounce_mm=float(1000*np.linalg.norm(np.subtract(*bounce))))
        records.append(item)
    return records


def run():
    start = process_time()
    trials = ROOT/'trials.json.gz'
    files = {trials, Path(__file__), ROOT/'FOLLOWUP.md', Path(archive.__file__)}
    data = archive.read(trials)
    assert all(archive.digest(k) == v for k, v in data['pins'].items())
    result = {}
    for panel, folder, roles in [('CL909', 'cl909_intercept_games', ('carry/live-3', 'unit/live-2')),
                                 ('CL914', 'cl914_stroke_replication', ('carry/live-0', 'fixed/live-2'))]:
        games = []
        for role in roles:
            path = Path('artifacts')/folder/(role+'.json.gz')
            files.add(path)
            raw = archive.read(path)
            assert all(archive.digest(k) == v for k, v in raw['pins'].items())
            games.append(raw['games'])
        assert len(games[0]) == 24
        records = comparison(games, data['groups'][panel], panel == 'CL909')
        result[panel] = records
        print(panel, len(records))
        for item in records:
            print(item)
    pins = {str(p.resolve().relative_to(Path.cwd())): archive.digest(p) for p in files}
    with (ROOT/'followup.json').open('x') as f:
        json.dump(dict(records=result, pins=pins, cpu=process_time()-start), f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    run()
