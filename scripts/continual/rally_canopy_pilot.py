"""Native, matched development checks with complete public recovery histories."""
from pathlib import Path
import json
import sys
import numpy as np

from . import rally_rebuild_pilot as pilot, rally_rebuild_front_pilot as early, rally_canopy as player
from .rally_canopy_teacher import ROOT, PLAN, BANK, META, PRACTICE, CUTS, pins, read, cpu

OUT = ROOT/'practice.json.gz'


def baseline(m, p, img, start, ready, limits, ordinary):
    credit, t = m['credit'], m['t']
    assert img['start'] == start and img['end'] == t and img['credit'] == credit
    assert img['ball'] == [o[1] for o in p['obs'][start:t]] and credit > start+4
    ref = np.array(p['obs'][t][3][:5])
    np.testing.assert_array_equal(ready, ref)
    base = ordinary(m, ref, limits)
    before = np.array(p['actions'][start:t])[:, :5]
    stop = min(len(p['actions'])-t, 46)
    if hit := p['placements']['delivered'][m['j']]['near_contact']:
        stop = min(stop, hit['step']-t)
    np.testing.assert_array_equal(base[:stop], np.array(p['actions'][t:t+stop])[:, :5])
    return np.vstack((before, base))


def plans(m, p, img, limits, parameters, bank, ready, base):
    forecast, views = parameters
    f = np.asarray(m['f'])
    hint = player.predict(views['rgb'], img, True)
    tapes = dict(base=base, lift=base, wide=base, fixed=base)
    details = dict(lens=hint.tolist() if hint is not None else None, active=False)
    if hint is not None and hint[1] > 1.16:
        for name in ('lift', 'wide'):
            tapes[name], first, record = player.actions(p, img, limits, forecast, bank, ready, f,
                                                       base[-46:], hint, name == 'wide')
            if name == 'lift':
                details.update(record)
                tapes['fixed'] = first
            else:
                details['alternate'] = record
    return tapes, details


def verify(row, name, update):
    branch = row['branches'][row['index'][name]]
    if update and not branch['reason']:
        assert update[0] < len(branch['q'])-1
        assert all(not g['hit'] or update[0] < g['approach'][0]*60. for g in branch['grades'])


def audit(row):
    for name in ('lift', 'wide', 'fixed'):
        verify(row, name, row['details'].get('update'))


def execute(panel, result, plan, bank, files, produce, check, skip=True):
    from . import high_window_native as native, interior_contact_native as engine
    assert not result.exists()
    images_path = early.IMAGES.with_name('camera-%d.json.gz'%panel)
    files.update({PLAN, plan, early.IMAGES, images_path, BANK, META, PRACTICE, CUTS, Path(__file__),
                  *[Path(m.__file__) for m in (player, early, early.policy, player.lens,
                                                native, native.paths, engine, pilot)]})
    info = json.loads(META.read_bytes())
    assert pins(info['pins']) == info['pins']
    practice = read(early.IMAGES)['games']
    images = read(images_path)['games'] if panel != 909 else practice
    ordinary, games, _ = pilot.setup(files)
    rows, unchanged = [], []
    with engine.court(files) as (limits, deliver, _, checks):
        for m, p, s, origin, start in native.recovery(panel, files):
            i, j = m['i'], m['j']
            if j == 1:
                params = early.make(practice, games, i if panel == 909 else None)
                ready = player.ready_posture(games[:i]+games[i+1:] if panel == 909 else games)
            img = images[i]['rows'][j-1]
            base = baseline(m, p, img, start, ready, limits, ordinary)
            tapes, details = produce(m, p, img, limits, params, bank, ready, base)
            if skip and all(np.array_equal(u, tapes['base']) for u in tapes.values()):
                unchanged.append(dict(m=m, details=details))
                continue
            row = pilot.compare(m, p, s, origin, start, tapes, details, deliver)
            check(row)
            rows.append(row)
            if len(rows)%10 == 0 or not m['won'] or any(not b['grades'] or not b['grades'][0]['win'] for b in row['branches']):
                pilot.review(row)
        assert len(rows)+len(unchanged) == {909:159, 914:113}[panel]
        pilot.store(result, files, rows=rows, unchanged=unchanged, limits=limits.tolist(), checks=len(checks))


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    with np.load(BANK) as b:
        model = b['keys'], b['values']
    execute(909, OUT, PLAN, model, set(), plans, audit)
