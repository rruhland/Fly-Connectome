"""CL1964. Development comparison from the same public optical streams."""
from pathlib import Path
import json
import sys
import numpy as np

from . import rally_rebuild_front as policy, rally_rebuild_pilot as pilot
from .rally_rebuild_front_bank import ROOT, BANK, META, PRACTICE, CUTS, pins, read, cpu

PLAN = ROOT/'PRACTICE.md'
LOCK = '03b8be699551b3416a8fbbd045ec028142129a930b7e4a2d400e9893beeddc15'
OUT = ROOT/'practice.json.gz'
IMAGES = ROOT.parent/'cl1962_rival_rgb/camera-909.json.gz'


def make(images, games, leave):
    if leave is not None:
        images = images[:leave]+images[leave+1:]
        games = games[:leave]+games[leave+1:]
    return policy.motor.Forecast(games), {k: policy.practice(images, k == 'rgb') for k in ('rgb', 'ball')}


def plans(m, p, img, start, limits, parameters, bank, speed, ordinary):
    forecast, views = parameters
    credit, t = m['credit'], m['t']
    assert img['start'] == start and img['end'] == t and img['credit'] == credit
    assert img['ball'] == [o[1] for o in p['obs'][start:t]] and credit > start+4
    ref = np.array(p['obs'][credit][3][:5])
    f = np.asarray(m['f'])
    prefix = np.asarray(p['actions'][start:credit])[:, :5]
    base = ordinary(m, ref, limits)
    before = np.array(p['actions'][start:t])[:, :5]
    assert not before[credit-start:].any()
    assert np.array_equal(p['obs'][t][3][:5], ref)
    stop = min(len(p['actions'])-t, 46)
    if hit := p['placements']['delivered'][m['j']]['near_contact']:
        stop = min(stop, hit['step']-t)
    np.testing.assert_array_equal(base[:stop], np.array(p['actions'][t:t+stop])[:, :5])
    tapes, details = dict(base=np.vstack((before, base))), {}
    for mode, model in views.items():
        x = policy.camera_key(img['ball'][:5], img['blade'][:5], mode == 'rgb')
        y = policy.lens.predict(model, x) if x is not None else None
        actor = policy.Early(ref, limits, forecast, bank, speed, y)
        onset = actor.allowed
        prep = np.array([actor.write(o[1]) for o in p['obs'][credit:t]])
        active = actor.cue(f)
        new = policy.motor.renewed(o[1] for o in p['obs'][t:t+stop]) if active else None
        first = actor.stroke(f, base, active)
        last = actor.stroke(f, base, active, new)
        if new:
            np.testing.assert_array_equal(last[:new[0]], first[:new[0]])
        tapes[mode] = np.vstack((prefix, prep, last))
        if mode == 'rgb':
            tapes['fixed'] = np.vstack((prefix, prep, first))
        details[mode] = dict(lens=y.tolist() if y is not None else None, onset=bool(onset), active=active,
                             first=actor.first, prepared=bool(prep.any()),
                             estimation=actor.predicted.tolist() if actor.predicted is not None else None,
                             update=[new[0], new[1].tolist()] if new else None)
    return tapes, details


def run():
    from . import high_window_native as native, interior_contact_native as engine
    from .rally_rebuild_front_trial import report
    assert pins([PLAN])[str(PLAN)] == LOCK and not OUT.exists()
    files = {PLAN, IMAGES, BANK, META, PRACTICE, CUTS, Path(__file__),
             *[Path(m.__file__) for m in (policy, policy.lens, native, native.paths, engine, pilot)]}
    info = json.loads(META.read_bytes())
    assert pins(info['pins']) == info['pins']
    with np.load(BANK) as b:
        bank, speed = (b['keys'], b['codes']), float(b['speed'])
    images = read(IMAGES)['games']
    ordinary, games, _ = pilot.setup(files)
    rows, unchanged = [], []
    with engine.court(files) as (limits, deliver, _, checks):
        for m, p, s, origin, start in native.recovery(909, files):
            i, j = m['i'], m['j']
            if j == 1:
                params = make(images, games, i)
            tapes, details = plans(m, p, images[i]['rows'][j-1], start, limits, params, bank, speed, ordinary)
            if all(np.array_equal(u, tapes['base']) for u in tapes.values()):
                unchanged.append(dict(m=m, details=details))
                continue
            row = pilot.compare(m, p, s, origin, start, tapes, details, deliver)
            for name in ('rgb', 'ball', 'fixed'):
                obs = details['rgb' if name == 'fixed' else name]['update']
                b = row['branches'][row['index'][name]]
                if obs and not b['reason']:
                    assert obs[0] < len(b['q'])-1
                    assert all(not g['hit'] or obs[0] < g['approach'][0]*60. for g in b['grades'])
            rows.append(row)
            if len(rows)%10 == 0 or not m['won'] or any(not b['grades'] or not b['grades'][0]['win'] for b in row['branches']):
                report(row)
        assert len(rows)+len(unchanged) == 159
        pilot.store(OUT, files, rows=rows, unchanged=unchanged, limits=limits.tolist(), checks=len(checks))


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()
