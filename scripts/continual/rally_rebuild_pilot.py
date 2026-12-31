"""CL1960 development. Ordinary and changed actions on matched CL909 cuts."""
from pathlib import Path
import gzip
import json
import sys
from time import thread_time_ns

import numpy as np

from . import rally_rebuild as direct
from . import rally_rebuild_teacher as prior
from .rally_rebuild_teacher import ROOT, PLAN, LOCK, BANK, META, PRACTICE, CUTS, read, pins, cpu

PILOT = ROOT/'pilot.json.gz'


def store(path, files, **data):
    body = json.dumps(dict(data, pins=pins(files), cpu=cpu()), separators=(',', ':'), allow_nan=False)
    with path.open('xb') as file:
        file.write(gzip.compress(body.encode(), compresslevel=4, mtime=0))


def setup(files):
    from . import stroke_attribution as original, high_window_player as before
    files.update([Path(__file__), PLAN, BANK, META, PRACTICE, CUTS, *map(Path, (
        prior.__file__, direct.__file__, before.__file__, direct.renewed.__code__.co_filename,
        direct.ramp.__code__.co_filename, original.__file__, original.memory.__file__,
        original.prior.__file__, original.states.source.revise.__file__))])
    assert pins([PLAN])[str(PLAN)] == LOCK
    for path, digest in json.loads(META.read_bytes())['pins'].items():
        assert pins([path])[path] == digest
    original_bank, _, _ = original.prior.training(files)
    with np.load(BANK) as b:
        bank = b['keys'], b['codes']

    def ordinary(m, ref, limits):
        return original.replay(original_bank, np.asarray(m['f']), ref, limits, m['revision'])
    return ordinary, read(PRACTICE)['games'], bank


def plans(m, p, start, limits, bank, model, ordinary):
    tick, credit = m['t'], m['credit']
    ref = np.array(p['obs'][credit][3][:5])
    np.testing.assert_array_equal(p['obs'][tick][3][:5], ref)
    prefix = np.array(p['actions'][start:tick])[:, :5]
    assert not prefix[credit-start:].any()
    f = np.asarray(m['f'])
    base = ordinary(m, ref, limits)
    count = min(len(base), len(p['actions'])-tick)
    if hit := p['placements']['delivered'][m['j']]['near_contact']:
        count = min(count, hit['step']-tick)
    np.testing.assert_array_equal(base[:count], np.array(p['actions'][tick:tick+count])[:, :5])
    before = thread_time_ns()
    actor = direct.Incoming(ref, limits, model, bank)
    prep = np.asarray([actor.write(o[1]) for o in p['obs'][credit:tick]])
    active = actor.cue(f)
    update = direct.renewed(o[1] for o in p['obs'][tick:tick+40]) if active else None
    fixed = actor.stroke(f, base, active)
    revise = actor.stroke(f, base, active, update)
    if update:
        assert update[0] < count
        np.testing.assert_array_equal(fixed[:update[0]], revise[:update[0]])
    elapsed = (thread_time_ns()-before)/1000.
    tapes = dict(base=np.vstack((prefix, base)), fixed=np.vstack((prefix[:credit-start], prep, fixed)),
                 revise=np.vstack((prefix[:credit-start], prep, revise)))
    details = dict(prediction=actor.predicted.tolist() if actor.packet is not None else None, active=active,
                   update=[update[0], update[1].tolist()] if update else None, verified=count, us=elapsed)
    return tapes, details


def compare(m, p, s, origin, start, tapes, details, deliver, heights=(0., -1., 1.)):
    index, seen, branches = {}, {}, []
    for label, tape in tapes.items():
        key = tape.tobytes()
        if key not in seen:
            seen[key] = len(seen)
            branches.append(deliver(origin, s, tape, m['t']-start, heights))
        index[label] = seen[key]
    base = branches[0]
    assert not base['reason']
    assert base['grades'][0]['win'] == m['won']
    assert base['grades'][0]['hit'] == (p['placements']['delivered'][m['j']]['near_contact'] is not None)
    np.testing.assert_allclose(base['history'], [o[2][:5] for o in p['obs'][start:m['t']+1]], atol=1.e-7, rtol=0.)
    return dict(m=m, start=start, details=details, branches=branches, index=index)


def review(r):
    def result(b):
        if b['reason']:
            return b['reason']
        if all(g['win'] for g in b['grades']):
            return 'S'
        g = b['grades'][0]
        return 'W' if g['win'] else '+' if g['hit'] else '-'
    m = r['m']
    print(m['i'], m['j'], round(m['f'][0], 3), round(m['f'][1], 3), m['t']-m['first'],
          ''.join(result(r['branches'][i]) for i in r['index'].values()), round(cpu(), 2), flush=True)


def run():
    from . import high_window_native as native, interior_contact_native as engine
    assert not PILOT.exists()
    files = {Path(m.__file__) for m in (native, native.paths, engine)}
    ordinary, games, bank = setup(files)
    rows, unchanged = [], []
    with engine.court(files) as (limits, deliver, _, checks):
        for m, p, s, origin, start in native.recovery(909, files):
            i = m['i']
            if m['j'] == 1:
                model = direct.Forecast(games[:i]+games[i+1:])
            tapes, details = plans(m, p, start, limits, bank, model, ordinary)
            if np.array_equal(tapes['base'], tapes['fixed']):
                unchanged.append(dict(m=m, details=details))
                continue
            row = compare(m, p, s, origin, start, tapes, details, deliver)
            review(row)
            rows.append(row)
        assert len(rows)+len(unchanged) == 159
        store(PILOT, files, rows=rows, unchanged=unchanged, limits=limits.tolist(), checks=len(checks))


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()
