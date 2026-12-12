"""Reproduce the eleven TT1301 +6 training windows in the TT1280 fixture format."""
from contextlib import contextmanager
from pathlib import Path
from time import process_time
import sys

import numpy as np

from . import tt1280_speed_practice as replay, tt1302_left_audit as audit
from .tt4_transfer_trial import _hash, _read, _write

S, T, V, E, cache = replay.S, replay.T, replay.V, replay.E, replay.cache
ROOT = Path('artifacts/tt1303_left_windows')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'physical.npz'


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    history = audit.ROOT/'summary.json'
    document = _read(history)
    pins = document['pins']
    files = [Path(m.__file__) for m in (replay, cache, cache.H, V, V.C, V.J, E, replay.R.O)]
    files.extend([Path(__file__), V.C.L.F.CPP, history])
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    groups = []
    for row in document['arrivals']:
        groups.append(dict(panel=1301, i=row['index'], f=row['source'], j=row['point'], k=row['leg']))
    _write(PLAN, dict(pins=pins, groups=groups,
        method='Every earned approach in TT1301, including the slower ball. Exact actions to '
        'window start plus six steps. Compare body and historical awards. Store only the '
        'simulator state in the opaque training fixture. No new player decisions or games.'))


@contextmanager
def course(arena):
    with (T.course(arena), audit.pilot.S.enabled(arena), S.C.NEAR.local.partner.enabled([])):
        yield


def prefix(arena, pt, leg, offset=6):
    """Inside course(arena), reissue controls from the launch for an arbitrary window."""
    window = pt['windows'][leg]
    step = window['t'] + offset
    if not 0 <= step < len(pt['actions']):
        raise ValueError('Requested cut is outside the recorded action tape')
    cache._replay(arena, pt, 0, step, replay.R.O.advance)
    if 0 <= offset < len(window['ticks']):
        np.testing.assert_array_equal(arena.joints, window['ticks'][offset]['q'])
    return step


def run(core):
    cfg = _read(PLAN)
    assert all(_hash(Path(f)) == h for f, h in cfg['pins'].items())
    start = process_time()
    S.C.worker([int(core)])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = T.motor('prior')
    sim = cache._env(a).engine.predict
    cuts, rows = [], []
    for g in cfg['groups']:
        pt = _read(Path(g['f']))['points'][g['j']]
        k = g['k']
        w = pt['windows'][k]
        with course(a):
            end = prefix(a, pt, k)
            drive, args = cache.H.original(m, pt, k)
            cut = cache._Cut.capture(a, args)
            latch = V.table_contact(pt['events'], end)
            cut.restore(a)
            with V.referee(latch):
                observed = E.measure(sim, args, drive[None])
            paid = pt['credit'][k]['legal']
            if bool(observed['legal'][0]) != paid:
                raise ValueError(f'Historical legal award changed at {g}')
            cuts.append(cut)
            tick = w['ticks'][6]
            rows.append(dict(**g, launch=pt['card']['id'], paid=paid, latch=latch,
                x=tick['x'], q=tick['q'], prev=w['ticks'][5]['q'], ref=tick['ref'],
                onset=w['ticks'][0]['x'], source=replay.R.digest_json(w['ticks'][:7])))
        print(g['i'], rows[-1]['launch'], paid, round(process_time()-start, 1), flush=True)
    V.X._npz(DATA, state=[c.state for c in cuts], received=[c.received for c in cuts])
    _write(ROOT/'summary.json', dict(protocol=_hash(PLAN), fixture=_hash(DATA), rows=rows,
                                     cpu=process_time()-start))


def load(m):
    """Yield TT1280-compatible metadata and opaque +6 snapshots in TT1302 order."""
    report = _read(ROOT/'summary.json')
    assert report['protocol'] == _hash(PLAN) and report['fixture'] == _hash(DATA)
    with np.load(DATA, allow_pickle=False) as f:
        for row, state, flag in zip(report['rows'], f['state'], f['received'], strict=True):
            args = (m.actor.gain, *[np.asarray(row[k]) for k in ('q', 'prev', 'ref')], m.limits[0])
            yield row, cache._Cut(state, flag, args)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
