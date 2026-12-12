"""Compare two placements of rate saturation on the same public sensor history."""
from pathlib import Path

import numpy as np

from . import tt1049_live_preparation as live
from .tt4_transfer_trial import _hash, _read, _write

ROOT = live.ROOT


def command(old, feedback_change, delta, inner):
    raw = old + feedback_change
    if inner:
        raw = np.clip(raw, -.8, .8)
    return np.clip(raw+delta, -.8, .8)


def run():
    report = ROOT/'summary.json'
    runs = _read(report)
    assert runs['protocol'] == _hash(live.PLAN)
    with np.load(live.T.E.P.OBS) as f:
        gain = f['gain']
    body = live.T.E.Body.body
    rows = []
    for src in runs['rows']:
        f = ROOT/f"case-{src['row']:03}.json.gz"
        assert _hash(f) == src['digest']
        data = _read(f)
        pt = _read(Path(src['file']))['points'][src['j']]
        w = pt['windows'][src['k']]
        prev = old = w['pre'][-1]
        first, camera = [None, None], None
        for j, (h, base) in enumerate(zip(data['history'], w['ticks'])):
            if camera is None and h['x'] != base['x']:
                camera = j
            if j >= live.T.E.N:
                continue
            delta = np.array(data['delta'][j])
            logged = np.array(pt['actions'][w['t']+j][:5])
            actual = np.array(data['tape'][j][:5])
            diff = gain @ (body(base['q'], old['q'], base['ref']) - body(h['q'], prev['q'], h['ref']))
            for i in (0, 1):
                predicted = command(logged, diff, delta, i)
                axis = np.flatnonzero(abs(predicted-actual) > 1e-8)
                if first[i] is None and len(axis):
                    first[i] = dict(tick=j, joints=(axis+1).tolist(), error=float(max(abs(predicted-actual))))
            prev, old = h, base
        assert first[0]['tick'] == 1 and (first[1] is None or first[1]['tick'] > 1)
        assert camera is None or camera > 1
        rows.append(dict(row=src['row'], launch=pt['card']['id'], original=first[0],
                         extra_clip=first[1], first_camera_difference=camera))
    _write(ROOT/'saturation.json', dict(script=_hash(Path(__file__)), summary=_hash(report), rows=rows))
    print(rows)


if __name__ == '__main__':
    run()
