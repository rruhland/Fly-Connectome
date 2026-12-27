"""CL1742. Assign an observed drift to the individual flight or to its history."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import adaptive_level as init, mixed_timing as other
from .adaptive_level import train, arc
from .adaptive_level_score import read, src

ROOT = Path('artifacts/cl1742_flight_bias')
MODES = ('zero', 'history', 'fall', 'residual', 'both', 'double', 'opposite')


def descent(samples):
    """Freeze once downward motion reaches the lower half of the observed fall."""
    held, seq = [], []
    for p in samples:
        if not p:
            continue
        if abs(p['vz']) < .12 and not seq:
            held.append(p['z'])
        if p['vz'] >= -.20:
            if seq:
                break
            continue
        if not held:
            return None, None
        seq.append(p)
        if p['z'] < .55*np.median(held):
            break
    if len(seq) < 2 or seq[-1]['t']-seq[0]['t'] < .030:
        return None, None
    t = np.asarray([p['t'] for p in seq])
    t -= t.mean()
    v = t@[p['y'] for p in seq]/(t@t)
    return float(np.clip(v, -.15, .15)), seq[-1]['t']


def values(rows):
    for r in rows:
        samples = [p for t in r['trace'] for p in t['obs']['samples']]
        x, end = descent(samples)
        y = arc.observe(samples)[0]
        # Evaluate the lead separately, using the actual read with this batch.
        read_at = next((t['obs']['now'] for t in r['trace']
                        if any(p and p['t'] == end for p in t['obs']['samples'])), None)
        first = r['contacts'][0]['time'] if r['contacts'] else None
        yield dict(x=x, y=y, seed=r['seed'], read=read_at,
                   lead=None if first is None or read_at is None else first-read_at)


def slope(batches):
    xx, xy, n = 2*.04**2, 0., 0
    for rows in batches:
        pts = [(r['x'], r['y']) for r in rows if r['x'] is not None and r['y'] is not None]
        if len(pts) < 2:
            continue
        x, y = (np.array(pts)-np.mean(pts, axis=0)).T
        xx += x@x
        xy += x@y
        n += len(x)
    return float(xy/xx), n


def forecast(history, beta, gain):
    # Same gain as CL1726. These histories have no extra requested correction.
    state = {k: [0., 0, 0.] for k in ('history', 'residual', 'opposite')}
    for j, item in enumerate(history):
        instant = (item['x'] or 0.)*beta
        prior = {k: -gain*shift for k, (_, _, shift) in state.items()}
        pred = dict(zero=0., history=prior['history'], fall=instant, residual=prior['residual'],
                    both=prior['residual']+instant, double=prior['history']+instant,
                    opposite=prior['opposite']-instant)
        y = item['y']
        if y is not None:
            for k, adjust in [('history', 0.), ('residual', instant), ('opposite', -instant)]:
                total, n, shift = state[k]
                total += float(np.clip(-(y-adjust)/gain, -2., 2.))
                shift += float(np.clip(total/(n+2)-shift, -.8, .8))
                state[k] = [total, n+1, float(np.clip(shift, -1.5, 1.5))]
        yield dict(**item, offer=j, pred=pred)


def score(groups):
    def report(rows):
        base = [r for r in rows if r['y'] is not None]
        return dict(n=len(base), fall=sum(r['x'] is not None for r in base),
                    mae={k: float(np.mean([abs(r['y']-r['pred'][k]) for r in base]))
                         for k in MODES})
    flat = sum(groups, [])
    later = [r for r in flat if r['offer']]
    return dict(first=report(flat[::6]), later=report(later),
                group=[report(g[1:]) for g in groups],
                omit=[report([r for j, g in enumerate(groups) if j != i for r in g[1:]])
                      for i in range(len(groups))])


def main():
    files = [ROOT/'PROTOCOL.md', Path(__file__), Path(arc.__file__), init.FIT,
             *(Path(m.__file__) for m in (init, train, other))]

    def observe(driver, g, k):
        f = driver.path(g, k)
        files.append(f)
        rows = read(f)
        assert len(rows) == 7 and rows[-1]['level'] is None
        if k == 'prior':
            assert all(r['cue']['shift'] == 0 for r in rows)
        return list(values(rows[:-1]))

    practice = [observe(train, g, k) for g in range(4) for k in train.OFFSETS]
    beta, support = slope(practice)
    gain = init.gain()
    test = {name: [list(forecast(observe(driver, g, 'prior'), beta, gain))
                   for g in range(4)] for name, driver in [('original', init), ('mixed', other)]}
    stats = {k: score(v) for k, v in test.items()}
    out = dict(practice=practice, beta=beta, n=support, gain=gain, test=test, stats=stats,
               pins=src.pins(files), cpu=process_time())
    with (ROOT/'results.json').open('x') as f:
        json.dump(out, f, allow_nan=False)
        f.write('\n')
    print(beta, support, gain)
    for k, s in stats.items():
        print(k, s['later'])


if __name__ == '__main__':
    main()
