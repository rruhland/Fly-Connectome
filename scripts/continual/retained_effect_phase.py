"""CL1686. Bound the benefit of keeping only one part of each movement."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import retained_effect_screen as screen
from .retained_effect_screen import film, ROOT, memory, run, law, fork, motor, src, ref

LOCK = '3df6b1a86e698f33522b3a0e85b3528e27c5b825aeecea09a5f21c65c4d55bb3'
BASE = '6a4313155c78bf1305037f90ffce2eaef285d9d434ef8319e3359cd66f729d75'
WRITES = ('reset', 'carry', 'early', 'revised', 'tail')
MODES = (*WRITES, 'information')


def segments(incoming, increments, encoders, cut, stop):
    """RLS updates split by label receipt. Keep lagged commands across cuts."""
    n = len(incoming)
    states = np.repeat(incoming[None], 4, axis=0)
    if increments.shape != (n, encoders.shape[1]-1, 3) or not 0 <= cut <= stop <= encoders.shape[1]:
        raise ValueError('Invalid segment boundary or input')
    taps = np.zeros((n, 3, 8))
    boundaries = np.array([1, max(1, cut), max(1, stop), encoders.shape[1]])
    for i in range(1, encoders.shape[1]):
        taps[:, :, 1:] = taps[:, :, :-1].copy()
        taps[:, :, 0] = increments[:, i-1]
        if not taps.any():
            continue
        change = encoders[:, i]-encoders[:, i-1]
        # Update both a full-stream check and the applicable phase.
        for state in (states[0], states[1+(i >= cut)+(i >= stop)]):
            p = state[:, 24:].reshape(n, 24, 24)
            for j in range(3):
                part = slice(8*j, 8*j+8)
                x = taps[:, j]
                gain = np.einsum('ijk,ik->ij', p[:, :, part], x)
                k = gain / (1+(x*gain[:, part]).sum(1, keepdims=True))
                error = change[:, j] - (state[:, part]*x).sum(1)
                state[:, :24] += k*error[:, None]
                p -= k[:, :, None]*gain[:, None, :]
    return states, np.diff(boundaries)


def choose(incoming, after, e, u, q):
    start = e['r']['start']
    if start is None:
        return np.tile(incoming, (5, 1)), 0
    delta = run.STEP*np.diff(u[:, start-1:-1, 1:4], axis=1)
    enc = q[:, start:, 6:]
    states, lengths = segments(incoming, delta, enc, e['cut']-start, e['stop']-start)
    np.testing.assert_allclose(states[0], after, rtol=0, atol=1.e-9)
    # Use the exact motor's accumulated state where the full lesson is chosen.
    states[0] = after
    return np.concatenate((incoming, *states)), lengths


def history(play, sim, batch, fit, checks):
    incoming = run.start(1)
    indices = dict.fromkeys(MODES, 0)
    out = []
    for j, e in enumerate(batch):
        n = len(incoming)
        assert n == 5**j
        x = screen.actions(e, fit)
        after = incoming.copy()
        u, q = play(e['p'][0], e, np.repeat(x, n, axis=0), after, detail=True)
        motor.check_commands(e, u)
        np.testing.assert_array_equal(u[indices['carry']], e['tape'])
        scores, y = screen.grade(sim, e, u, indices['carry'])
        table = screen.detail(e, u, q, y, indices, scores)
        for mode in ('carry', 'reset'):
            assert table[mode]['hits'] == checks[e['r']['seed']]['table'][mode]['hits']
        r = e['r']
        view = dict(seed=r['seed'], group=r['group'], offer=j, level=e['p'][0][109], panel=e['panel'],
                    table=table, paths=indices.copy(), scores={k: v.tolist() for k, v in scores.items()})
        out.append(view)
        if j == 5:
            break
        incoming, lengths = choose(incoming, after, e, u, q)
        if e['frames']:
            cand = incoming[indices['information']+n*np.arange(2, 5)]
            uncertainty = memory.uncertainty(cand)
            view.update(variance=uncertainty.tolist(), samples=lengths.tolist())
            best = int(np.where(lengths > 0, uncertainty, np.inf).argmin())+2
        else:
            best = 0
        view['write'] = WRITES[best]
        for k, mode in enumerate(MODES):
            indices[mode] += n*(best if mode == 'information' else k)
    return out


def limits(rows):
    paths = np.arange(5**5)
    values = {}
    for metric in ('hits', 'high', 'floor'):
        z = np.stack([np.array(r['scores'][metric])[paths % (5**j)]
                      for j, r in enumerate(rows)], axis=1)
        base = np.array([r['table']['carry'][metric] for r in rows])
        protected = ((z > 0) | (base == 0)).all(1)
        gains = {}
        for k in (1, 2, 3, 4):
            count = (z >= k).sum(1)
            gains[k] = dict(maximum=int(count.max()), protected=int(count[protected].max()),
                            carry=int(sum(base >= k)))
        values[metric] = dict(max_hits=int(z.sum(1).max()), protected_hits=int(z[protected].sum(1).max()),
            minimum=z.min(0).tolist(), per_offer=z.max(0).tolist(), reaches=gains,
            protected_paths=int(protected.sum()))
    return values


def main():
    plan = ROOT/'PHASE.md'
    base = ROOT/'results.json.gz'
    assert sha256(plan.read_bytes()).hexdigest() == LOCK and sha256(base.read_bytes()).hexdigest() == BASE
    study = json.loads(gzip.decompress(base.read_bytes()))
    assert src.pins(list(map(Path, study['pins']))) == study['pins']
    checks = {r['seed']: r for r in study['rows']}
    files = [plan, base, Path(__file__)]
    rows, stats, ceilings = [], {}, {}
    with run.runtime() as play, law.runtime(fork) as sim:
        for panel, source in film.PANELS.items():
            fit = json.loads((source.ROOT/'fit.json').read_bytes())
            ceilings[panel] = []
            for g, batch in enumerate(film.histories(files, panel)):
                results = history(play, sim, batch, fit, checks)
                ceilings[panel].append(limits(results))
                rows.extend(results)
                print(panel, g, ref.job.cpu(), flush=True)
            # Reuse the same motion audit, retaining the matched fixed control.
            sample = [dict(r, table={**checks[r['seed']]['table'], **r['table']})
                      for r in rows if r['panel'] == panel]
            from unittest.mock import patch
            with patch.object(screen, 'MODES', (*MODES, 'fixed')):
                stats[panel] = screen.summary(sample)
            print(panel, {k: v['hits'] for k, v in stats[panel].items()})
    with (ROOT/'phase.json.gz').open('xb') as f:
        record = dict(rows=rows, stats=stats, ceilings=ceilings, pins=src.pins(files), cpu=ref.job.cpu())
        f.write(gzip.compress(json.dumps(record, allow_nan=False).encode(), mtime=0))


if __name__ == '__main__':
    main()
