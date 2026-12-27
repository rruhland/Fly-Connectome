"""CL1755. Remember how slow movement predicted fast movement."""
from collections import deque
import gzip
import json
from pathlib import Path

import numpy as np

from . import table_observer as source, ready_credit as ref, observer_margin as capture
from .table_observer import train as base

ROOT = Path('artifacts/cl1755_strike_lookup')
MODES = ('reset', 'previous', 'uniform', 'local', 'reverse')
MARGIN = capture.ROOT/'results.json.gz'


class Memory:
    """Three independent local regressions. Only inputs and observed increments."""
    def __init__(self):
        self.rows = deque(maxlen=128)

    @staticmethod
    def key(initial):
        return np.cumsum(np.asarray(initial).reshape(3,8), axis=1)

    def teach(self, initial, du, q):
        change = np.diff(q, axis=0)
        assert len(du) == len(change) and 1 <= len(change) <= 5
        x = np.lib.stride_tricks.sliding_window_view(
            np.pad(du, ((7,0),(0,0))), 8, axis=0)[:, :, ::-1].transpose(1,0,2)
        residual = change.T - (x*initial.reshape(3,1,8)).sum(axis=2)
        self.rows.append((self.key(initial), x.transpose(0,2,1)@x,
                          (x*residual[:,:,None]).sum(axis=1)))

    def propose(self, state):
        bank = np.repeat(state[None], len(MODES), axis=0)
        if not self.rows:
            return bank
        keys, xx, xy = map(np.stack, zip(*self.rows, strict=True))
        distance = np.mean((keys-self.key(state[:24]))**2, axis=2)
        local = np.exp(-.5*distance/.25**2)
        recent = np.zeros_like(local)
        recent[-1] = 1.
        weights = np.stack([recent, np.ones_like(local), local])
        gram = np.einsum('mta,taij->maij', weights, xx)
        target = np.einsum('mta,tai->mai', weights, xy)
        delta = np.linalg.solve(gram+np.eye(8)/.12**2, target[...,None])[...,0].reshape(3,-1)
        bank[1:4,:24] += delta
        bank[4,:24] -= delta[2]
        return bank


def streams(files):
    for name, f, row, _ in ref.streams(base, files):
        yield name, f, row
    data = json.loads(gzip.decompress(MARGIN.read_bytes()))
    for item in data['rows']:
        f = item['prior']['film']
        if item['panel'] == 'remount':
            panel, path = 1749, capture.grip.Driver().path(item['group'], 'prior')
        else:
            panel, path = 1750, source.path(item['group'], 'prior')
        files.append(path)
        yield panel, f, json.loads(gzip.decompress(path.read_bytes()))[item['offer']]


def reissue(memory, start, play, sim, e, row, original):
    f = e['r']
    p, = e['p']
    hypotheses = memory.propose(start)
    x = np.repeat(base.fit.baseline(e)[None], len(hypotheses), axis=0)
    recorded, pos = play(p, e, x[:1], original)
    np.testing.assert_array_equal(recorded[0], e['tape'], err_msg=str(f['seed']))
    enc = np.array([r['encoder'] for r in row['trace'][16:]])/ref.STEP
    np.testing.assert_array_equal(np.floor(pos[0]/ref.STEP+.5), enc)
    cmd, position = play(p, e, x, hypotheses.copy())
    low, stop = f['start'], f['stop']
    if low is None or stop < len(enc):
        base.fit.motor.check_commands(e, cmd)
    else:
        assert abs(cmd).max() <= 34 and abs(cmd[:,:,1:4]-e['origin']).max() <= 34
        assert abs(np.diff(cmd, axis=1)).max() <= 8
        assert np.all(abs(np.diff(cmd[:,low-2:stop,1:4], n=2, axis=1)) <= e['x'][:, :1])
    changes = [int(np.any(t != cmd[0])) for t in cmd]
    before = len(memory.rows)
    if low is None:
        mae = None
        turn, issued, tail = [np.zeros(len(cmd), int)]*3
    else:
        end = min(low+5, stop, len(enc)-1)
        du = np.diff(recorded[0,low-1:end,1:4], axis=0)
        q = enc[low:end+1]
        mae = ref.errors(hypotheses[:,:24], du, q).mean(1)
        memory.teach(start[:24], du, q)
        turn, issued, tail = base.motion.motion(e, position, cmd)[1:]
    outcome = []
    for phase in range(-6, 7):
        h = sim(base.fit.timing.desynchronize(p, phase), cmd, e['setup'])
        outcome.append([base.run.fit.prev.count(h, e['deadline'], mm) for mm in (45, 50)])
    n, high = np.array(outcome).transpose(1,0,2)
    return dict(seed=f['seed'], group=f['group'], offer=f['offer'], support=before,
                mae=mae, pitch=cmd[:,:,1:4].astype(int), changed=changes, initial=hypotheses[:,:24],
                phases=n, high_phases=high, hits=n[6], high=high[6], floor=n.min(0),
                strong=high.min(0), turns=turn, issued=issued, tail=tail)


def summary(rows):
    active = [r for r in rows if r['mae'] is not None]
    n = np.stack([r['hits'] for r in rows])
    return dict(n=len(rows), measured=len(active), mae=np.mean([r['mae'] for r in active], 0),
                opening=(n > 0).sum(0), lost=((n == 0) & (n[:,:1] > 0)).sum(0),
                gained=((n > 0) & (n[:,:1] == 0)).sum(0),
                peak=np.max([r['tail'] for r in rows], 0),
                **{k:np.sum([r[k] for r in rows], 0)
                   for k in ('hits','high','floor','strong','turns','issued','changed')})


def main():
    files = [ROOT/'PROTOCOL.md', Path(__file__), MARGIN, source.TRAIN, base.fit.FIT,
             *base.run.sources(), *(Path(m.__file__) for m in (
             source, ref, capture, base, base.fit, base.fit.timing, base.fit.motor, base.motion,
             base.films, base.films.film, base.previous, capture.grip))]
    w = np.array(json.loads(base.run.BASE.read_bytes())['models']['free']['w'])
    constants = source.learned()
    rows, memory = [], Memory()
    with base.fit.runtime() as (play, sim):
        for name, f, row in streams(files):
            if not f['offer']:
                original = base.run.start(1)
            p = np.array(f['params'])
            e = base.films.film.example(f, row, 'recent', w)
            e.update(p=[p], setup=base.fit.law.calibration('constant', p[109], 2., 0.))
            start = source.state(row, 'table', None, constants)
            result = reissue(memory, start, play, sim, e, row, original)
            rows.append(dict(panel=name, **result))
            if len(rows)%20 == 0:
                print(len(rows), capture.score.past.job.base.cpu(), flush=True)
    assert len(rows) == 160
    stats = {str(k):summary([r for r in rows if r['panel'] == k])
             for k in (*ref.PANELS, 1749, 1750)}
    stats.update(all=summary(rows), first=summary([r for r in rows if r['offer'] == 0]),
                 later=summary([r for r in rows if r['offer'] > 0]),
                 changes=summary([r for r in rows if r['panel'] in (1726,1737,1749)
                                  and r['offer'] in (2,4)]))
    output = dict(rows=rows, stats=stats, modes=MODES, pins=base.src.pins(files),
                  cpu=capture.score.past.job.base.cpu())
    payload = json.dumps(output, default=lambda x:x.tolist(), allow_nan=False).encode()
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(payload, mtime=0))


if __name__ == '__main__':
    main()
