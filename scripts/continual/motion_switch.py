"""CL1618. Causal retrieval after five public movement intervals, offline only."""
import gzip
from itertools import product
import json
from pathlib import Path

import numpy as np

from . import recent_motion as previous
from .recent_motion import trial, motor, run, src, ref, law, fork, STEP, audit

ROOT = Path('artifacts/cl1618_motion_switch')
MODES = (*previous.MODES, 'short', 'full', 'intervention')
WINDOW = 5


def choose(saved, prior, q, du):
    """Read just the current prefix. The returned index identifies a past activation."""
    assert q.shape == (WINDOW+1, 3) and du.shape == (WINDOW, 3)
    models = [*range(len(saved)-1, -1, -1)]
    models.insert(min(1, len(models)), -1)
    costs = []
    for j in models:
        _, error = trial.observe(prior if j < 0 else saved[j], q, du)
        costs.append(float(np.minimum(error, 4*STEP).sum()))
    full = models[np.argmin(costs)]
    short = models[np.argmin(costs[:2])]
    return dict(models=models, costs=costs, full=full, short=short)


def lock(x, pitch):
    """Encode executed steps as fixed commands for reconstructing controller state."""
    v = np.diff(pitch, axis=0)
    prev = np.vstack([np.zeros(3), v[:-1]])
    frozen = x.copy()
    frozen[:len(v), 2:] = 0.
    frozen[:len(v), 2::11] = v - .32*prev + .10*(pitch[:-1]-pitch[0])
    return frozen


def retrieve(play, p, e, x, banks, prior):
    start = e['r']['start']
    if start is None:
        return np.repeat(e['tape'][None], 3, axis=0), None
    # Collect the same prefix the recent controller would actually have enacted.
    end = start + WINDOW
    assert end < e['stop']
    local = dict(e, tape=e['tape'][:end+1], stop=end)
    state = np.stack([b[-1] if b else prior for b in banks])
    u, measured = play(p, local, np.repeat(x[None,:WINDOW], 2, axis=0), state)
    obs = STEP*np.floor(measured[:,start:]/STEP+.5)
    pitch = u[:,start-1:end,1:4]
    selection = [choose(b, prior, q, np.diff(v, axis=0)*STEP)
                 for b, q, v in zip(banks, obs, pitch, strict=True)]
    # Rebuild the chosen posterior through the exact same actions and receipts.
    # The third trajectory is the short decision on the full player's own history.
    branches = [(0,'short'), (1,'full'), (1,'short')]
    states, fixed = [], []
    for i, mode in branches:
        index = selection[i][mode]
        states.append(prior if index < 0 else banks[i][index])
        fixed.append(lock(x, pitch[i]))
    tape, q = play(p, e, np.stack(fixed), np.stack(states))
    np.testing.assert_array_equal(tape[:,:end], u[[0,1,1],:end])
    np.testing.assert_array_equal(q[:,:end+1], measured[[0,1,1]])
    if selection[1]['full'] == selection[1]['short']:
        np.testing.assert_array_equal(tape[1], tape[2])
    for bank, a, readings in zip(banks, tape[:2], q[:2], strict=True):
        enc = STEP*np.floor(readings[start:]/STEP+.5)
        du = np.diff(a[start-1:,1:4], axis=0)*STEP
        posterior, _ = trial.observe(prior, enc, du)
        bank.append(posterior)
    return tape, selection


def event(play, sim, e, p, x, bank, banks, prior, old, constant):
    r = e['r']
    start = r['start']
    a = previous.advance(play, e, p, x, bank, prior, not banks[0])
    b, choices = retrieve(play, p, e, x, banks, prior[0])
    tape = np.concatenate([a, b])
    scores = run.fit.prev.count(sim(p, tape, e['setup']), e['deadline'])
    if constant:
        assert (r['seed'],r['offer']) == (old['seed'],old['offer'])
        np.testing.assert_array_equal(a[:,:,1:4], old['tape'])
        np.testing.assert_array_equal(scores[:len(a)], old['scores'])
    if len(banks[0]) <= 1:
        np.testing.assert_array_equal(b, np.broadcast_to(a[1], b.shape))
    motion = []
    cache = {}
    for u in tape:
        k = u.tobytes()
        if k not in cache:
            if start is not None:
                assert abs(u).max() <= 34 and abs(np.diff(u,axis=0)).max() <= 8
                assert abs(u[e['stop']-1]-u[e['stop']-2]).max() <= 4
                assert np.all(u[e['stop']:] == u[e['stop']-1])
            cache[k] = None if start is None else audit.motion(p, u, start, e['stop'])
        motion.append(cache[k])
    return dict(seed=r['seed'], offer=r['offer'], start=start, choices=choices,
                scores=scores.tolist(), motion=motion, tape=tape[:,:,1:4].astype(int).tolist())


def episodes(play, sim, history, model, player, w, prior, old):
    # Share identical histories once. Branch only at a new response assignment.
    assert [e['r']['offer'] for e in history] == list(range(6))
    root = history[0]
    cache = {(): (prior, [[],[]], [])}
    for layout in product(trial.ARMS, repeat=3):
        for i, arm in enumerate(layout):
            key = layout[:i+1]
            if key in cache:
                continue
            bank, banks, rows = cache[key[:-1]]
            bank, banks, rows = bank.copy(), [b.copy() for b in banks], rows.copy()
            for j in (2*i, 2*i+1):
                e = history[j]
                p = trial.response(e['r']['params'], model, arm)
                x = e['x'] if player=='capped' else motor.values(e,w[None])[0]
                rows.append(event(play, sim, e, p, x, bank, banks, prior,
                                  old[arm]['events'][j], len(set(key))==1))
            cache[key] = bank, banks, rows
        yield dict(layout=list(layout), player=player, group=root['r']['group'],
                   panel=root['panel'], events=cache[layout][2])


def panels(rows):
    for r in rows:
        a,b,c = r['layout']
        if a==b==c:
            yield 'constant', r, r['events']
            yield 'first', r, r['events'][:1]
        # Count each unique prefix ending in a first switch at the middle visit once.
        if a!=b and c==b:
            yield 'middle', r, r['events'][2:4]
        yield 'last', r, r['events'][4:]
        if b!=c:
            yield 'switch', r, [next(e for e in r['events'][4:] if e['start'] is not None)]
            if a==c:
                yield 'return', r, r['events'][4:]
                yield 'return_1', r, r['events'][4:5]
                yield 'return_2', r, r['events'][5:]
                yield 'return_active', r, [next(e for e in r['events'][4:] if e['start'] is not None)]
            elif a!=b:
                yield 'novel', r, r['events'][4:]


def summary(items):
    full = MODES.index('full')
    n = np.array([e['scores'] for _,e in items])
    groups = np.array([r['group'] for r,_ in items])
    motion = [e['motion'] for _,e in items if e['start'] is not None]
    choices = [e['choices'][1] for _,e in items if e['choices']]
    v = n[:,full]
    table = {}
    for j,m in enumerate(MODES):
        h = n[:,j]
        d = v-h
        table[m] = dict(hits=int(h.sum()), reached=[int(sum(h>=k)) for k in (1,2,3)],
            gain=int(d.clip(min=0).sum()), loss=int(-d.clip(max=0).sum()),
            won=int(sum((v>0)&(h==0))), displaced=int(sum((v==0)&(h>0))),
            omit=[int(d[groups!=i].sum()) for i in range(4)],
            rapid=sum(a[j]['measured']['rapid'] for a in motion),
            tail=max(a[j]['hold_deg'] for a in motion),
            speed=float(np.median([a[j]['measured']['speed'] for a in motion])),
            jerk=float(np.median([a[j]['measured']['jerk_per_speed'] for a in motion])))
    return dict(offers=len(items), active=len(motion),
                older=sum(c['full']!=c['short'] for c in choices),
                fresh=sum(c['full']==-1 for c in choices),
                changed=sum(e['tape'][full]!=e['tape'][-1] for _,e in items), table=table)


def report(rows):
    out = {}
    for player in trial.PLAYERS:
        data = {}
        for name,r,events in panels(z for z in rows if z['player']==player):
            data.setdefault(name,[]).extend((r,e) for e in events)
        out[player] = {k:summary(t) for k,t in data.items()}
    return out


def main():
    archive = previous.ROOT/'results.json.gz'
    saved = json.loads(gzip.decompress(archive.read_bytes()))
    files = [Path(k) for k in saved['pins'] if ':' not in k]
    assert all(saved['pins'][k]==h for k,h in src.pins(files).items())
    files += [archive, Path(previous.__file__), Path(__file__), ROOT/'PROTOCOL.md']
    # Only the public fitted shape and prior are needed. No recordings.
    model = np.array(json.loads((trial.shape.ROOT/'results.json').read_bytes())['fits']['shape'])
    w = np.array(json.loads((motor.ROOT/'fit.json').read_bytes())['w'])
    prior = run.start(len(previous.MODES))
    generic = trial.training.prior({},'cold')
    prior[previous.MODES.index('generic')] = np.r_[generic['mean'],np.ravel(generic['P'])]
    rows = []
    with run.runtime() as play, law.runtime(fork) as sim:
        for history in motor.histories(files, True):
            for player in trial.PLAYERS:
                originals = {z['arm']:z for z in saved['rows'] if z['player']==player
                     and z['panel']==history[0]['panel'] and z['group']==history[0]['r']['group']}
                rows.extend(episodes(play,sim,history,model,player,w,prior,originals))
            print('histories',len(rows),ref.job.cpu(),flush=True)
    assert len(rows)==432
    stats = report(rows)
    data = dict(stats=stats, rows=rows, modes=MODES, pins=src.pins(files))
    # Include the main serialization/compression pass in CPU accounting.
    raw = json.dumps(data,allow_nan=False).encode()
    with (ROOT/'results.json.gz').open('xb') as target, gzip.GzipFile(
            fileobj=target,mode='wb',mtime=0,compresslevel=4) as f:
        f.write(raw[:-1])
        f.write(b',"cpu":'+str(ref.job.cpu()).encode()+b'}')
    for player,t in stats.items():
        print(player, [(k,v['hits'],v['reached'][1]) for k,v in t['return']['table'].items()])


if __name__=='__main__':
    main()
