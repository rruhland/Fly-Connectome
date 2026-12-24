"""CL921. Predict action risk before execution, updating only after the receipt."""
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import landing_freedom as spatial, arrival_clock as camera
from .landing_freedom import study, states, memory, worker, engine, load, digest

ROOT = Path('artifacts/cl921_stroke_risk')
ROLES = ('carry', 'fixed', 'cold', 'scrambled', 'arrival', 'frequency')


def vote(distance, outcomes):
    w = np.exp(-.5*np.square(distance))
    return float((.15+w@outcomes)/(1.+w.sum()))


def forecast(history, x):
    # The first packet predicts the later cue jointly with the time it will
    # have left to act. Never supply the actual delay before that cue.
    history = [r for r in history if r['first'] is not None]
    if len(history) < 8:
        return x
    early = np.array([r['first'] for r in history])
    target = np.array([r['cue'] for r in history])
    ids, w = memory.address(early, x)
    f = x+w@(target-early)[ids]
    f[2] = np.clip(f[2], .20, .75)
    return f


def radius(bank, arm, shift, ref, f):
    idx, w = memory.address(bank[0], f)
    return spatial.offset(arm, shift, ref, dict(f=f, code=w@bank[1][idx]))


def predict(history, f, gap, role):
    if not history:
        return .15
    y = np.array([r['fault'] for r in history], float)
    if role == 'frequency':
        d = np.zeros(len(y))
    elif role == 'arrival':
        d = np.linalg.norm((np.array([r['cue'] for r in history])-f)/memory.SCALE, axis=1)
    else:
        d = (np.array([r['radius'] for r in history])-gap)/.015
    if role == 'scrambled':
        y = np.roll(y, len(y)//2)
    return vote(d, y)


def grade(rows, timing):
    y = np.array([r['fault'] for r in rows])
    lead = np.array([r['lead'] if timing == 'early' else 0 for r in rows])
    out = {}
    for role in ROLES:
        p = np.array([r[timing][role] for r in rows])
        warn = p >= .5
        out[role] = dict(brier=float(np.mean((p-y)**2)), true=int((warn & y).sum()),
            false=int((warn & ~y).sum()), advance=int((warn & y & (lead >= 4)).sum()))
    c = out['carry']
    passed = (c['brier'] <= .90*min(out[k]['brier'] for k in ('arrival', 'frequency'))
              and c['brier'] < out['scrambled']['brier'] and c['true'] > c['false']
              and 2*c['true'] >= y.sum() and (timing == 'decision' or 2*c['advance'] >= y.sum()))
    return dict(stats=out, passed=bool(passed), transfer=bool(passed and
        c['brier'] < min(out[k]['brier'] for k in ('cold', 'fixed'))))


def main():
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1065_rotary_transfer as body
    start = process_time()
    files = {Path(__file__), ROOT/'PROTOCOL.md', body.MODEL, engine.forecast.optics.gap.DATA}
    files.update(Path(m.__file__) for m in (study, states, memory, camera, spatial, spatial.fit,
        engine, body, study.prior))
    arm, shift = body.Arm(), engine.load_shift()
    bank, excluded, _ = study.prior.training(files)
    earlier, current = [], []
    for panel, path in enumerate(states.PANELS):
        for i, g in enumerate(load(path, files)['games']):
            p, = g['points']
            assert p['card']['id'] not in excluded
            obs = p['obs']
            for j, r in enumerate(g['requests']):
                if not j:
                    continue
                t = r['tick']
                credit = next(k for k in range(g['requests'][j-1]['tick']+1, t+1) if obs[k][0])
                first = next(k for k in range(credit, t+1) if obs[k][1] and obs[k][1][4] < -.85)
                try:
                    x = camera.flight(obs[first][1])[0]
                except ValueError:
                    x = None
                row = dict(game=i, leg=j, lead=t-first, first=x.tolist() if x is not None else None, early={})
                if panel:
                    for role in ROLES:
                        history = earlier if role == 'fixed' else current if role == 'cold' else earlier+current
                        if x is None:
                            row['early'][role] = .15
                            continue
                        f = forecast(history, x)
                        gap = radius(bank, arm, shift, np.array(obs[0][3]), f)
                        row['early'][role] = predict(history, f, gap, role)
                f = np.array(r['choice']['f'])
                gap = radius(bank, arm, shift, np.array(obs[t][3]), f)
                row.update(cue=f.tolist(), radius=gap, decision={})
                if panel:
                    for role in ROLES:
                        history = earlier if role == 'fixed' else current if role == 'cold' else earlier+current
                        row['decision'][role] = predict(history, f, gap, role)
                # The next request starts after this public legal return
                # or in a new game after the terminal fault.
                row['fault'] = j == g['returns']
                (current if panel else earlier).append(row)
    assert (len(earlier), len(current)) == (159, 113)
    stats = {}
    for k, panel in (('all', current), ('opening_half', [r for r in current if r['game'] < 12])):
        stats[k] = {timing: grade(panel, timing) for timing in ('early', 'decision')}
        print(k, stats[k])
    worker._write(ROOT/'results.json', dict(stats=stats, rows=current, previous=earlier, cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    main()
