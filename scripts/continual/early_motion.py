"""CL927. Anticipate the learner's own movements from past optical receipts."""
from pathlib import Path
from time import process_time
import numpy as np

from . import preparation_time as timing
from .preparation_time import prior, engine, load, worker, digest

ROOT = Path('artifacts/cl927_early_motion')
ROLES = ('carry', 'fixed', 'cold', 'scrambled', 'still')
SCALE = np.array([.15, .20, .20, .8, 1., 1.])


def read(samples, delay):
    first = None
    for i, (x, cue) in enumerate(samples):
        if cue:
            return i, None
        if first is None and x is not None and x[4] < -.85:
            first = (i, x)
        if first is not None and i-first[0] >= delay:
            a = np.asarray(first[1])/SCALE
            if delay:
                a = np.r_[a, np.asarray(x if x is not None else first[1])/SCALE]
            return i, a
    raise ValueError('missing cue')


def predict(history, key, scrambled=False):
    if key is None or len(history) < 8:
        return np.zeros(5)
    delta = np.array([x for x, _ in history])-key
    target = np.array([y for _, y in history])
    if scrambled:
        target = np.roll(target, len(history)//2, axis=0)
    cost = (delta**2).sum(1)
    idx = np.argsort(cost, kind='stable')[:32]
    w = np.exp(-.5*(cost[idx]-cost[idx[0]])/max(.2, cost[idx[7]]*.5))
    x = np.column_stack((np.ones(len(idx)), delta[idx]))
    gram = x.T@(w[:, None]*x) + np.diag([0.]+[.08]*len(key))
    return np.linalg.solve(gram, x.T@(w[:, None]*target[idx]))[0]


def grade(rows):
    tests = [r for r in rows if r['panel']]
    group = [r for r in rows if r['opened']]
    def stats(sample, role):
        y = np.array([r['rate'] for r in sample])
        p = np.array([r['pred'][role] for r in sample])
        lead = np.array([r['lead'] for r in sample])
        strong = abs(y[:, 0]) > .01
        correct = (p[:, 0]*y[:, 0] > 0.) & strong
        return dict(n=len(sample), error=float(np.linalg.norm(p-y, axis=1).mean()),
                    strong=int(strong.sum()), correct=int(correct.sum()),
                    timely=int((correct & (lead >= 4)).sum()), median=float(np.median(lead)),
                    missing=sum(r['key'] is None for r in sample))
    scores = {k: stats(tests, k) for k in ROLES}
    c = scores['carry']
    special = stats(group, 'carry')
    return dict(scores=scores, special=special, advance=c['error'] <= .7*min(scores[k]['error']
        for k in ('still', 'scrambled')) and c['correct'] >= .9*c['strong'] and special['timely'] >= 8,
        transfer=c['error'] < min(scores[k]['error'] for k in ('fixed', 'cold')))


def evaluate(panels, delay, opened, step):
    practice, current, rows = [], [], []
    for panel, games in enumerate(panels):
        for game in games:
            p, = game['points']
            obs = p['obs']
            for leg, (previous, request) in enumerate(zip(game['requests'], game['requests'][1:]), 1):
                tick = request['tick']
                credit = next(k for k in range(previous['tick']+1, tick+1) if obs[k][0])
                at, key = read(((obs[k][1], k == tick) for k in range(credit, tick+1)), delay)
                histories = dict(carry=practice+current, fixed=practice, cold=current,
                                 scrambled=practice+current, still=[])
                pred = {k: predict(h, key, k == 'scrambled').tolist() for k, h in histories.items()}
                # Read labels after all predictions. Only CL909 carry is scored within practice.
                commands = np.array(p['actions'][tick:tick+6])[:, :5]
                assert len(commands) == 6
                y = commands.mean(0)*step
                uid = p['card']['id']
                rows.append(dict(panel=panel, id=uid, leg=leg, lead=tick-credit-at, pred=pred,
                    rate=y.tolist(), key=None if key is None else key.tolist(), opened=(uid, leg) in opened))
                if key is not None:
                    (current if panel else practice).append((key, y))
    assert len(rows) == 272 and sum(r['opened'] for r in rows) == len(opened) == 12
    return dict(rows=rows, report=grade(rows))


def main():
    start = process_time()
    files = {ROOT/'PROTOCOL.md', Path(__file__), Path(engine.motor.__file__), engine.motor.BANK}
    check = load(timing.ROOT/'results.json', files)
    opened = {(r['id'], r['leg']) for r in check['rows']
              if not r['won'] and r['first']['feasible'] and not r['cue']['feasible']}
    panels = [load(p, files)['games'] for p in prior.states.PANELS]
    step = engine.motor.Motor(False).limits[0, :5]
    result = {str(d): evaluate(panels, d, opened, step) for d in (0, 2)}
    for k, v in result.items():
        print(k, v['report'])
    worker._write(ROOT/'results.json.gz', dict(result=result, cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    main()
