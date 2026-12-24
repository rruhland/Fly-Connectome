"""CL934. Predict the next optical opportunity from the current stroke."""
from pathlib import Path
from time import process_time

import numpy as np

from . import pace_credit as pairs, stroke_states as source
from .pace_credit import proof, train, digest, motor, _write

ROOT = Path('artifacts/cl934_reply_effect')
SCALE = np.array([.20, .18, .20, .8, 1., 1.])
ROLES = ('carry', 'cue', 'fixed', 'cold', 'scrambled', 'constant')


def crossing(packets):
    for i, x in enumerate(packets):
        if x is not None and x[4] > .85 and x[1] >= 0.:
            return i, np.array(x)
    return None, None


def observe(g):
    requests = iter(g['requests'])
    for k, point in enumerate(g['points']):
        obs = point['obs']
        offset = sum(len(p['obs']) for p in g['points'][:k])
        moves = [next(requests) for _ in range(point['offers'])]
        for j, (r, following) in enumerate(zip(moves, moves[1:])):
            t, end = r['tick']-offset, following['tick']-offset
            i, x = crossing(o[1] for o in obs[t:end])
            # Separate descriptive checks. These never enter predict().
            credit = next(s for s in range(t+1, end+1) if obs[s][0])
            inward = next(s for s in range(credit, end+1) if obs[s][1] and obs[s][1][4] < -.85)
            q, ref = np.array(obs[inward][2:4])[:, :5]
            placement = point['placements']['delivered'][j+1]
            fault = not any(o[0] for o in obs[end+1:])
            assert fault == (not placement['near_landed'])
            yield (k, j), dict(cue=np.array(r['choice']['f']), exit=x,
                goal=np.array(following['choice']['f']), fault=fault,
                before=None if i is None else inward-t-i, recovery=float(np.linalg.norm(q-ref)),
                from_ready=float(np.linalg.norm(q-np.array(obs[0][3][:5]))),
                bounce=placement['near_bounce']['ball'][:2], contact=placement['near_contact'] is not None)
    assert next(requests, None) is None


def predict(history, cue, exit_packet, role):
    if not history:
        return np.array([0., 1., .4, 0., -3., 0., .15])
    y = np.array([np.r_[r['goal'], float(r['fault'])] for r in history])
    mean = y.mean(0)
    if role == 'constant':
        return mean
    cost = (((np.array([r['cue'] for r in history])-cue)/motor.SCALE)**2).sum(1)
    if role != 'cue' and exit_packet is not None:
        err = np.array([np.sum(((r['exit']-exit_packet)/SCALE)**2)
                        if r['exit'] is not None else np.inf for r in history])
        if role == 'scrambled':
            err = np.roll(err, len(err)//2)
        if np.isfinite(err).any():
            cost = cost+err
    ids = np.argsort(cost, kind='stable')[:32]
    width = max(1., cost[ids[min(7, len(ids)-1)]])
    if not np.isfinite(width):
        return mean
    w = np.exp(-(cost[ids]-cost[ids[0]])/width)
    return (w@y[ids]+mean)/(w.sum()+1.)


def analyze(training, games, original, matches):
    current, rows, paired = [], [], []
    for i, (game, other, m) in enumerate(zip(games, original, matches, strict=True)):
        reference = dict(observe(other))
        pending = None
        for key, r in observe(game):
            predictions = {}
            for role in ROLES:
                h = training if role == 'fixed' else current if role == 'cold' else training+current
                predictions[role] = predict(h, r['cue'], r['exit'], role).tolist()
            rows.append(dict(i=i, key=key, observed=r['goal'].tolist(), fault=r['fault'],
                             missing=r['exit'] is None, lead=r['before'], predictions=predictions))
            if m.get('both') and key == (m['point'], m['leg']):
                assert m['matched']
                v = reference[key]
                np.testing.assert_array_equal(r['cue'], v['cue'])
                alt = predict(training+current, v['cue'], v['exit'], 'carry')
                paired.append(dict(i=i, observed=(r['goal']-v['goal']).tolist(),
                    predicted=(np.array(predictions['carry'][:6])-alt[:6]).tolist(),
                    fault=[r['fault'], v['fault']], contact=[r['contact'], v['contact']],
                    recovery=[r['recovery'], v['recovery']], ready=[r['from_ready'], v['from_ready']],
                    bounce=float(np.linalg.norm(np.subtract(r['bounce'], v['bounce'])))))
            # The previous example needs this outgoing stroke's eventual receipt.
            # Write one example late so even a crossing before credit is causal.
            if pending is not None:
                current.append(pending)
            pending = r
        if pending is not None:
            current.append(pending)
    return rows, paired


def grade(rows, paired):
    goal = np.array([r['observed'] for r in rows])
    outcome = np.array([r['fault'] for r in rows], float)
    scores = {}
    for k in ROLES:
        p = np.array([r['predictions'][k] for r in rows])
        scores[k] = dict(rmse=float(np.mean(((p[:, :6]-goal)/motor.SCALE)**2)**.5),
                         brier=float(np.mean((p[:, 6]-outcome)**2)))
    diff = np.array([r['observed'] for r in paired])
    p = np.array([r['predicted'] for r in paired])
    lost = np.array([r['fault'] for r in paired], int)
    detail = dict(n=len(paired), wins=int((lost[:, 1] > lost[:, 0]).sum()),
        losses=int((lost[:, 0] > lost[:, 1]).sum()), bounce=float(np.median([r['bounce'] for r in paired])),
        zero=float(np.mean((diff/motor.SCALE)**2)**.5),
        rmse=float(np.mean(((diff-p)/motor.SCALE)**2)**.5),
        recovery=np.median([r['recovery'] for r in paired], axis=0).tolist(),
        ready=np.median([r['ready'] for r in paired], axis=0).tolist())
    a = scores['carry']
    passed = (a['rmse'] <= .9*min(scores[k]['rmse'] for k in ('cue', 'scrambled'))
              and a['brier'] < scores['constant']['brier'] and detail['rmse'] < detail['zero'])
    return dict(n=len(rows), missing=sum(r['missing'] for r in rows), scores=scores,
                contrast=detail, passed=passed)


def main():
    start = process_time()
    files = {Path(__file__), ROOT/'PROTOCOL.md', Path(motor.__file__), Path(source.__file__),
             Path(pairs.__file__)}
    old = train.load(pairs.ROOT/'results.json.gz', files)['credit']['original']['rows']
    training = [r for path in source.PANELS for g in train.load(path, files)['games'] for _, r in observe(g)]
    games, original = [train.load(proof.play(i), files)['games'] for i in (0, 1)]
    rows, matched = analyze(training, games, original, old)
    assert len(training) == 272 and len(rows) == 136 and len(matched) == 21
    result = grade(rows, matched)
    print(result)
    _write(ROOT/'results.json.gz', dict(**result, rows=rows, matched=matched, cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    main()
