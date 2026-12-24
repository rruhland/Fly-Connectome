"""CL944. Motion time from early public encoder travel and issued commands."""
from pathlib import Path
from time import process_time

import numpy as np

from . import phase_memory_trials as trial, timing_transfer_score as earlier
from .phase_memory_trials import ROOT
from .timing_transfer_score import policy, load, digest, worker

ROLES = ('carry', 'prefix', 'previous', 'raw', 'reward', 'lead0', 'lead1', 'lead2', 'lead3')


def design(q0, ref, u):
    # Inputs available at command six. Include magnitude to learn saturation.
    v = np.asarray(u).reshape(len(q0), -1)
    return np.column_stack((np.ones(len(v)), (q0-ref)/.02, v, v*abs(v)))


def train(rows):
    q = policy.motion.encoder(np.array([r['q'][0] for r in rows]))
    u = np.array([r['tape'][:6] for r in rows])
    ref = np.array([r['ref'] for r in rows])
    x = design(q[:, 0], ref, u)
    y = (q[:, 1:]-q[:, :1]).reshape(len(rows), -1)
    return np.linalg.solve(x.T@x+.01*np.eye(x.shape[1]), x.T@y)


def likelihood(q, template):
    travel = q-q[:, :1]
    templ = np.concatenate([np.zeros_like(template[:, :1]), template], axis=1)
    paths = templ[:, np.maximum(np.arange(1, 7)[None]-np.arange(4)[:, None], 0)]
    square = np.mean((travel[:, None, 1:]-paths)**2, axis=(2, 3))
    loglike = -.5*(square-square.min(1, keepdims=True))/.006**2
    return np.exp(loglike)


def choose(observations, role):
    p = np.full(4, .25)
    acts = []
    for evidence in observations:
        prior = np.full(4, .25) if role == 'prefix' else .8*p+.05
        p = prior*evidence
        p /= p.sum()
        acts.append(int(np.argmax(prior if role == 'previous' else p)))
    return acts


def decisions(rows, limits, training, source, models):
    q = policy.motion.encoder(np.array([r['q'] for r in rows]).reshape(-1, 7, 5))
    u = np.repeat([r['tape'][:6] for r in rows], 4, axis=0)
    ref = np.repeat([r['ref'] for r in rows], 4, axis=0)
    template = (design(q[:, 0], ref, u)@train(training)).reshape(-1, 6, 5)
    raw = np.cumsum(u*limits[0, :5], axis=1)
    value = policy.Values(np.array(source['train']), np.array(source['pay']))
    features = policy.response(models, q, ref, u, limits)
    old = np.argmax([value.predict(x) for x in features], axis=1)
    return (likelihood(q, template).reshape(-1, 4, 4), likelihood(q, raw).reshape(-1, 4, 4),
            old.reshape(-1, 4))


def schedule(game, evidence, raw, old, switched):
    idx = np.arange(len(game))
    picks = {k: np.full(old.shape, -1, int) for k in ROLES}
    for rotation in range(4):
        body = (rotation+(game//4 if switched else 0*game))%4
        for k in ROLES:
            if k.startswith('lead'):
                action = int(k[-1])
            elif k == 'reward':
                action = old[idx, body]
            else:
                obs = raw if k == 'raw' else evidence
                action = choose(obs[idx, body], k)
            picks[k][idx, body] = action
    return picks


def grade(rows, signals, switched):
    games = np.array([r['game'] for r in rows])
    choices = schedule(games, *signals, switched)
    award = np.array([r['outcome'] for r in rows])
    baseline = award[:, :, 0, 0]
    assert baseline[:, 0].sum() == 159
    idx = np.arange(len(rows))[:, None]
    lag = np.array([b[1] for b in trial.BODIES])
    variation = np.array([r['variation'] for r in rows])
    stats = {}
    for k, act in choices.items():
        z = award[idx, np.arange(4)[None], act]
        won, stable = z[:, :, 0], z.all(2)
        delta = award[idx, np.arange(4)[None], choices['carry'], 0].astype(int)-won
        best = max([0]+[int(delta[games == i].sum()) for i in range(24)])
        stats[k] = dict(legal=int(won.sum()), stable=int(stable.sum()), by_body=won.sum(0).tolist(),
            robust=stable.sum(0).tolist(), saved=(won & ~baseline).sum(0).tolist(),
            lost=(~won & baseline).sum(0).tolist(), exact=int((act == lag).sum()),
            first=int(won[games < 4].sum()), revisit=int(won[games >= 16].sum()),
            change=int((act != choices['carry']).sum()), without_best=int(delta.sum())-best,
            variation=float(variation[idx, act].mean()))
    a, p = stats['carry'], stats['prefix']
    b = max((stats[k] for k in ROLES[-4:]), key=lambda s: (s['legal'], s['stable']))
    return dict(stats=stats, choices={k: x.tolist() for k, x in choices.items()},
                transfer=a['legal'] > b['legal'] and a['stable'] >= b['stable'] and a['lost'][0] <= 1,
                memory=a['legal'] >= p['legal']+2 and a['stable'] >= p['stable'] and p['without_best'] > 0,
                smooth=a['variation'] <= stats['lead0']['variation']*1.1)


def inputs(files):
    training, source, _, _, _ = earlier.inputs(files)
    shards = [load(ROOT/f'case-{i}.json.gz', files) for i in range(4)]
    rows = sorted([r for d in shards for r in d['rows']], key=lambda r: (r['game'], r['leg']))
    assert len(rows) == len({(r['id'], r['leg']) for r in rows}) == 183
    assert all(d['limits'] == shards[0]['limits'] for d in shards)
    limits = np.array(shards[0]['limits'])
    experience, _ = policy.practice.load(files)
    seen = ({r['id'] for r in training} | set(experience['launch']) |
            set(load(policy.job.ROOT/'results.json', files)['launch']))
    assert not seen & {r['id'] for r in rows}
    models = policy.motion.practice(experience['q'], experience['ref'])
    return rows, decisions(rows, limits, training, source, models), sum(d['cpu'] for d in shards)


def main():
    start = process_time()
    files = {Path(m.__file__) for m in (trial, earlier, policy, policy.motion, policy.motion.dynamics)}
    files.add(Path(__file__))
    rows, signals, cpu = inputs(files)
    result = {}
    for key, switched in [('separate', False), ('switch', True)]:
        result[key] = d = grade(rows, signals, switched)
        print(key, d['transfer'], d['memory'], d['smooth'])
        for k, s in d['stats'].items():
            print(k, s['legal'], s['stable'], s['by_body'], s['exact'], s['without_best'], round(s['variation'], 2))
    worker._write(ROOT/'results.json', dict(**result, cpu=cpu+process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    main()
