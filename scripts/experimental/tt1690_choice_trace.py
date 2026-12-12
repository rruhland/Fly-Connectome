"""Independently replay TT1651 choices and remove selected reward updates."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

ROOT = Path('artifacts/tt1690_choice_trace')
SOURCE = Path('artifacts/tt1651_shared_strokes')
CUTS = [Path('artifacts/tt1600_late_cuts'), Path('artifacts/tt1607_repeated_cuts')]


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def load():
    files = [SOURCE/'protocol.json', SOURCE/'summary.json', *(p/'summary.json' for p in CUTS)]
    plan, data, *cuts = [json.loads(f.read_text()) for f in files]
    assert data['protocol'] == digest(files[0])
    assert all(digest(Path(f)) == h for f, h in plan['pins'].items())
    assert plan['roles'][:3] == ['prior', 'online', 'frozen']
    train, test = data['rows'][:97], data['rows'][97:]
    assert len(test) == 52 and len({r['prefix'] for r in data['rows']}) == 149
    for key in ('release', 'launch'):
        assert {r[key] for r in train}.isdisjoint(r[key] for r in test)
    assert [r['panel'] for r in test] == ['1543']*29 + ['1605']*23
    last = None
    for r, c in zip(test, [r for d in cuts for r in d['rows']], strict=True):
        assert r['prefix'] == c['prefix'] and r['legal'][0] == c['paid']
        assert r['launch'] == c['launch']
        assert c['leg'] == (last['leg']+1 if last and last['launch'] == c['launch'] else 1)
        last = c
    files.append(Path(__file__).resolve().relative_to(Path.cwd()))
    return data, {str(f):digest(f) for f in files}


def weights(rows):
    x = np.array([r['early'] for r in rows])
    # Columns 1:6 are the plain and random controls, excluded here.
    y = np.array([[r['legal'][j] for j in (0,6,7,8,9)] for r in rows[:97]], float)
    k = np.exp(-np.sum(np.square(x[:,None] - x[None,:]), axis=2)/32)
    mean = (y.sum(0)+.5)/98
    mean[0] = .5
    centered = y-mean
    base = mean + k[97:,:97] @ np.linalg.solve(k[:97,:97]+.35*np.eye(97), centered)
    gram = centered.T @ centered + 2*np.eye(5)
    share = gram/np.sqrt(np.outer(gram.diagonal(),gram.diagonal()))
    return base, k[97:,97:], share


def pick(score):
    best = int(score.argmax())
    return best if score[0] < .5 and score[best] > score[0]+.1 else 0


def replay(test, fit, allow=(True, False), omit=None, reset=False, truncate=False):
    """Recompute all later decisions. Only the selected award updates the readout."""
    base, kernel, share = fit
    scores = base.copy()
    actions, paid = [], []
    changed = None
    for i, row in enumerate(test):
        if reset and i and test[i-1]['panel'] != row['panel']:
            scores[i:] = base[i:]
        if truncate and changed == row['launch']:
            actions.append(None)
            paid.append(None)
            continue
        a = pick(scores[i])
        actions.append(a)
        if a:
            changed = row['launch']
        reward = row['legal'][a+5 if a else 0]
        paid.append(reward)
        if reward in allow and i != omit:
            update = .35*(float(reward)-scores[i,a])*share[a]
            scores[i+1:] += kernel[i+1:,i,None]*update
    return dict(actions=actions, paid=paid, total=paid.count(True))


def report(data):
    test = data['rows'][97:]
    fit = weights(data['rows'])
    online = replay(test, fit)
    frozen = replay(test, fit, allow=())
    for i, (t, r) in enumerate(zip(test, data['learned']['out'], strict=True)):
        assert r['prefix'] == t['prefix']
        for slot, trial in enumerate([online, frozen], 1):
            assert trial['actions'][i] == r['picks'][slot]
            assert trial['paid'][i] == r['paid'][slot]
    wins = replay(test, fit, allow=(True,))
    losses = replay(test, fit, allow=(False,))
    omitted = [replay(test, fit, omit=i) for i in range(len(test))]
    trace = []
    after_change, after_loss = set(), set()
    for i, row in enumerate(test):
        a, b = online['actions'][i], frozen['actions'][i]
        launch = row['launch']
        legal = online['paid'][i]
        if a != b or legal != row['legal'][0]:
            # A direct effect requires the complete earlier action sequence to match.
            pivotal = [j for j,v in enumerate(omitted[:i])
                       if v['actions'][:i] == online['actions'][:i] and v['paid'][i] != legal]
            trace.append(dict(index=i, launch=launch, panel=row['panel'], online=a, frozen=b,
                              prior_paid=row['legal'][0], online_paid=legal, frozen_paid=frozen['paid'][i],
                              wins_only=wins['actions'][i], losses_only=losses['actions'][i],
                              pivotal_wins=[j for j in pivotal if online['paid'][j]],
                              pivotal_losses=[j for j in pivotal if not online['paid'][j]],
                              after_change=launch in after_change, after_loss=launch in after_loss))
        if a:
            after_change.add(launch)
        if not legal:
            after_loss.add(launch)
    truncated = replay(test, fit, truncate=True)
    subset = [i for i,a in enumerate(truncated['actions']) if a is not None]
    first = [i for i in subset if truncated['actions'][i]]
    delta = [int(truncated['paid'][i])-int(test[i]['legal'][0]) for i in first]
    pivotal = {}
    for j in subset:
        if j >= first[-1]:
            continue
        alt = replay(test, fit, truncate=True, omit=j)
        for i in first:
            if j < i and alt['actions'][:i] == truncated['actions'][:i] and alt['paid'][i] != truncated['paid'][i]:
                pivotal.setdefault(str(i), []).append(dict(index=j, launch=test[j]['launch'], paid=truncated['paid'][j]))
    return dict(online=online, frozen=frozen, wins_only=wins, losses_only=losses,
                reset=replay(test, fit, reset=True), trace=trace,
                first_change=dict(n=len(subset), changed=first, pivotal=pivotal, saved=delta.count(1),
                                  lost=delta.count(-1), online=truncated['total'],
                                  prior=sum(test[i]['legal'][0] for i in subset)))


if __name__ == '__main__':
    data, pins = load()
    result = report(data)
    ROOT.mkdir(exist_ok=True)
    (ROOT/'summary.json').write_text(json.dumps(dict(pins=pins, **result), separators=(',',':'))+'\n')
    print({k:v['total'] for k,v in result.items() if 'total' in v}, result['first_change'])
    for r in result['trace']:
        print(r)
