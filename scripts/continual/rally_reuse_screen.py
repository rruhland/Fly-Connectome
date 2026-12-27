"""CL1777. Select only among identical native approach interventions from CL1609."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import rally_reuse as policy
from .rally_reuse import ROOT, ROLES

PRACTICE = ROOT.parent/'cl909_intercept_games/carry/live-3.json.gz'
TEST = ROOT.parent/'cl1609_split_pace/trials.json.gz'
HISTORY = {914: ROOT.parent/'cl914_stroke_replication/carry/live-0.json.gz',
           1102: ROOT.parent/'cl1102_inward_play/original/live-0.json.gz'}
LOCKS = {ROOT/'PROTOCOL.md': policy.LOCK,
         PRACTICE: '6f9a2f1e228a675489a8a7e4cef39c375df269099e0f7f0106107d296ff064e9',
         TEST: 'a61341c71c3e5d907029d01b38ed94b375276fea48d3d5ec764a7df7262c3a2f',
         HISTORY[914]: 'fd3ef224dbcee867b5c69c9e09f9d0318ce0fb422cb219ff50ce5c071ef36808',
         HISTORY[1102]: '53bf78eb8bb2e2c91b949a1aa5d9bf717a7ca658c1037f5f8908e20462e72ad1'}
TRAIN = [ROOT.parent/f'cl908_intercept_memory/train-{i}.npz' for i in range(4)]
SCREEN = ROOT/'screen.json'


def digest(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def pins(files):
    return {str(p.resolve().relative_to(Path.cwd())): digest(p) for p in sorted(files)}


def read(path):
    with gzip.open(path) as f:
        return json.load(f)


def bank():
    examples = []
    for path in TRAIN:
        with np.load(path) as data:
            examples.append((data['keys'], data['coordinates']))
    return tuple(map(np.vstack, zip(*examples)))


def movement(q, u):
    result = {}
    for key, v in [('measured', np.diff(q, axis=0)), ('issued', u)]:
        turns = (v[:-1]*v[1:]<0) & (np.minimum(abs(v[:-1]), abs(v[1:]))>.001)
        speed = v*60 if key == 'measured' else v
        result[key] = dict(rapid=sum(int((np.diff(np.flatnonzero(x))<=3).sum()) for x in turns.T),
                           turns=int(turns.sum()), variation=float(abs(np.diff(speed, axis=0)).sum()),
                           rms=float(np.sqrt((speed**2).mean())),
                           jerk=float(np.sqrt((np.diff(speed, n=2, axis=0)**2).mean()/
                                              max(1.e-16, (speed**2).mean()))*3600))
    return result


def evaluate(rows, prior, motor):
    players = {k: policy.Timing(prior, k) for k in ROLES}
    result = []
    for r in rows:
        packet = np.array(r['x'])
        if r['leg'] == 1:
            for m in players.values():
                m.start()
        guesses = {k: m.choose(packet) for k, m in players.items()}
        use = {k: m.early(guesses[k]) for k, m in players.items()}
        use.update(original=False, always=True)
        target = policy.waiting(motor, np.asarray(r['f']))
        for m in players.values():
            m.observe(packet, target)
        count = min(r['steps'][0], r['steps'][2])
        choices = []
        for k in (0, 2):
            u = np.array(r['rates'][k][:count-1])
            q = np.array(r['q'][k][:count])
            choices.append(dict(hit=r['hit'][k], legal=r['wins'][0][k], stable=all(a[k] for a in r['wins']),
                                motion=movement(q, u)))
        result.append(dict(id=r['id'], panel=r['panel'], leg=r['leg'], lead=r['lead'],
                           use=use, target=target.tolist(), choice=choices,
                           prediction={k: v.tolist() for k, v in guesses.items()}))
    return result


def summary(rows, role):
    grades = [r['choice'][r['use'][role]] for r in rows]
    original = [r['choice'][0] for r in rows]
    scores = dict(n=len(rows), selected=sum(r['use'][role] for r in rows),
                  switches=sum(r['use'][role] != r['use']['fixed'] for r in rows))
    if role in ROLES:
        errors = [np.linalg.norm(np.subtract(r['prediction'][role], r['target'])) for r in rows]
        scores.update(mae=float(np.mean(errors)), first=float(np.mean(errors[:5])))
    for key in ('hit', 'legal', 'stable'):
        scores[key] = dict(total=sum(a[key] for a in grades),
                           gained=sum(a[key] and not b[key] for a, b in zip(grades, original)),
                           lost=sum(b[key] and not a[key] for a, b in zip(grades, original)))
    for key in ('issued', 'measured'):
        scores[key] = {field: float(np.mean([a['motion'][key][field] for a in grades]))
                       for field in grades[0]['motion'][key]}
    return scores


def main():
    assert all(digest(p) == h for p, h in LOCKS.items())
    data = read(TEST)
    assert data['roles'][0] == 'original' and data['roles'][2] == 'full'
    assert all(data['pins'][str(p)] == digest(p) for p in TRAIN)
    games = read(PRACTICE)['games']
    motor = bank()
    prior = policy.practice(games, motor)
    seen = {g['points'][0]['card']['id'] for g in games}
    assert len(prior) == 159 and seen.isdisjoint(r['id'] for r in data['rows'])
    rows = evaluate(data['rows'], prior, motor)
    assert len(rows) == 228
    reports = {panel: {role: summary([r for r in rows if panel == 'all' or panel == r['panel']], role)
                       for role in (*ROLES, 'original', 'always')} for panel in (914, 1102, 'all')}
    for name, r in reports['all'].items():
        print(name, r['selected'], r['switches'], r['legal'], r['stable'], r['measured'])
    primary = reports['all']['update']
    advance = bool(primary['legal']['gained'] and not primary['legal']['lost'] and primary['switches'])
    print('advance', advance, process_time())
    files = {*LOCKS, *TRAIN, Path(__file__), Path(policy.__file__), Path(policy.motor.__file__)}
    out = dict(rows=rows, reports=reports, advance=advance, pins=pins(files),
               limit=policy.Timing(prior, 'fixed').limit)
    with SCREEN.open('x') as f:
        json.dump(out, f, separators=(',', ':'), allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
