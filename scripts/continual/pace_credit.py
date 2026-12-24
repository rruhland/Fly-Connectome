"""CL932. Separate prediction quality, immediate shot credit and later play."""
from pathlib import Path
from time import process_time

import numpy as np

from . import pace_games_score as study
from .pace_games_score import run, proof, train, digest, motor, pace, ROLES, _write

ROOT = Path('artifacts/cl932_pace_credit')


def measure(rows, name):
    y = np.array([r['label'] for r in rows])
    p = np.array([r[name] for r in rows])
    strong = abs(y[:, 0]) > .01
    return dict(n=len(rows), error=float(np.linalg.norm(y-p, axis=1).mean()),
        resolved=int(strong.sum()), correct=int((strong & (p[:, 0]*y[:, 0] > 0.)).sum()))


def recall(practice, memory):
    return float(np.mean([np.linalg.norm(pace.vision.predict(memory, key)-y) for key, y in practice]))


def compare(games, practice, bank, role):
    rows, new = [], []
    for i, g in enumerate(games):
        obs = [r for p in g['points'] for r in p['obs']]
        for j, req in enumerate(g['requests']):
            prep = req['revision'].get('pace')
            if prep is None:
                continue
            key = np.array(obs[req['tick']-prep['lead']][1])/pace.vision.SCALE
            data = dict(carry=practice+new, fixed=practice, cold=new, still=[])
            pred = {k: pace.vision.predict(h, key).tolist() for k, h in data.items()}
            assert pred[role] == prep['rate']
            idx, w = motor.address(bank[0], np.array(req['choice']['f']))
            y = pace.approach(w@bank[1][idx], req['clock'], prep['lead'])
            rows.append(dict(i=i, j=j, label=y.tolist(), **pred))
            new.append((key, y))
    split = dict(all=rows, early=[r for r in rows if r['i'] < 12],
                 late=[r for r in rows if r['i'] >= 12])
    return dict(recall_before=recall(practice, practice), recall_after=recall(practice, practice+new),
        summary={s: {k: measure(group, k) for k in data} for s, group in split.items()}, rows=rows)


def first_effect(g, h):
    diff = study.old.review.checks.earlier.first(g, h)
    net = g['returns']-h['returns']
    if diff is None:
        assert net == 0
        return dict(same=True, net=0)
    point, tick = diff
    a, b = g['points'][point], h['points'][point]
    j = sum(o[0] for o in a['obs'][:tick+1])-1
    assert j >= 0
    va, vb = (p['placements']['delivered'][j] for p in (a, b))
    matched = all(va[k] == vb[k] for k in ('far_contact', 'near_bounce'))
    direct = int(va['near_landed'])-int(vb['near_landed']) if matched else None
    return dict(same=False, net=net, point=point, leg=j, tick=tick, matched=matched,
                direct=direct, both=bool(va['near_landed'] and vb['near_landed']))


def immediate(games, other):
    rows = [first_effect(g, h) for g, h in zip(games, other, strict=True)]
    paired = [r for r in rows if r.get('matched')]
    return dict(rows=rows, identical=sum(r['same'] for r in rows), matched=len(paired),
        wins=sum(r['direct'] > 0 for r in paired), losses=sum(r['direct'] < 0 for r in paired),
        both=sum(r['both'] for r in paired), later=sum(r['net'] for r in paired if r['both']))


def main():
    start = process_time()
    files = {Path(__file__), ROOT/'PROTOCOL.md', Path(study.__file__), Path(run.__file__),
             Path(study.old.review.checks.earlier.__file__), Path(pace.vision.__file__)}
    bank, _, _ = train.training(files)
    practice = run.practice(train.load(run.PRACTICE, files)['games'], bank)
    games = {k: train.load(proof.play(i), files)['games'] for i, k in enumerate(ROLES)}
    predictions = {k: compare(games[k], practice, bank, k) for k in ('carry', 'fixed', 'cold')}
    credit = {k: immediate(games['carry'], games[k]) for k in ROLES[1:]}
    for k, v in predictions.items():
        print(k, v['recall_before'], v['recall_after'], v['summary']['all'])
    for k, v in credit.items():
        print(k, {i: x for i, x in v.items() if i != 'rows'})
    _write(ROOT/'results.json.gz', dict(predictions=predictions, credit=credit, cpu=process_time()-start,
          pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    main()
