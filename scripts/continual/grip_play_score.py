"""CL895. Count complete games, movement changes and prior optical evidence."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import grip_play_replay as replay
from .grip_play_replay import ROOT, audit


def summarize(y):
    n = np.asarray(y)
    return dict(starts=n.size, returns=int(n.sum()), zeros=int((n == 0).sum()),
                median=float(np.median(n)), peak=int(n.max()), trimmed=int(n.sum()-n.max()))


def compare(y, z):
    y, z = np.asarray(y), np.asarray(z)
    assert y.shape == z.shape
    return dict(frozen=summarize(y), online=summarize(z),
                saved=int(((y == 0) & (z > 0)).sum()), lost=int(((y > 0) & (z == 0)).sum()),
                longer=int((z > y).sum()), shorter=int((z < y).sum()))


def movement(g):
    t = g['requests'][0]['tick']
    frames = [r for p in g['points'] for r in p['obs']][t:t+20]
    assert len(frames) == 20
    q = np.array([r[2] for r in frames])
    ref = np.array([r[3] for r in frames])
    v = np.diff(q, axis=0)
    changes = (v[1:]*v[:-1] < 0) & (np.minimum(abs(v[1:]), abs(v[:-1])) > .001)
    return [float(np.abs(v).sum()), float(np.abs(np.diff(v, axis=0)).sum()),
            float(np.abs(np.diff(ref, n=2, axis=0)).sum()), int(changes.sum())]


def history(slot, files):
    proof = audit.load(ROOT/f'replay-{slot}.json', files)
    cpu = proof['cpu']
    rows = []
    for b in range(4):
        block = audit.load(ROOT/f'play-{slot}-{b}.json.gz', files)
        cpu += block['cpu']
        target = block['table']['choices'][{0.:0, .20:1, -.20:2}[block['angle']]]
        for g in block['games']:
            check = proof['proofs'][len(rows)]
            assert check[-1]['count']['closing'] == g['returns'] == len(g['requests'])-1
            decisions = [r['revision'] for r in g['requests']]
            p = next(p for p in g['points'] if p['offers'])
            rows.append(dict(id=p['card']['id'], score=g['returns'], target=target,
                             moves=[r['action'] for r in decisions], motion=movement(g),
                             readings=[r['observed'] for r in decisions],
                             replies=sum(pt['stats']['answered'] for pt in check)))
    return rows, cpu


def omissions(runs, table):
    """Post hoc. Read the same frozen histories with selective writes."""
    result = {}
    for role in ('all', 'wins', 'faults', 'geometry', 'reverse', 'fixed'):
        counts = dict(chosen=0, changed=0, normal=0, tilted=0, repeat=0)
        for rows in runs[::2]:
            action = table['pooled']
            for i, row in enumerate(rows):
                correct = int(action == row['target'])
                counts['chosen'] += correct
                counts['changed'] += int(action != table['pooled'])
                counts['tilted' if row['target'] else 'normal'] += correct
                if i%6:
                    counts['repeat'] += correct
                for j, v in enumerate(row['readings']):
                    win = j < row['score']
                    if (v is None or role == 'fixed' or (role == 'wins' and not win)
                            or (role == 'faults' and win)):
                        continue
                    if role == 'geometry':
                        action = int(np.argmin(np.abs(np.array([0., .16, -.16])+v)))
                    else:
                        k = int(np.argmin(np.abs(np.subtract(table['centers'], v))))
                        action = table['choices'][k]
                        if role == 'reverse':
                            action = (0, 2, 1)[action]
        result[role] = counts
    return result


def geometry_audit(runs):
    """Counterfactual validity extends through the first disagreement per panel."""
    decisions, compared, first = 0, 0, []
    for panel in runs[1::2]:
        action = 0
        mismatch = None
        for i, row in enumerate(panel):
            for j, (move, v) in enumerate(zip(row['moves'], row['readings'], strict=True)):
                decisions += 1
                if mismatch is None:
                    compared += 1
                    if action != move:
                        mismatch = [i, j]
                if v is not None:
                    action = int(np.argmin(np.abs(np.array([0., .16, -.16])+v)))
        first.append(mismatch)
    return dict(decisions=decisions, compared=compared, first=first)


def report():
    start = process_time()
    files = {Path(__file__), Path(replay.__file__), Path(audit.__file__)}
    runs, seconds = zip(*(history(i, files) for i in range(4)))
    assert len(set(r['id'] for k in (0, 2) for r in runs[k])) == 48
    for a, b in zip(runs[::2], runs[1::2], strict=True):
        assert [r['id'] for r in a] == [r['id'] for r in b]
    y = np.array([[r['score'] for r in rows] for rows in runs])
    changed = slice(6, 18)
    regions = dict(full=slice(None), start=slice(6), changed=changed, restored=slice(18, 24),
                   first=[6, 12, 18], repeat=[i for i in range(6, 18) if i%6])
    output = {name:compare(y[::2, k], y[1::2, k]) for name, k in regions.items()}
    panels = []
    for i in (0, 2):
        panels.append({name:compare(y[i, k], y[i+1, k]) for name, k in regions.items()})
    output['passed'] = (all(p['full']['saved'] > p['full']['lost'] and
        p['changed']['online']['returns'] > p['changed']['frozen']['returns'] for p in panels)
        and output['restored']['saved'] >= output['restored']['lost'])
    output['motion'] = [np.mean([r['motion'] for rows in runs[i::2] for r in rows[changed]], axis=0).tolist()
                        for i in range(2)]
    table = audit.load(ROOT/'play-0-0.json.gz', files)['table']
    output['omissions'] = omissions(runs, table)
    output['geometry'] = geometry_audit(runs)
    print(json.dumps(output))
    output.update(panels=panels, runs=runs, cpu=sum(seconds)+process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())):audit.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(output, allow_nan=False)+'\n')


if __name__ == '__main__':
    report()
