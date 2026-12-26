"""CL1508. Compare public flight marks and score active exposure in each session."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import subprocess
from unittest.mock import patch

from . import release_learning_inward as run, release_learning_score as score
from .release_learning import MODES, digest
from .release_learning_score import optics

ROOT = run.ROOT
PRIOR = run.base.ROOT


def matching(real, marks):
    """Same CL1342 windows. Keep launches without a pair in the denominator."""
    usable = {seed: x for seed, x in marks.items() if x}
    links = {}
    for key, ref in real.items():
        links[key] = [seed for seed, x in usable.items()
                      if optics.cover.distance(ref, x) <= 1+1.e-8
                      and abs(ref['approach']-x['approach']) <= .5+1.e-8]
    return dict(n=len(marks), valid=len(usable),
                inward=sum(v['approach'] < 0 < v['drift_r'] for v in usable.values()),
                neighbors=sum(map(bool, links.values())), links=links,
                medians={k: median(v[k] for v in usable.values()) if usable else None
                         for k in ('approach', 'drift_r', 'rise_r', 'interval_ms')})


def compare(old, new, mode, labels, real):
    assert [r['seed'] for r in old] == [r['seed'] for r in new]
    assert all(a['height'] == b['height'] for a, b in zip(old, new, strict=True))
    values = {}
    for name, rows in (('previous', old), ('inward', new)):
        marks = {row['seed']: labels[name][mode][row['seed']] for row in rows}
        hits = [r[mode]['hits'] for r in rows]
        values[name] = dict(**matching(real, marks), hits=sum(hits), starts=sum(n > 0 for n in hits),
                            first=[r[mode]['hits'] for r in rows if r['offer'] == 0])
    delta = {r['seed']: r[mode]['hits'] - s[mode]['hits'] for r, s in zip(new, old, strict=True)}
    values['gained'] = [seed for seed, d in delta.items() if d > 0]
    values['displaced'] = [seed for seed, d in delta.items() if d < 0]
    return values


def screen(views, pairs):
    for mode in MODES:
        for subset in ('all', 'same_material'):
            both = views[subset][mode]
            for name in ('inward', 'neighbors'):
                change = both['inward'][name] - both['previous'][name]
                if change < int(subset == 'all'):
                    return False
    return not any(r[m]['invalid'] for r in pairs for m in MODES)


def activation(row):
    accepted = next((t['obs']['now'] for t in row['trace'] if t['started']), None)
    lead = None if accepted is None or not row['contacts'] else row['contacts'][0]['time'] - accepted
    return dict(activated_s=accepted, lead_s=lead)


def main():
    src = PRIOR / 'results.json'
    cost = ROOT / 'cost.json'
    old = json.loads(src.read_text())
    metadata = json.loads(cost.read_text())
    files = {Path(__file__), src, cost, Path('tests/test_release_learning_inward.py')}
    for data in (old, metadata):
        for path, expected in data['pins'].items():
            assert digest(path) == expected
            files.add(Path(path))
    recorded = subprocess.check_output(['git', 'show', optics.lens.DESK])
    assert old['desk_hash'] == sha256(recorded).hexdigest()
    real = {r['seed']: r['observed'] for r in optics.compare(recorded)}
    labels = {name: {m: {} for m in MODES} for name in ('inward', 'previous')}
    pairs, receipts = [], 0
    with run.inward(), patch.object(score, 'OFFERS', run.OFFERS):
        for g in range(4):
            histories = {}
            for m in MODES:
                with gzip.open(run.base.path(g, m)) as f:
                    history = histories[m] = json.load(f)
                receipts += score.verify(history, g, m)
                with gzip.open(PRIOR / f'{m}-{g}.json.gz') as f:
                    previous = json.load(f)
                for name, rows in (('inward', history), ('previous', previous)):
                    for r in rows[:3]:
                        labels[name][m][r['seed']] = optics.measure(optics.lens.sim_marks(r['detections']))
            for i in range(len(run.OFFERS)):
                pair = score.pair(g, {m: records[i] for m, records in histories.items()})
                for m, entries in histories.items():
                    pair[m].update(activation(entries[i]))
                pairs.append(pair)
    releases = [r for r in pairs if r['offer'] < 3]
    earlier = [r for r in old['pairs'] if r['offer'] < 3]
    views = {}
    for subset in ('all', 'same_material'):
        ids = [i for i, r in enumerate(earlier) if subset == 'all' or r['level'] == .62]
        assert len(ids) == (12 if subset == 'all' else 6)
        views[subset] = {m: compare([earlier[i] for i in ids], [releases[i] for i in ids], m, labels, real)
                         for m in MODES}
    stats = {m: dict(motion=score.motion(releases, m),
                     missed=[r['seed'] for r in releases if not r[m]['active']],
                     offers=[sum(r[m]['hits'] for r in releases if r['offer'] == j) for j in range(3)],
                     reached=[sum(r[m]['hits'] >= k for r in releases) for k in (1, 2, 3, 4, 8)])
             for m in MODES}
    outcomes = score.contrast(releases)
    learning = score.checks(outcomes, stats, pairs)
    keep = {k: learning[k] for k in ('distributed', 'preserved', 'activated', 'grants', 'reversals', 'jerk')}
    doc = dict(views=views, stats=stats, pairs=pairs, labels=labels, receipts=receipts,
               contrast={k: v for k, v in outcomes.items() if k not in ('release', 'material', 'restored')},
               retain_stress=screen(views, pairs), learning=keep, passed_learning=all(keep.values()),
               pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in sorted(files)},
               generation_cpu=metadata['cpu'], cpu=metadata['cpu']+run.base.cpu())
    with (ROOT / 'results.json').open('x') as f:
        json.dump(doc, f, allow_nan=False)
        f.write('\n')
    print(views, stats, doc['contrast'], keep, doc['cpu'])


if __name__ == '__main__':
    main()
