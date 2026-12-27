"""CL1846. Reissue both players and separate immediate and later consequences."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import numpy as np

from . import return_effect_games as game
from .return_effect_games import ROOT, BASE, OUT, run, read, cpu, pins, digest, replay

RESULT = ROOT / 'games.json'
audit = run.native.archive.study.audit


def report(games):
    grades = [audit.judge(g) for g in games]
    scores = [g['returns'] for g in games]
    return dict(scores=scores, total=sum(scores), median=float(np.median(scores)),
                zero=scores.count(0), first6=sum(scores[:6]), movement=audit.motion(games),
                offers=sum(r['offers'] for r in grades), partner=sum(r['partner'] for r in grades),
                fallback=sum(r['fallback'] for r in grades), touched=sum(r['touch'] for r in grades))


def verify(data, files, template):
    assert all(digest(k) == v for k, v in data['pins'].items())
    files.update((Path(__file__), Path(audit.__file__), OUT, *map(Path, data['pins'])))
    body, weights = game.fit(files)
    source = read(BASE)['games']
    original, new, pairs = [], [], []
    old = None
    bank = template.player.acquired
    baseline = deepcopy(template, memo={id(bank): bank})
    for i, row in enumerate(data['rows']):
        b = source[i]
        baseline.begin((-1, 1)[i % 2])
        assert replay.reissue(baseline, b, data['ready']) is None
        assert baseline.requests == b['requests']
        assert row['i'] == i
        if row['first'] is not None:
            path = ROOT / f'branch-{i}.json.gz'
            assert digest(path) == data['branches'][str(i)]
            files.add(path)
            a = read(path)
            assert a['requests'] == row['requests'] and a['history'] == row['history']
            replay.check_prefix(b, a, row['first'])
        else:
            assert str(i) not in data['branches']
            a = dict(b, requests=row['requests'], history=row['history'])
        actor = game.motor(template, old, i, body, weights)
        assert replay.reissue(actor, a, data['ready']) is None
        assert actor.requests == row['requests'] and actor.player.memory.n == row['history']
        old = actor
        d = audit.compare(a, b)
        assert d['first'] == row['first']
        feedback = [q['revision'].get('feedback', {}) for q in a['requests']]
        d.update(i=i, used=sum(f.get('side') == -1 for f in feedback))
        if d['first'] is not None:
            req = [q for q in a['requests'] if q['tick'] <= d['first']][-1]
            d['k'] = d['first']-req['tick']
            d['inherited'] = d['k'] == 4
            if not d['inherited']:
                f = req['revision']['feedback']
                assert f['side'] == -1 and d['k'] >= f['k']
        pairs.append(d)
        original.append(b)
        new.append(a)
    return original, new, pairs


def main():
    from . import intercept_games as study
    files = set()
    data = read(OUT)
    with study.context():
        original, new, pairs = verify(data, files, study.game.player(None, 'carry'))
    base, player = map(report, (original, new))
    contrast = audit.summarize(pairs)
    gates = dict(complete=len(new) == 24, trimmed=contrast['trimmed'] > 0,
                 saves=contrast['direct_gain'] > 0 and contrast['direct_loss'] == 0,
                 openings=player['zero'] <= base['zero'])
    for key in ('rapid_rate', 'jerk'):
        gates[key] = player['movement']['measured'][key] <= base['movement']['measured'][key]
    out = dict(n=len(new), stop=data['stop'], original=base, candidate=player, pairs=pairs,
               contrast=contrast, gates=gates, pins=pins(files), native_cpu=data['cpu'], cpu=cpu())
    print(len(new), contrast, gates, cpu())
    if len(new) == 24 or data['stop']:
        assert data['stop'] is None or len(new) == data['stop'][0]
        with RESULT.open('x') as f:
            json.dump(out, f, indent=2, allow_nan=False)
            f.write('\n')


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    main()
