"""TT1356 measurements plus post-bounce changes and requested placement errors."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt1181_switch_replay as replay, tt1206_arm_tempo as cadence
from . import tt1288_patch_audit as support, tt1356_spin_delivery as metrics
from . import tt1366_spin_games as study
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1367_spin_audit')
A, G = metrics.A, study.G


def postbounce(rows):
    recorded = [A.state(r, 'table') for r in rows]
    consecutive = []
    records = []
    for i, (raw, state) in enumerate(zip(rows, recorded, strict=True)):
        key = [raw[k] for k in ('game', 'point', 'leg')]
        groups = []
        if i and records[-1]['key'] == [*key[:2], key[2]-1]:
            consecutive.append([recorded[i-1], state])
            for limit in (10, 20):
                flags = metrics.reversal(metrics.components(rows[i-1]['table']),
                                         metrics.components(raw['table']), limit)
                if any(flags):
                    groups.append(f'reversal_{limit}')
                for axis, flag in zip(('vertical', 'side'), flags, strict=True):
                    if flag:
                        groups.append(f'{axis}_reversal_{limit}')
        records.append(dict(key=key, paid=raw['paid'], groups=groups))
    return dict(table=A.stats(recorded), changes=A.changes(consecutive), groups=metrics.summarize(records),
                records=records)


def placements(games):
    out = []
    for i, game in enumerate(games):
        paths, transitions, blocked = support.census.record_game(game, i)
        if blocked:
            raise ValueError('Blocked arrival')
        for raw, movement, (path, _, _) in zip(paths, transitions, support.flight.paths(paths), strict=True):
            k = raw['leg']
            pt = game['points'][raw['point']]
            req = pt['placements']['requested'][k]
            target = req['target']
            reached = replay.at_depth(path, target[1])
            error = None if reached is None else [
                reached[1]-target[0], reached[3]-target[2], -reached[5]-target[3]]
            proof = next(support.all_patches(path), None) if not raw['touch'] else None
            out.append(dict(key=[i, raw['point'], k], paid=raw['paid'], request=target,
                error=error, brush=req.get('brush'), selected=req['selected_sector'],
                touch=raw['touch'], extra=proof, multiple=(movement['n'] or 0)>=2))
    errors = np.array([r['error'] for r in out if r['error']])
    return dict(rows=out, reached_depth=len(errors), median_abs_error_x_z_pace=np.median(abs(errors), axis=0).tolist(),
                no_touch=sum(not r['touch'] for r in out),
                unsupported=sum(not r['touch'] and not r['extra'] for r in out))


def inspect(module):
    root = module.ROOT
    witness = _read(root/'switch.json')
    s = _read(root/'summary.json')
    assert witness['protocol'] == s['protocol'] == _hash(module.PLAN)
    assert witness['source'] == s['results'] == _hash(root/'prior.json')
    report = metrics.inspect(root)
    with patch.object(A.panel, 'ROOT', root):
        rows, _ = A.archive()
    games = []
    memory = _read(module.PLAN)['start']
    for i, digest in enumerate(_read(root/'prior.json')['files']):
        path = root/f'prior-{i:02}.json.gz'
        assert _hash(path) == digest
        game = _read(path)
        assert game['complete'] and game['start'] == memory
        checker = module if module is G else module.S
        checker.check_game(game)
        checked = [q for q in witness['points'] if q['i'] == i]
        assert [q['source'] for q in checked] == [digest]*len(game['points'])
        assert checked[-1]['count']['closing'] == game['returns']
        assert checked[-1]['count']['reason'] == 'arm_fault'
        memory = game['end']
        games.append(game)
    assert len(games) == 12
    times = [r for game in games for r in cadence.rows(game)]
    extra = placements(games)
    post = postbounce(rows)
    assert len(rows) == len(times) == len(extra['rows'])
    assert post['changes']['n'] == report['changes']['n']
    for movement, record in zip(extra['rows'], report['records'], strict=True):
        assert movement['key'] == record['key'] and movement['paid'] == record['paid']
    return dict(**report, post=post, placement=extra, scores=s['stats'], rate=s['rate'],
        switch=s['switches'], arm_interval=cadence.audit.quant(r['arm_interval'] for r in times),
        steps=witness['steps'], contacts=witness['contacts'])


def matched():
    """Compare the first common earned incoming ball in each historical start."""
    records = []
    for i in _read(study.PLAN)['indices']:
        games = [_read(root/f'prior-{i:02}.json.gz') for root in (G.ROOT, study.ROOT)]
        assert G.M.N.opening(games[0]) == G.M.N.opening(games[1])
        points = [next(p for p in game['points'] if len(p['placements']['delivered']) > 1) for game in games]
        pair = [pt['placements']['requested'][1] for pt in points]
        common = (points[0]['shot'] == points[1]['shot'] and
                  all(pair[0][key] == pair[1][key] for key in (
                      'target', 'observed_ball', 'observed_incoming', 'observed_spin', 'carriage', 'time_s')))
        records.append(dict(game=i, matched=common, calls=[q.get('brush') for q in pair],
                            paid=[p['credit'][1]['legal'] for p in points]))
    return records


def gate(report):
    def count(key):
        return report['groups'].get(key, [0, 0])[1]
    return dict(reply=report['rate'] >= .99, multiple=report['switch']['multiple'][1]>=.60*count('all'),
        side=count('sidespin_20')>=4, reversal=count('reversal_10')>0, backspin=count('backspin_after_20')>0)


def run():
    ROOT.mkdir(exist_ok=True)
    modules = (study, study.S, G, A, metrics, cadence, replay, support)
    paths = [Path(m.__file__) for m in modules] + [Path(__file__), metrics.ROOT/'summary.json']
    for module in (study, G):
        paths += [module.PLAN, module.ROOT/'switch.json', module.ROOT/'summary.json',
                  module.ROOT/'comparison.json']
    pins = {str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in paths}
    prior = inspect(G)
    for k, v in _read(metrics.ROOT/'summary.json')['mixed'].items():
        assert prior[k] == v
    current = inspect(study)
    flags = gate(current)
    _write(ROOT/'summary.json', dict(pins=pins, prior=prior, current=current,
                                     matched=matched(), gate=flags, passed=all(flags.values())))
    print(flags)
    for label, data in [('prior', prior), ('current', current)]:
        print(label, data['groups'], data['changes'], data['post']['groups'], data['post']['changes'],
              data['placement']['median_abs_error_x_z_pace'], data['placement']['unsupported'])


if __name__ == '__main__':
    run()
