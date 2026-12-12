"""Audit observed pre-impact corridors and the time available for far interception."""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import tt1015_incoming_coverage as incoming, tt1180_switch_partner as switch
from . import tt1182_early_partner as early
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1183_switch_reach')
PANELS = {'switch': ('tt1187_switch_games', switch), 'early': ('tt1189_early_games', early)}


def collect(folder, partner):
    report = folder/'prior.json'
    plan = folder/'protocol.json'
    source = _read(report)
    if source['protocol'] != _hash(plan):
        raise ValueError('Changed game protocol')
    samples = []
    for i, h in enumerate(source['files']):
        path = folder/f'prior-{i:02}.json.gz'
        if h != _hash(path):
            raise ValueError('Changed live game')
        game = _read(path)
        partner.check_game(game)
        for j, point in enumerate(game['points']):
            placements = point['placements']
            for row in incoming.incoming(point):
                leg = row['leg']
                if not leg:
                    continue
                req = placements['requested'][leg]
                prev, current = placements['delivered'][leg-1:leg+1]
                near = prev['near_contact']['time']
                far = current['far_contact']['time']
                bounce = next(e['time'] for e in point['events'] if e['kind'] == 'legal_return'
                              and e['side'] == 1 and near < e['time'] < far)
                if req['commit_time_s'] >= far:
                    raise ValueError('Uncommitted far delivery')
                samples.append(dict(row, game=i, point=j, target=req['target'],
                    selection=req['selected_sector'], early=req.get('preview', {}).get('early'),
                    near_to_far=far-near, bounce_to_far=far-bounce,
                    far_to_bounce=bounce-prev['far_contact']['time'],
                    far_to_far=far-prev['far_contact']['time']))
    if len(samples) != source['coverage']['answered']:
        raise ValueError('Lost deliveries')
    return samples


def audit(rows):
    """Rebuild only the observed free-flight segment. Stop before the first impact."""
    atlas = SimpleNamespace(atlas=switch.reach.load_atlas())
    for row, (path, dx, dv) in zip(rows, incoming.paths(rows), strict=True):
        proof = switch.certificate(atlas, path)
        reach = proof['atlas'] if proof else 'touch' if row['touch'] else 'missing'
        yield dict(game=row['game'], point=row['point'], leg=row['leg'], launch=row['launch'],
                   target=row['target'], selection=row['selection'], early=row['early'],
                   touch=row['touch'], legal=row['paid'], reach=reach, proof=proof,
                   span_s=[float(path[0, 0]), float(path[-1, 0])],
                   error_m=dx, velocity_error_mps=dv,
                   near_to_far=row['near_to_far'], bounce_to_far=row['bounce_to_far'],
                   far_to_bounce=row['far_to_bounce'], far_to_far=row['far_to_far'])


def run(label):
    name, partner = PANELS[label]
    folder = ROOT.parent/name
    ROOT.mkdir(exist_ok=True)
    rows = list(audit(collect(folder, partner)))
    misses = [r for r in rows if r['touch'] is None]
    time = {k: np.round(np.quantile([r[k] for r in rows], [.1, .5, .9]), 5).tolist()
            for k in ('near_to_far', 'bounce_to_far', 'far_to_bounce', 'far_to_far')}
    raw = ROOT/f'{label}.json.gz'
    _write(raw, rows)
    stats = dict(raw=_hash(raw), report=_hash(folder/'prior.json'), script=_hash(Path(__file__)),
                 confirmations=dict(Counter(r['reach'] for r in rows)),
                 no_touch=dict(Counter(r['reach'] for r in misses)), offers=len(rows),
                 time=time, selection=dict(Counter(r['selection'] for r in rows)),
                 early=sum(r['early'] is True for r in rows),
                 max_error_m=max(r['error_m'] for r in rows))
    _write(ROOT/f'{label}.json', stats)
    print(label, stats)


if __name__ == '__main__':
    for key in PANELS:
        run(key)
