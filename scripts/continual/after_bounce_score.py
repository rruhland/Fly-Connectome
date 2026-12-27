"""CL1837. Standalone paired scoring and public movement verification."""
import json
from pathlib import Path

import numpy as np

from . import after_bounce_native as native
from .after_bounce_native import ROOT, OUT, ROLES, LEARNERS, HEIGHTS, policy, archive, read, pins, digest, cpu

RESULT = ROOT / 'results.json'
SHIFT = ROOT.parent / 'cl159_signed_gap/observations.npz'


def check(data, files):
    """No native court required. Recompute every retained prediction before its update."""
    from scripts.experimental import tt1065_rotary_transfer as body
    files.update((SHIFT, OUT, Path(__file__), body.MODEL, Path(body.__file__)))
    assert all(digest(k) == v for k, v in data['pins'].items())
    assert data['roles'] == list(ROLES) and data['heights'] == HEIGHTS
    games, cases = native.inputs(files)
    with np.load(SHIFT) as z:
        shift = z['shift']
    rows = data['rows']
    played = native.proposals(games, cases[:len(rows)], np.asarray(data['limits']), body.Arm(), shift)
    for row, (proposal, tapes, case) in zip(rows, played, strict=True):
        assert proposal == {k: row[k] for k in proposal}
        np.testing.assert_array_equal(tapes, row['tapes'])
        assert row['wins'][0][0] == case[-1]['near_landed']
        assert row['hits'][0][0] == (case[-1]['near_contact'] is not None)
        assert len(row['wins']) == (9 if len(set(row['wins'][0])) > 1 else 3)
        assert not np.any(np.asarray(row['wins']) & ~np.asarray(row['hits']))
        assert len(row['steps']) == len(tapes) == len(row['q'])
        assert row['steps'] == [len(q) for q in row['q']]
    return len(cases)


def movement(rows, role):
    points = []
    for row in rows:
        k = row['index'][role]
        n = min(min(row['steps']), len(row['tapes'][0]))
        points.append(dict(actions=row['tapes'][k][:n-1], obs=[
            [None, None, q] for q in row['q'][k][:n]]))
    result = archive.study.audit.motion([dict(points=points)])
    for v in result.values():
        v['absolute'] = v['rms']*v['jerk']
    return result


def awards(rows, key, role, count=3):
    return np.array([np.array(r[key][:count])[:, r['index'][role]] for r in rows], int)


def contrast(rows, role, other='base'):
    diff = awards(rows, 'wins', role)-awards(rows, 'wins', other)
    n = max(r['i'] for r in rows)+1
    by_game = [sum(int(d[0]) for d, r in zip(diff, rows) if r['i'] == i) for i in range(n)]
    detail = []
    for r, d in zip(rows, diff):
        if d[0]:
            ids = [r['index'][s] for s in (other, role)]
            detail.append(dict(i=r['i'], j=r['j'], direction=int(d[0]),
                               counts=np.array(r['wins'])[:, ids].sum(0).tolist()))
    return dict(net=sum(by_game), gains=int((diff[:, 0] > 0).sum()), losses=int((diff[:, 0] < 0).sum()),
                omit=sum(by_game)-max(0, *by_game), by_game=by_game, changed=detail,
                early=sum(by_game[:6]), combined=int(diff.sum()))


def optical(rows):
    labels = [r for r in rows if r['label'] is not None and r['k'] is not None]
    groups = np.array([r['i'] for r in labels])
    early = np.array([sum(groups[:i] == group) < 5 for i, group in enumerate(groups)])
    values, results = {}, {}
    for k in ('early', 'raw', *LEARNERS):
        diff = np.abs([np.subtract(r['details'][k]['f'], r['label']) for r in labels])
        error = (diff/policy.SCALE).mean(axis=1)
        results[k] = dict(mae=diff.mean(0).tolist(), standardized=float(error.mean()),
                          first_five=float(error[early].mean()), first=float(error[0]))
        values[k] = error
    important = {}
    for k in ('fixed', 'reset', 'cold'):
        advantage = (values[k]-values['carry'])[early]
        summed = np.bincount(groups[early], weights=advantage)
        important[k] = dict(omit_positive=bool(advantage.sum() > summed.max()),
                            gain=float(1.-results['carry']['first_five']/results[k]['first_five']))
    return dict(n=len(labels), early=int(early.sum()), scores=results, retained=important)


def summarize(rows):
    stats = {}
    changed = [r for r in rows if len(r['tapes']) > 1]
    for role in ROLES:
        wins = awards(rows, 'wins', role)
        hits = awards(rows, 'hits', role)
        stats[role] = dict(legal=int(wins[:, 0].sum()), contacts=int(hits[:, 0].sum()),
                           stable=int(wins.min(1).sum()), heights=wins.sum(0).tolist(),
                           changes=sum(r['index'][role] > 0 for r in rows),
                           first6=int(wins[np.array([r['i'] < 6 for r in rows]), 0].sum()),
                           control=contrast(rows, role), motion=movement(changed, role) if changed else None)
    optical_scores = optical(rows)
    raw, base = stats['raw'], stats['base']
    gates = dict(rescue=raw['control']['gains'] >= 2, protect=raw['control']['losses'] == 0,
                 omit=raw['control']['omit'] > 0, optical=raw['legal'] > stats['early']['legal'])
    for k in ('rapid_rate', 'jerk'):
        gates[k] = not changed or raw['motion']['measured'][k] <= base['motion']['measured'][k]
    retain = {k: bool(v['omit_positive'] and v['gain'] >= .1 and
                      all(stats['carry'][m] > stats[k][m] for m in ('legal', 'stable')))
              for k, v in optical_scores['retained'].items()}
    retain['raw'] = contrast(rows, 'carry', 'raw')['losses'] == 0
    delays = [r['learned_at']-r['k'] for r in rows if r['k'] is not None and r['learned_at']]
    lead = [r['details']['raw']['t']-r['k'] for r in rows if r['index']['raw']]
    return dict(stats=stats, optical=optical_scores, gates=gates, retention=retain,
                changed=len(changed), eligible=sum(r['k'] is not None for r in rows),
                reissued=sum(len(r['tapes'])*len(r['wins']) for r in rows),
                n=len(rows), historical=sum(r['measured'] for r in rows),
                earlier=np.percentile(delays, [0, 50, 100]).tolist(),
                lead=np.percentile(lead, [0, 50, 100]).tolist() if lead else [],
                raw_early=contrast(rows, 'raw', 'early'),
                carry_raw=contrast(rows, 'carry', 'raw'))


def main():
    data = read(OUT)
    files = {Path(native.__file__), *map(Path, data['pins'])}
    n = check(data, files)
    result = summarize(data['rows'])
    result['gates']['complete'] = result['retention']['complete'] = result['n'] == n
    result.update(advance=all(result['gates'].values()), retained=all(result['retention'].values()),
                  pins=pins(files), cpu=cpu(), active_cpu=data['cpu'])
    with RESULT.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    print(result['gates'], result['retention'], cpu())


if __name__ == '__main__':
    main()
