"""CL1868. Rebuild actions and score direct returns and grade-only opportunities."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from . import return_opportunity as policy
from .return_opportunity import HEIGHTS, OUT, RESULT, ROLES, KINDS, DIRECTIONS
from .rally_reuse_score import motion
from .rally_reuse_screen import read, pins, digest


def validate_extra(row):
    """Require the complete, same-action recheck after every rounded 3/3 rescue."""
    win = np.asarray(row['wins'], dtype=bool)
    extra = row['extra']
    candidates = [k for k in ROLES[1:] if win[:, row['index'][k]].all()]
    if win[0, 0] or not candidates:
        assert extra == {}
        return 0
    assert extra, 'missing recheck for stable rounded save'
    names = extra['names']
    assert names == ['base', *candidates]
    for key in ('rounded', 'continuous'):
        assert np.shape(extra[key]) == (len(HEIGHTS), len(names))
    np.testing.assert_array_equal(np.asarray(extra['rounded'])[:3], win[:, [row['index'][k] for k in names]])
    assert extra['continuous'][0][0] == row['continuous_base']
    return len(names)*(2*len(HEIGHTS)-3)


def verify(data, files):
    from scripts.experimental import tt1065_rotary_transfer as body
    from . import return_opportunity_native as native

    assert data['heights'] == list(HEIGHTS)
    assert all(digest(k) == v for k, v in data['pins'].items())
    files.update(map(Path, data['pins']))
    files.update([OUT, Path(__file__), Path('scripts/continual/rally_reuse_score.py')])
    source = native.inputs(files)
    n = len(data['rows'])
    source = (source[0][:n], *source[1:-1], dict(source[-1], rows=source[-1]['rows'][:n]))
    limits = np.asarray(data['limits'])
    checks = 0
    for i, (row, decision) in enumerate(zip(data['rows'], native.proposals(source, limits, body.Arm()), strict=True)):
        meta, batch, _, old, item = decision
        assert meta == {k: row[k] for k in meta}
        assert row['continuous_base'] == item[-1]['near_landed']
        assert row['steps'] == [len(x) for x in row['q']]
        assert len(row['steps']) == len(batch) == len(row['approach']) == len(row['exit'])
        assert np.shape(row['hits']) == np.shape(row['wins']) == (3, len(batch))
        assert not np.any(np.asarray(row['wins']) & ~np.asarray(row['hits']))
        assert min(row['steps']) >= 4
        idx = old['index']['grid_base']
        for field in ('hits', 'wins'):
            np.testing.assert_array_equal(np.asarray(row[field])[:, 0], np.asarray(old[field])[:3, idx])
        for tape in batch:
            refs = policy.stroke.blade.tracking.references(np.asarray(row['origin']), tape, limits)
            counts = refs[1:]/policy.encoder.PERIOD
            np.testing.assert_allclose(counts, np.rint(counts), atol=1.e-9, rtol=0.)
        checks += 1+3*len(batch)+validate_extra(row)
        if i == 11:
            assert data['pilot']['checks'] == checks
    assert checks == data['checks']


def durable(row, name):
    extra = row['extra']
    if not extra or name == 'base' or name not in extra['names']:
        return False
    i = extra['names'].index(name)
    return all(not extra[key][0][0] and all(x[i] for x in extra[key])
               for key in ('rounded', 'continuous'))


def early(rows, n):
    seen = Counter()
    for i, row in enumerate(rows):
        if seen[row['key']] < n:
            yield i
        seen[row['key']] += 1


def grade(rows, role, field='wins'):
    return np.array([[w[r['index'][role]] for w in r[field]] for r in rows], dtype=int)


def record(row):
    return f"{row['key']}/{row['j']}"


def movement(rows, role):
    points = []
    peak = np.zeros((2, 5))
    for row in rows:
        i = row['index'][role]
        n = min(min(row['steps']), len(row['tapes'][0]))
        u = row['tapes'][i][:n-1]
        q = row['q'][i][:n]
        points.append(dict(actions=u, obs=[[None, None, x] for x in q]))
        peak = np.maximum(peak, [np.max(np.abs(u), axis=0), 60*np.max(abs(np.diff(q, axis=0)), axis=0)])
    result = motion([dict(points=points)])
    for k, v in zip(('issued', 'measured'), peak, strict=True):
        result[k].update(peak=v.tolist(), rapid_total=sum(result[k]['rapid']),
                         turns_total=sum(result[k]['turns']))
    return result


def steering(rows, role):
    """Grade-only. Native approach coordinates may differ in contact time."""
    direction = DIRECTIONS.index(role.split('_')[1])
    unit = np.array([[0., 0., 1.], [0., 0., -1.], [1., 0., 0.], [-1., 0., 0.]])[direction]
    effects, counts, first = [], [], []
    for r in rows:
        i = r['index'][role]
        if i == 0:
            continue
        n = min(r['measured'], r['steps'][0], r['steps'][i], 46)
        q = np.subtract(r['q'][i][:n], r['q'][0][:n])
        counts.append(abs(q).max()/policy.encoder.PERIOD)
        delta = np.subtract(r['tapes'][i], r['tapes'][0])
        first.append(int(np.flatnonzero(np.any(delta, axis=1))[0]))
        if not all(r['hits'][0][k] and r['exit'][k][1] == 1. for k in (0, i)):
            continue
        a, b = (np.asarray(r['approach'][k], dtype=float) for k in (0, i))
        va, vb = (np.asarray(r['exit'][k][2:5], dtype=float) for k in (0, i))
        na, nb = np.sign(a[8])*a[7:10], np.sign(b[8])*b[7:10]
        effects.append([(vb-va)@unit, (nb-na)@unit, 1000.*np.linalg.norm(b[4:7]-a[4:7]),
                        np.linalg.norm(va), np.linalg.norm(vb), 1000.*abs(a[0]-b[0])])
    report = dict(changed=len(first), before_fifth=sum(v < 4 for v in first), paired_exits=len(effects))
    if counts:
        report.update(first_write=sum(v == 0 for v in first),
                      median_first_index=float(np.median(first)), median_peak_count=float(np.median(counts)))
    if effects:
        x = np.asarray(effects)
        assert np.isfinite(x).all()
        report.update(dict(zip(('component_change_m_s', 'normal_change', 'center_change_mm',
                                'old_speed', 'new_speed', 'timing_change_ms'), np.median(x, axis=0).tolist())))
        report.update(exit_follows=int(sum(x[:, 0] > 0.)), normal_follows=int(sum(x[:, 1] > 0.)))
    return report


def summarize(rows, role, include_motion):
    wins = grade(rows, role)
    base = grade(rows, 'base')
    delta = wins[:, 0]-base[:, 0]
    stable = wins.all(axis=1)
    earlier = base.all(axis=1)
    by_game = Counter()
    for r, d in zip(rows, delta, strict=True):
        by_game[r['key']] += int(d)
    out = dict(legal=int(wins[:, 0].sum()), heights=wins.sum(0).tolist(), stable=int(stable.sum()),
               stable_added=int((stable & ~earlier).sum()), stable_lost=int((~stable & earlier).sum()),
               first=int(wins[list(early(rows, 1)), 0].sum()), five=int(wins[list(early(rows, 5)), 0].sum()),
               gains=int((delta > 0).sum()), losses=int((delta < 0).sum()), net=int(delta.sum()),
               omit=int(delta.sum())-max(0, *by_game.values()), contacts=int(grade(rows, role, 'hits')[:, 0].sum()),
               durable=[record(r) for r in rows if durable(r, role)],
               changes=[dict(case=record(r), sign=int(d)) for d, r in zip(delta, rows, strict=True) if d])
    if role != 'base':
        out['steering'] = steering(rows, role)
    if include_motion:
        out['motion'] = movement(rows, role)
    return out


def ceiling(rows, kind):
    """Union over signs and axes for a diagnostic upper bound, never a policy."""
    names = [k for k in ROLES if k.startswith(kind+'_')]
    stock = grade(rows, 'base')
    x = np.stack([grade(rows, role) for role in names])
    eligible = stock[:, 0] == 0
    nominal = eligible & x[:, :, 0].any(0)
    stable = eligible & x.all(2).any(0)
    durable_rows = [r for r in rows if any(durable(r, role) for role in names)]
    panels = sorted({r['panel'] for r in durable_rows})
    games = len({r['key'] for r in durable_rows})
    return dict(available=int(eligible.sum()), nominal=int(nominal.sum()), stable=int(stable.sum()),
                durable=[record(r) for r in durable_rows], games=games, panels=panels,
                missed=sum(not r['hits'][0][0] for r in durable_rows),
                threshold=bool(games >= 3 and panels == [914, 1102]))


def report(rows, full=False):
    return dict(n=len(rows), games=len({r['key'] for r in rows}), first=len(list(early(rows, 1))),
                five=len(list(early(rows, 5))), eligible=sum(bool(r['details']) for r in rows),
                directions={role: summarize(rows, role, full) for role in ROLES},
                ceiling={kind: ceiling(rows, kind) for kind in KINDS})


def main():
    from .rally_reuse_native import cpu

    files = set()
    data = read(OUT)
    verify(data, files)
    rows = data['rows']
    full = report(rows, True)
    panels = {k: report([r for r in rows if r['panel'] == k]) for k in sorted({r['panel'] for r in rows})}
    detail = {}
    for r in rows:
        if r['extra']:
            z = r['extra']
            detail[record(r)] = dict(contact=r['hits'][0][0], **{
                name: [sum(v[i] for v in z[k]) for k in ('rounded', 'continuous')]
                for i, name in enumerate(z['names'])})
    result = dict(full=full, panels=panels, counts_of_nine=detail, checks=data['checks'],
                  pilot=data['pilot'], complete=len(rows) == 228, native_cpu=data['cpu'], pins=pins(files), cpu=cpu())
    with RESULT.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    print(full['ceiling'], detail, cpu())


if __name__ == '__main__':
    main()
