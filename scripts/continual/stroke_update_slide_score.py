"""CL1859. Verify the second comparison and decompose the first movement's slip."""
import json
from pathlib import Path
import sys

import numpy as np

from . import stroke_update_slide as run
from . import stroke_update_score as score
from .stroke_update_slide import policy, study, digest, read, pins, cpu, OUT, RESULT


def projected_radius(approach):
    # Native diagnostic only. The two positions in the approach can be a substep apart.
    offset = np.subtract(approach[1:4], approach[4:7])
    return float(np.linalg.norm(policy.tangent(offset, np.array(approach[7:10]))))


def slip(arm, row, limits):
    """Evaluate movement at the original crossing time, without a second proposal."""
    d = row['details']
    normal_gap = np.add(d['gap'], d['estimates']['carry'])
    radius = np.linalg.norm(normal_gap)
    unit = normal_gap/radius
    j = row['index']['carry']
    q = []
    for a in (0, j):
        refs = policy.blade.tracking.references(np.array(row['origin']), np.array(row['tapes'][a]), limits)
        posture, _ = policy.blade.tracking.interpolate(refs, d['t'])
        q.append(posture)
    poses = arm.pose(np.stack(q))
    direction = poses[0, 3:] * np.sign(poses[0, 4])
    movement = poses[1, :3] - poses[0, :3]
    in_plane = policy.tangent(movement, direction)
    radial = float(unit@in_plane)
    cross = float(np.linalg.norm(in_plane-radial*unit))
    expected = [float(radius), float(np.linalg.norm(normal_gap-in_plane))]
    reported = [projected_radius(row['approach'][a]) for a in (0, j)]
    return dict(key=row['key'], j=row['j'], radial=radial, cross=cross, expected=expected,
                reported=reported, movement=movement.tolist(), original=normal_gap.tolist())


def inspect(rows, limits, arm):
    parts = [slip(arm, r, limits) for r in rows if r['index']['carry']]
    return dict(cases=parts, n=len(parts), toward=sum(p['radial'] > 0. for p in parts),
                cross_dominates=sum(p['cross'] > abs(p['radial']) for p in parts),
                expected_larger=sum(p['expected'][1] > p['expected'][0] for p in parts),
                reported_larger=sum(p['reported'][1] > p['reported'][0] for p in parts))


def verify(data, files, arm):
    assert all(digest(k) == h for k, h in data['pins'].items())
    assert data['heights'] == run.trial.HEIGHTS
    files.update({Path(__file__), Path(score.__file__), Path(score.scoring.__file__),
                  Path(score.audit.__file__), OUT, study.TRIALS, *map(Path, data['pins'])})
    cases, games, shift, bank, replay = run.inputs(files)
    limits = np.asarray(data['limits'])
    prior, eligible = study.practice(games, bank, limits, arm, shift)
    assert data['practice'] == [prior.n, eligible]
    rows = data['rows']
    decisions = run.moves(cases[:len(rows)], prior, bank, limits, arm, shift, replay)
    for row, (proposal, tapes, case) in zip(rows, decisions, strict=True):
        assert proposal == {k: row[k] for k in proposal}
        np.testing.assert_array_equal(tapes, row['tapes'])
        assert row['wins'][0][0] == case[-1]['near_landed']
        assert row['hits'][0][0] == (case[-1]['near_contact'] is not None)
        assert row['steps'] == [len(q) for q in row['q']]
        assert len(row['wins']) == (9 if len(set(row['wins'][0])) > 1 else 3)
        assert not np.any(np.asarray(row['wins']) & ~np.asarray(row['hits']))
        for k in policy.ROLES:
            a = tapes[row['index']['grid_'+k]]
            refs = study.archive.targets(np.asarray(row['origin']), a, limits)[1:]/study.encoder.PERIOD
            np.testing.assert_allclose(refs, np.rint(refs), atol=1.e-9, rtol=0.)
    return len(cases)


def by_residual(rows):
    active = [r for r in rows if r['index']['carry']]
    result = {}
    for side in ('low', 'high'):
        for zone in ('inside', 'outside'):
            select = []
            for r in active:
                d = r['details']
                if (d['gap'][2]+d['estimates']['carry'][2] < 0.) != (side == 'low'):
                    continue
                if (d['residual']['carry'] <= .076) != (zone == 'inside'):
                    continue
                select.append(r)
            result[side+'_'+zone] = dict(n=len(select))
            if select:
                for k in ('', 'grid_'):
                    result[side+'_'+zone][k+'contrast'] = score.contrast(select, k+'carry', k+'base')
    return result


def main():
    from scripts.experimental import tt1065_rotary_transfer as body
    files = set()
    data = read(OUT)
    arm = body.Arm()
    total = verify(data, files, arm)
    rows = data['rows']
    full = score.report(rows)
    panels = {k: score.report([r for r in rows if r['panel'] == k])
              for k in sorted({r['panel'] for r in rows})}
    criteria = {k: score.gates(full[k]) for k in ('continuous', 'grid')}
    first = read(study.TRIALS)
    slip_report = inspect(first['rows'], np.asarray(first['limits']), arm)
    out = dict(full=full, panels=panels, complete=len(rows) == total, criteria=criteria,
               reissues=sum(len(r['wins'])*len(r['tapes']) for r in rows),
               practice=data['practice'], slip=slip_report, groups=by_residual(rows),
               pins=pins(files), active_cpu=data['cpu'], cpu=cpu())
    with RESULT.open('x') as f:
        json.dump(out, f, indent=2, allow_nan=False)
        f.write('\n')
    print(criteria, full['accuracy_mm'], cpu())


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    main()
