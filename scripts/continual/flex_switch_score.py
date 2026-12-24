"""CL953. Verify the calibration and compare within each room and release."""
from pathlib import Path
import json
from time import process_time

import numpy as np

from . import flex_switch as trial
from .flex_switch import ROOT, ROLES, job, score, prior


def paired(original, flipped):
    pairs = []
    for i, base in enumerate(original['broad']):
        by_tool = {}
        for groups in (original, flipped):
            rows = {k: groups[k][i] for k in ROLES}
            for row in rows.values():
                assert all(row[f] == base[f] for f in ('seed', 'group', 'level', 'sign', 'angle', 'mode'))
                assert row['flex'] == rows['broad']['flex']
            key = 'flex' if rows['broad']['flex'] else 'rigid'
            by_tool[key] = {k: sum(r['active']) for k, r in rows.items()}
        assert len(by_tool) == 2
        delta = {k: v['broad']-v['fixed'] for k, v in by_tool.items()}
        pairs.append(dict(seed=base['seed'], group=base['group'], alternate=job.run.alternate(base['group']),
                          active=by_tool, delta=delta, difference=delta['rigid']-delta['flex']))
    return pairs


def summary(pairs):
    def total(rows):
        return sum(m['difference'] for m in rows)
    ordered = [total(m for m in pairs if m['alternate'] == alt) for alt in (False, True)]
    omit = [total(m for m in pairs if m['group'] != g) for g in range(4)]
    strata = {k: [[sum(m['active'][t][k] for m in pairs if m['alternate'] == alt)
                   for t in ('rigid', 'flex')] for alt in (False, True)] for k in ROLES}
    return dict(net=total(pairs), order=ordered, omit=omit, strata=strata,
                supported=min(total(pairs), *ordered, *omit) > 0)


def main():
    start = process_time()
    files = {Path(m.__file__) for m in (trial, job, score, job.room, score.base, score.audit.comparison)}
    files.update([Path(__file__), ROOT/'PROTOCOL.md', prior.STATE, prior.ROOT/'results.json', job.room.CAL])
    historical = json.loads((prior.ROOT/'results.json').read_text())
    digest = score.base.digest
    assert all(digest(p) == h for p, h in historical['hashes'].items())
    for g in range(4):
        old, new = [p/f'part-{g}.json.gz' for p in (prior.ROOT, ROOT)]
        files.update([old, new])
        refs = {(r['seed'], r['role']): r for r in job.sim.play.read(old)}
        fresh = job.sim.play.read(new)
        assert len(fresh) == len(ROLES)*3
        for r in fresh:
            ref = refs[r['seed'], r['role']]
            assert ref['flex'] != r['flex']
            assert all(r[f] == ref[f] for f in ('prefix', 'estimate', 'sign', 'angle', 'mode', 'level', 'swap'))
    groups, waits, holds, cpu = score.base.collect(ROLES, trial.verify, job.room.ROOMS)
    assert all(len(groups[k]) == 8 and len(waits[k]) == 4 for k in ROLES)
    result = score.audit.comparison.grade(groups, waits, holds, target='broad')
    pairs = paired(historical['groups'], groups)
    forecasts = {k: float(np.mean([r['same_commands']['all'] for r in rows if r['same_commands']['n']]))
                 for k, rows in groups.items()}
    result.update(pairs=pairs, interaction=summary(pairs), forecasts=forecasts,
                  groups=groups, waits=waits, holds=holds, cpu=cpu+process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result, allow_nan=False)+'\n')
    print(result['interaction'], forecasts, result['cpu'])
    for k, s in result['scores'].items():
        m = result['motion'][k]
        print(k, s['pair'], s['triple'], s['all_active'], s['target_hits'], s['ends'],
              m['reversals_per_s'], m['motion']['actual']['jerk_per_speed'])


if __name__ == '__main__':
    main()
