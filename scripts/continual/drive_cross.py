"""CL955. Change which joint receives each simulated response."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

from .flex_switch import job, score, prior

ROOT = Path('artifacts/cl955_drive_cross')
ROLES = ('broad', 'fixed')
original = job.run.alternate
jobs = job.room.jobs


def calibrated(g):
    # Replay the same leveling references under the changed drive for the
    # CL844 encoder check. Freeze the previous optical timing estimate.
    with job.sim.play.engine(job.SCRIPT) as engine:
        for case, (record, delay) in jobs(g):
            prefix = job.run.panel.study.start(job.bind(engine, g, 'broad'), case[0], case[-1])
            q = [[round(x / job.STEP) for x in t['encoder']] for t in prefix['prep']]
            yield case, (dict(record, q=q), delay)


@contextmanager
def experiment():
    with patch.multiple(job, ROOT=ROOT, STATE=prior.STATE, ROLES=ROLES), \
            patch.object(job.room, 'jobs', calibrated), patch.object(job.run, 'alternate', lambda g: not original(g)):
        yield


def verify(g):
    with experiment():
        return score.verify(g)


def effects(archive, fresh):
    rows = []
    for i, ref in enumerate(archive['broad']):
        records = [archive, fresh]
        if original(ref['group']):
            records.reverse()
        a, b = [{k: t[k][i] for k in ROLES} for t in records]
        for r in [*a.values(), *b.values()]:
            assert all(r[key] == ref[key] for key in ('seed', 'group', 'level', 'angle', 'flex', 'mode', 'sign'))
        standard, alternate = [{k:sum(v['active']) for k, v in d.items()} for d in (a, b)]
        difference = (standard['broad']-standard['fixed'])-(alternate['broad']-alternate['fixed'])
        rows.append(dict(seed=ref['seed'], group=ref['group'], standard=standard, alternate=alternate,
                         difference=difference))
    splits = [sum(r['difference'] for r in rows if original(r['group']) == alt) for alt in (False, True)]
    omit = [sum(r['difference'] for r in rows if r['group'] != g) for g in range(4)]
    return dict(rows=rows, splits=splits, omit=omit, passed=min(*splits, *omit)>0)


def report():
    start = process_time()
    digest = score.base.digest
    files = {Path(__file__), ROOT/'PROTOCOL.md', prior.STATE, prior.ROOT/'results.json', job.room.CAL,
             Path(job.__file__), Path(score.__file__), Path(job.run.__file__), Path(job.room.__file__)}
    old = json.loads((prior.ROOT/'results.json').read_text())
    assert all(digest(p) == h for p, h in old['hashes'].items())
    for g in range(4):
        old_path, fresh_path = [p/f'part-{g}.json.gz' for p in (prior.ROOT, ROOT)]
        files.update((old_path, fresh_path))
        refs = {(r['seed'], r['role']): r for r in job.sim.play.read(old_path)}
        fresh = job.sim.play.read(fresh_path)
        assert len(fresh) == 6
        for r in fresh:
            ref = refs[r['seed'], r['role']]
            assert ref['estimate'] == r['estimate'] and ref['prefix']['origin'] == r['prefix']['origin']
            assert all(a['issued'] == b['issued'] for a, b in zip(
                ref['prefix']['prep'], r['prefix']['prep'], strict=True))
    groups, waits, holds, cpu = score.base.collect(ROLES, verify, job.room.ROOMS)
    scored = score.audit.comparison.grade(groups, waits, holds, target='broad')
    scored.update(groups=groups, waits=waits, holds=holds, interaction=effects(old['groups'], groups),
                  cpu=cpu+process_time()-start, pins={str(p.resolve().relative_to(Path.cwd())):
                  digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(scored, allow_nan=False)+'\n')
    print(scored['interaction'], scored['scores'], scored['cpu'])


if __name__ == '__main__':
    if sys.argv[1] == 'score':
        report()
    else:
        with experiment():
            print('CPU', job.generate(int(sys.argv[1])))
