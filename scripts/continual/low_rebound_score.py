"""Shared paired replay against the matched restitution crossover."""
from pathlib import Path
from time import process_time
import json

from . import rebound_cross as cross
from . import low_rebound as sim
from .body_recheck import score


def paired(study, verify, check, files, level=.74):
    start = process_time()
    root = study.ROOT
    archives = (sim.source.ROOT, cross.ROOT)
    files.update({Path(__file__), Path(study.__file__), Path(sim.__file__), Path(sim.trial.__file__),
                  Path(score.__file__), Path(f'scripts/continual/{study.SCRIPT}.cjs'),
                  root/'PROTOCOL.md', sim.source.CAL, sim.prior.STATE})
    digest = score.base.digest
    saved = {}
    for role, folder in zip(('reset','broad'), archives, strict=True):
        path = folder/'results.json'
        saved[role] = d = json.loads(path.read_text())
        files.add(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
    groups, waits, holds, cpu = score.base.collect(study.ROLES, verify, sim.job.room.ROOMS)
    groups['base'] = []
    waits['base'] = d['waits']['broad']
    for clip in d['groups'][{.74:'low', .83:'high'}[level]]:
        assert clip['level']==level
        groups['base'].append(dict(clip, role='base'))
        record, = [r for r in saved[clip['role']]['holds']
                   if r['role']==clip['role'] and r['seed']==clip['seed']]
        holds.append(dict(record,role='base'))
    assert all(len(v)==16 for v in groups.values()) and all(len(v)==4 for v in waits.values())
    counts = {k:0 for k in study.ROLES}
    for g in range(4):
        a,b,c = [p/f'part-{g}.json.gz' for p in (*archives, root)]
        files.update((a,b,c))
        raw = {r['seed']:r for path, role in ((a,'reset'),(b,'broad')) for r in sim.job.sim.play.read(path)
               if r['role']==role and r['level']==level}
        assert len(raw)==4
        for row in sim.job.sim.play.read(c):
            if row['level'] is None:
                continue
            ref = raw[row['seed']]
            assert all(row[k]==ref[k] for k in ('level','angle','estimate','sign','flex','prefix','swap','offer'))
            k = row['role']
            m, = [r for r in groups[k] if r['seed']==row['seed']]
            m['first_vs_base'] = score.audit.comparison.match(row, ref)
            counts[k] += check(row,ref)
    result = score.audit.comparison.grade(groups,waits,holds,target='broad')
    result.update(groups=groups, waits=waits, holds=holds, audited=counts, cpu=cpu+process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})
    return result


def save(root, result):
    (root/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['scores'], result['audited'], result['checks'], result['cpu'])
    for k, m in result['motion'].items():
        print(k,m['reversals_per_s'],m['motion']['actual']['jerk_per_speed'],m['early'])
