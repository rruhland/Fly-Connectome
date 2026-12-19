"""CL605. Audit all attempted trials including changed returns and collisions."""
from pathlib import Path
import gzip
import json
from . import ready_motion as trial,branch_posture_score as audit
from .ready_motion import ROLES,ROOT


def report():
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(audit.__file__),Path(trial.__file__),trial.FIT}
    rows = []
    cpu = 0.
    for slot in range(2):
        path = ROOT/f'part-{slot}.json.gz'
        files.add(path)
        with gzip.open(path) as f:
            raw = json.load(f)
        assert all(audit.digest(k)==v for k,v in raw['pins'].items())
        cpu += raw['cpu']
        for r in raw['rows']:
            trials = r['trials']
            assert set(trials)==set(ROLES)
            n = r['receipt']-r['start']
            shared = trials['original']['nominal']['actions'][:n]
            for role in ROLES[1:]:
                assert trials[role]['nominal']['actions'][:n]==shared
            out = {k:audit.grade(v) for k,v in trials.items()}
            assert out['original']['legal']==r['prior']
            rows.append(dict(key=r['key'],prior=r['prior'],window=r['first']-r['receipt'],actions=out))
    assert len({tuple(r['key']) for r in rows})==len(rows)==12
    assert sum(r['prior'] for r in rows)==6
    stats = {k:audit.summary(rows,k) for k in ROLES}
    baseline = max(stats[k]['all']['stable'] for k in ('usual','low'))
    a = stats['frozen']
    passed = (len(a['stable_launches'])>=3 and a['prior']['stable']>=5 and a['all']['stable']>baseline
              and not a['all']['clearance'] and not a['all']['changed'])
    for k,v in stats.items():
        print(k,v['low']['stable'],v['prior']['stable'],v['all'])
    pins = {str(f.resolve().relative_to(Path.cwd())):audit.digest(f) for f in files}
    print(passed,cpu)
    (ROOT/'results.json').write_text(json.dumps(dict(rows=rows,stats=stats,passed=passed,cpu=cpu,pins=pins),
                                              indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    report()
