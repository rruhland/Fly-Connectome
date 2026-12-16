"""CL327. Use the native CL324 environment with CL326 adaptive weighting."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import sys
from . import weighted_coordination as learner,forward_coordination_trials as old
from .forward_coordination_trials import job,baseline,digest,_read,_write

ROOT = Path('artifacts/cl327_weighted_coordination')


@contextmanager
def study():
    def save(path,data):
        for m in (old.learner,old.learner.previous,learner.evidence,learner.forward,baseline):
            p = Path(m.__file__).resolve().relative_to(Path.cwd())
            data['pins'][str(p)] = digest(p)
        data['pins'][str(Path(__file__).resolve().relative_to(Path.cwd()))] = digest(__file__)
        _write(path,data)
    with patch.multiple(job,ROOT=ROOT,learner=learner,_write=save),patch.multiple(baseline,ROOT=ROOT,learner=learner):
        yield


def report():
    with study():
        out = baseline.report()
    files = {Path(__file__),Path(learner.__file__),Path(learner.evidence.__file__)}
    for slot in range(3):
        path = old.ROOT/f'case-{slot}.json.gz'
        files.add(path)
        a,b = _read(path),_read(ROOT/path.name)
        for r,s in zip(a['rows'],b['rows'],strict=True):
            assert r['launch']==s['launch']
            for role in ('supplied','frozen','first','automatic','simple','raw','diagonal','last'):
                j = learner.ROLES.index(role)
                i = old.learner.ROLES.index('carry' if role=='automatic' else role)
                for key in ('award','hit','issued','enc','maps'):
                    assert r[key][i]==s[key][j]
    out['pins'].update({str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
    out['pooled'] = {k:sum(g[k]['legal'] for g in out['groups']) for k in learner.ROLES}
    out['passed'] = out['gates']['carry'] and out['pooled']['carry']>max(
        out['pooled'][k] for k in ('constant','reverse','automatic'))
    return out


if __name__=='__main__':
    if len(sys.argv)==2:
        with study():
            job.run(int(sys.argv[1]))
    else:
        r = report()
        _write(ROOT/'results.json',r)
        print(r['passed'],r['gates'],r['cpu'],r['branches'],r['update_p99_ms'])
        for k in learner.ROLES:
            print(k,r['pooled'][k],*[(v['legal'],v['stable'],v['saved'],v['lost'],v['groups']) for g in r['groups'] for v in [g[k]]])
