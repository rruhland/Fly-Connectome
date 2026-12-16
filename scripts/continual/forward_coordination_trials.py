"""CL325. Keep the CL324 interface, commands and scorer controls fixed."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import joint_coupling_trials as job,joint_coupling_score as baseline,forward_coordination as learner
from .joint_coupling_trials import digest,_read,_write

ROOT = Path('artifacts/cl325_forward_coordination')


@contextmanager
def study():
    def save(path,data):
        for m in (learner.previous,learner.forward,baseline):
            p = Path(m.__file__).resolve().relative_to(Path.cwd())
            data['pins'][str(p)] = digest(p)
        data['pins'][str(Path(__file__).resolve().relative_to(Path.cwd()))] = digest(__file__)
        _write(path,data)
    with patch.multiple(job,ROOT=ROOT,learner=learner,_write=save),patch.multiple(baseline,ROOT=ROOT,learner=learner):
        yield


def report():
    with study():
        out = baseline.report()
    earlier = job.ROOT/'results.json'
    old = _read(earlier)
    files = {earlier,Path(__file__),Path(learner.__file__),Path(learner.forward.__file__)}
    for slot in range(3):
        path = job.ROOT/f'case-{slot}.json.gz'
        files.add(path)
        a,b = _read(path),_read(ROOT/path.name)
        for r,s in zip(a['rows'],b['rows'],strict=True):
            assert r['launch']==s['launch']
            for role in ('supplied','frozen'):
                j = learner.ROLES.index(role)
                for key in ('award','hit','issued','enc'):
                    assert r[key][j]==s[key][j]
    out['pins'].update({str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
    def count(data,k):
        return sum(g[k]['legal'] for g in data['groups'])
    out['gates']['shuffle'] = baseline.criterion(out['groups'],'shuffle')
    out['passed'] = out['gates']['carry'] and count(out,'carry')>max(
        count(out,'simple'),count(out,'shuffle'),count(old,'carry'))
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
            print(k,*[(v['legal'],v['stable'],v['saved'],v['lost'],v['groups']) for g in r['groups'] for v in [g[k]]])
