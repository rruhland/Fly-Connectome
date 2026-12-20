"""CL687. Verify delayed movement against identical full-information native replays."""
from pathlib import Path
import json
import gzip

from . import vision_deadline as study, branch_posture_score as prior
from .vision_deadline import ROOT,ROLES,release,original


def report():
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(study.__file__),Path(prior.__file__)}
    def load(path):
        files.add(path)
        with gzip.open(path) as f:
            raw = json.load(f)
        assert all(prior.digest(p)==d for p,d in raw['pins'].items())
        return raw
    known = {tuple(r['key']):r for i in range(2) for r in load(prior.ROOT/f'part-{i}.json.gz')['rows']}
    controls = {tuple(r['key']):r for i in range(4) for r in load(original.ROOT/f'part-{i}.json.gz')['rows']}
    rows = []
    cpu = 0.
    for i in range(4):
        raw = load(ROOT/f'part-{i}.json.gz')
        cpu += raw['cpu']
        for r in raw['rows']:
            ref = known.pop(tuple(r['key']))
            assert all(r[k]==ref[k] for k in ('first','receipt','at','bits','prior'))
            trials = r['trials']
            for role in ROLES:
                v = trials[role]['nominal']
                n = release(role,r['hit'],r['first'],r['receipt'])-r['start']
                assert v['actions'][:n]==ref['trials']['one']['nominal']['actions'][:n]
                if role in ('three','preview'):
                    ctrl = controls[tuple(r['key'])]['trials'][role]
                    for a,b in zip([v,*trials[role]['shifts']],[ctrl['nominal'],*ctrl['shifts']],strict=True):
                        assert a=={k:z for k,z in b.items() if k!='angles'}
            outcomes = {k:prior.grade(v) for k,v in trials.items()}
            outcomes['one'] = prior.grade(ref['trials']['one'])
            rows.append(dict(key=r['key'],prior=r['prior'],bits=r['bits'],actions=outcomes,
                             lead=r['first']-r['receipt'],hit_lead=r['first']-r['hit'],releases={k:release(k,r['hit'],r['first'],r['receipt']) for k in ROLES}))
    assert not known and len(rows)==12
    stats = {k:prior.summary(rows,k) for k in (*ROLES,'one')}
    passed = []
    for k,v in stats.items():
        if (k!='three' and v['low']['stable']>=4 and len(v['stable_launches'])>=3 and
                v['prior']['stable']>=5 and not v['all']['changed'] and not v['all']['clearance']):
            passed.append(k)
        print(k,v['low']['stable'],v['prior']['stable'],v['all'])
    print(passed,cpu)
    result = dict(rows=rows,stats=stats,passed=passed,cpu=cpu,
                  pins={str(f.resolve().relative_to(Path.cwd())):prior.digest(f) for f in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()
