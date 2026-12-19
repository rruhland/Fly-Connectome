"""CL608. Verify delayed movement against identical full-information native replays."""
from pathlib import Path
import json
import gzip
import numpy as np
from . import joint_lead as study, branch_posture_score as prior
from .joint_lead import ROOT,ROLES,engine


def report():
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(study.__file__),Path(prior.__file__)}
    def load(path):
        files.add(path)
        with gzip.open(path) as f:
            raw = json.load(f)
        assert all(prior.digest(p)==d for p,d in raw['pins'].items())
        return raw
    known = {tuple(r['key']):r for i in range(2) for r in load(prior.ROOT/f'part-{i}.json.gz')['rows']}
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
                assert v['actions'][:r['receipt']-r['start']]==ref['trials']['three']['nominal']['actions'][:r['receipt']-r['start']]
                if role=='three':
                    for a,b in zip([v,*trials[role]['shifts']],[ref['trials']['three']['nominal'],*ref['trials']['three']['shifts']],strict=True):
                        assert all(a[k]==z for k,z in b.items())
                assert len(v['angles'])==r['at']-r['first']
            def gap(role):
                diff = np.subtract(trials[role]['nominal']['angles'],trials['three']['nominal']['angles'])
                return dict(first=diff[0].tolist(),pre=diff[-3].tolist(),velocity=(diff[-3]-diff[-4]).tolist())
            outcomes = {k:prior.grade(v) for k,v in trials.items()}
            outcomes['one'] = prior.grade(ref['trials']['one'])
            rows.append(dict(key=r['key'],prior=r['prior'],bits=r['bits'],actions=outcomes,
                             lead=r['first']-r['receipt'],errors={k:gap(k) for k in ROLES}))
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
