"""CL580. Separate transfer from online gains in a second environment panel."""
from pathlib import Path
import json
from time import process_time
from . import fixed_retest as run,passive_start_score as previous
from .fixed_retest import ROOT,ROLES,source,prior
from .roll_memory_score import grader,check
from .roll_prior_score import difference


def compare(rows,k):
    c = difference(rows,'fixed',k)
    c['damping'] = [sum(c['deltas'][i::2]) for i in (0,1)]
    c['time'] = [r['fixed']['seconds']-r[k]['seconds'] for r in rows]
    c['pass_pair'] = c['benefit'] and min(c['damping'])>=0
    return c


def report():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',source.FIT,source.split.DATA}
    files.update(Path(m.__file__) for m in (run,run.mix,run.drive,run.runner,run.base,previous,prior,
        source,source.split,prior.study,grader,grader.verify,check,check.audit,
        prior.study.snapshot,previous.effects,previous.effects.compare))
    rows = []
    cpu = 0.
    for i in range(4):
        row = {}
        for role in ('aligned','fixed','frozen','empty','delayed'):
            path = ROOT/f'{role}-{i}.json.gz'
            files.add(path)
            d,s = check.audit.load(path)
            assert d['role']==role
            rig,roll,condition = run.condition(i)
            assert (d['rig'],d['twist'])==(rig,roll)
            assert [d['release'],d['condition']]==json.loads(json.dumps(condition))
            cpu += d['cpu']
            actors = []
            def capture(k,make,*args):
                step = run.transform(d['survey'],k,make,*args)
                if k!='aligned':
                    p = step.__self__.motor.__self__.player
                    actors.append((p,p.model.n))
                return step
            v = grader.diagnostic(d,s,role,capture)
            if role=='aligned':
                aligned = d
                assert v['motion'] is None
            else:
                assert all(aligned[k]==d[k] for k in ('profile_sha256','release','condition','case','rig','survey','twist'))
                assert previous.first(d)==previous.first(aligned)
                first = check.audit.inputs(aligned,d)
                assert first>previous.first(d)['step']
                (p,n), = actors
                assert (n==0)==(role=='empty') and (p.model.n>n)==(role!='frozen')
                assert not p.bias.history and (role=='delayed' or p.unit==.1)
                if role=='fixed':
                    ref = d
                check.audit.inputs(ref,d)
                v.update(grader.verify.contrast(d,ref))
                v.update(common=first,initial=n,final=p.model.n)
            row[role] = v
        print(i,[(k,v['flights'],v.get('action'),round(v['seconds'],2)) for k,v in row.items()],flush=True)
        rows.append(row)
    totals = {k:sum(r[k]['flights'] for r in rows) for k in ROLES}
    contrasts = {k:compare(rows,k) for k in ROLES if k!='fixed'}
    feasible = totals['fixed']>=.8*totals['delayed'] and contrasts['aligned']['gains']==4
    out = dict(rows=rows,totals=totals,contrasts=contrasts,feasible=feasible,
             practice=feasible and contrasts['empty']['pass_pair'],updates=feasible and contrasts['frozen']['pass_pair'],
             cpu=cpu+process_time()-start,
             pins={str(f.resolve().relative_to(Path.cwd())):prior.study.snapshot.digest(f) for f in files})
    print(totals,contrasts,out['practice'],out['updates'],out['cpu'])
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()
