"""CL599. Check inverse updates, each proposed action and matched physics."""
from pathlib import Path
from time import process_time
import json
from . import update_transfer as trial
from .update_transfer import ROOT,ROLES,job,prior,runner,learned
from .gravity_axis import source
from .roll_memory_score import grader,check


def compare(deltas):
    if len(deltas)!=8:
        raise ValueError('Expected eight paired scores')
    rigs = [sum(x for i,x in enumerate(deltas) if i%4//2==k) for k in range(2)]
    blocks = [sum(deltas[:4]),sum(deltas[4:])]
    robust = sum(deltas)-max(deltas)
    wins = sum(v>0 for v in deltas)
    losses = sum(v<0 for v in deltas)
    return dict(deltas=deltas,rigs=rigs,blocks=blocks,without_best=robust,wins=wins,losses=losses,
                passed=min(*rigs,*blocks,robust)>0 and min(deltas)>=-2 and wins>losses)


def report():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',source.FIT,source.split.DATA,job.ROOT/'results.json'}
    files.update(Path(m.__file__) for m in (trial,job,job.job,job.experiment,job.source,job.views,learned,runner,
                  prior,source,source.split,prior.study,grader,grader.verify,check,check.audit,
                  prior.study.snapshot,source.job,prior.study.interface))
    rows = []
    cpu = 0.
    for block in range(2):
        for i in range(4):
            row = {}
            rig,roll,condition = trial.condition(block,i)
            for role in ROLES:
                path = ROOT/str(block)/f'{role}-{i}.json.gz'
                files.add(path)
                d,s = check.audit.load(path)
                assert (d['role'],d['rig'],d['twist'])==(role,rig,roll)
                assert [d['release'],d['condition']]==json.loads(json.dumps(condition))
                cpu += d['cpu']
                actors = []
                def capture(k,make,*args):
                    step = job.transform(d['survey'],k,make,*args)
                    p = step.__self__.player
                    actors.append((p,p.model.n))
                    return step
                v = grader.diagnostic(d,s,role,capture)
                (p,n), = actors
                assert n>0 and (p.model.n>n)==(role=='half') and not p.bias.history
                assert all(w['applied']==.5 for w in p.echo.trace)
                v.update(initial=n,final=p.model.n,encounters=len(p.echo.trace))
                if role=='half':
                    ref = d
                else:
                    assert row['half']['initial']==n
                    assert all(ref[k]==d[k] for k in ('profile_sha256','release','condition','case','rig','survey','twist'))
                    check.audit.inputs(ref,d)
                    v.update(grader.verify.contrast(d,ref))
                row[role] = v
            print(block,i,[(k,v['flights'],v.get('action'),round(v['seconds'],2)) for k,v in row.items()],flush=True)
            rows.append(row)
    totals = {k:sum(r[k]['flights'] for r in rows) for k in ROLES}
    diff = compare([r['half']['flights']-r['static']['flights'] for r in rows])
    result = dict(rows=rows,totals=totals,difference=diff,passed=diff['passed'],cpu=cpu+process_time()-start,
                  pins={str(f.resolve().relative_to(Path.cwd())):prior.study.snapshot.digest(f) for f in files})
    print(totals,diff,result['cpu'])
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()
