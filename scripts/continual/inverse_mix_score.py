"""CL578. Reconstruct inverse mixtures, score their predictions and first changes."""
from pathlib import Path
import json
from time import process_time
import numpy as np
from . import inverse_mix as run,passive_start_score as previous
from .inverse_mix import ROOT,ROLES,panel,source,prior
from .roll_memory_score import grader,check
from .roll_prior_score import difference


def summary(m):
    a = np.asarray(m.trace)
    err = np.sqrt(a[:,2:].sum(0)/(a[:,1].sum()*5))
    return dict(rmse=err.tolist(),weight=m.w.tolist(),
                early=a[:60,0].mean().item(),late=a[-60:,0].mean().item())


def report():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',source.FIT,source.split.DATA,panel.ROOT/'results.json'}
    files.update(Path(m.__file__) for m in (run,run.local,run.drive,run.runner,run.base,previous,panel,
        panel.control,prior,source,source.split,prior.study,grader,grader.verify,check,check.audit,
        prior.study.snapshot,previous.effects,previous.effects.compare))
    rows = []
    cpu = 0.
    old = json.loads((panel.ROOT/'results.json').read_text())
    for i in range(4):
        row = {}
        for role in ('aligned','table','fixed','mix','rapid','opposite','empty','frozen'):
            historic = role not in ROLES
            path = (panel.ROOT if historic else ROOT)/f'{role}-{i}.json.gz'
            files.add(path)
            d,s = check.audit.load(path)
            assert d['role']==role
            rig,roll,condition = panel.condition(i)
            assert (d['rig'],d['twist'])==(rig,roll)
            assert [d['release'],d['condition']]==json.loads(json.dumps(condition))
            if role=='aligned':
                aligned = d
            else:
                assert all(aligned[k]==d[k] for k in ('profile_sha256','release','condition','case','rig','survey','twist'))
                assert previous.first(d)==previous.first(aligned)
                first = check.audit.inputs(aligned,d)
                assert first>previous.first(d)['step']
            if historic:
                v = old['rows'][i][role]
                assert v['flights']==s[0]
            else:
                cpu += d['cpu']
                actors = []
                def capture(k,make,*args):
                    step = run.transform(d['survey'],k,make,*args)
                    p = step.__self__.motor.__self__.player
                    actors.append((p,p.model.n))
                    return step
                v = grader.diagnostic(d,s,role,capture)
                (p,n), = actors
                assert (n==0)==(role in ('rapid','empty'))
                assert (p.model.n>n)==(role!='frozen')
                assert not p.bias.history and p.unit==.1
                if role=='fixed':
                    ref = d
                check.audit.inputs(ref,d)
                v.update(grader.verify.contrast(d,ref))
                if role in ('mix','opposite'):
                    v.update(inverse=summary(p.model))
                v.update(common=first,initial=n,final=p.model.n)
            row[role] = v
        print(i,[(k,v['flights'],v.get('action')) for k,v in row.items()],flush=True)
        rows.append(row)
    totals = {k:sum(r[k]['flights'] for r in rows) for k in rows[0]}
    contrasts = {k:difference(rows,'mix',k) for k in rows[0] if k!='mix'}
    practice = difference(rows,'fixed','empty')
    updates = difference(rows,'fixed','frozen')
    passed = (all(contrasts[k]['benefit'] for k in ROLES if k!='mix') and
              totals['mix']>=.8*totals['table'] and contrasts['aligned']['gains']==4)
    out = dict(rows=rows,totals=totals,contrasts=contrasts,practice=practice,updates=updates,
             passed=passed,cpu=cpu+process_time()-start,
             pins={str(f.resolve().relative_to(Path.cwd())):prior.study.snapshot.digest(f) for f in files})
    print(totals,practice,updates,passed,out['cpu'])
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()
