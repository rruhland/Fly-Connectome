"""CL575. Audit matched starts, optical histories and direct joint commands."""
from pathlib import Path
from time import process_time
import json
from . import free_steering as run, passive_start_score as previous
from .free_steering import base,prior,runner,source
from .roll_memory_score import grader,check
from .roll_prior_score import difference


def score(module,old,roles,target,decide,extra=()):
    start = process_time()
    files = {Path(__file__),module.ROOT/'PROTOCOL.md',source.FIT,source.split.DATA,*extra}
    files.update(Path(m.__file__) for m in (run,module,previous,runner,prior,base,source,source.split,
        prior.study,grader,grader.verify,check,check.audit,prior.study.snapshot,previous.effects,previous.effects.compare))
    rows = []
    cpu = 0.
    for i in range(4):
        row = {}
        for role in roles:
            owner = old.get(role,module)
            path = owner.ROOT/f'{role}-{i}.json.gz'
            files.add(path)
            d,s = check.audit.load(path)
            assert d['role']==role
            rig,roll,condition = prior.condition(i)
            assert (d['rig'],d['twist'])==(rig,roll)
            assert [d['release'],d['condition']]==json.loads(json.dumps(condition))
            if owner is module:
                cpu += d['cpu']
            actors = []
            def capture(k,make,*args):
                if k=='aligned':
                    return runner.hold.transform(d['survey'],k,make,*args)
                step = owner.transform(d['survey'],k,make,*args)
                mask = step.__self__
                p = mask.motor.__self__.player
                actors.append((mask,p,p.model.n))
                return step
            v = grader.diagnostic(d,s,role,capture)
            if role=='aligned':
                aligned = d
                assert v['motion'] is None
            else:
                assert all(aligned[k]==d[k] for k in ('profile_sha256','release','condition','case','rig','survey','twist'))
                (mask,p,n), = actors
                assert previous.first(d)==previous.first(aligned)
                t = check.audit.inputs(aligned,d)
                assert t>previous.first(d)['step']
                assert mask.seen is not None and t>=mask.seen+1
                assert (n==0)==(role in ('blank','cold_unit'))
                assert (p.model.n>n)==(role not in ('frozen',))
                if role in run.ROLES:
                    assert p.effect[0,0]==0.
                assert not p.bias.history
                if role=='delayed':
                    ref = d
                check.audit.inputs(ref,d)
                v.update(grader.verify.contrast(d,ref))
                v.update(common=t,initial=n,final=p.model.n,unit=getattr(p,'unit',None))
            row[role] = v
        rows.append(row)
        print(i,[(k,v['flights'],round(v['seconds'],2),v.get('action'),v['reason']) for k,v in row.items()],flush=True)
    totals = {k:sum(r[k]['flights'] for r in rows) for k in roles}
    contrasts = {k:difference(rows,target,k) for k in roles if k!=target}
    result = decide(totals,contrasts)
    out = dict(rows=rows,totals=totals,contrasts=contrasts,**result,cpu=cpu+process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):prior.study.snapshot.digest(f) for f in files})
    print(totals,contrasts,result,out['cpu'])
    (module.ROOT/'results.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')


def decide(t,c):
    keep = c['aligned']['benefit'] and not c['aligned']['losses']
    return dict(steering=keep,passed=keep and t['steer']>=.8*t['delayed'] and min(c['blank']['rigs'])>0)


if __name__=='__main__':
    score(run,dict(aligned=base,delayed=base),('aligned','delayed',*run.ROLES),'steer',decide)
