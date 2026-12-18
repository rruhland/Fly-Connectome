"""CL573. Verify response and inverse controls with matched first collisions."""
from pathlib import Path
import json
from time import process_time
from . import loss_retest as run, passive_start_score as previous
from .loss_retest import ROOT,ROLES,setup,source
from .roll_memory_score import grader,check
from .roll_prior_score import difference


def report():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',source.FIT,source.split.DATA}
    files.update(Path(m.__file__) for m in (run,previous,run.control,setup,source,source.split,
        setup.prior,setup.study,grader,grader.verify,check,check.audit,setup.study.snapshot,
        previous.effects,previous.effects.compare))
    rows = []
    cpu = 0.
    for i in range(4):
        row = {}
        for role in ('aligned','table','half','reverse','frozen'):
            path = ROOT/f'{role}-{i}.json.gz'
            files.add(path)
            d,score = check.audit.load(path)
            assert d['role']==role
            rig,roll,condition = run.condition(i)
            assert (d['rig'],d['twist'])==(rig,roll)
            assert [d['release'],d['condition']]==json.loads(json.dumps(condition))
            cpu += d['cpu']
            players = []
            def capture(k,make,*args):
                step = run.transform(d['survey'],k,make,*args)
                if k!='aligned':
                    a = step.__self__
                    players.append((a,a.player.model.n))
                return step
            v = grader.diagnostic(d,score,role,capture)
            if role=='aligned':
                aligned = d
                assert v['motion'] is None
            else:
                assert all(aligned[k]==d[k] for k in ('profile_sha256','release','condition','case','rig','survey','twist'))
                (actor,initial), = players
                assert previous.first(d)==previous.first(aligned)
                t = check.audit.inputs(aligned,d)
                assert t>previous.first(d)['step']
                assert (actor.player.model.n>initial)==(role!='frozen')
                assert not actor.player.bias.history
                if role=='table':
                    ref = d
                    observed = actor.sensor.value
                assert actor.sensor.value==observed
                check.audit.inputs(ref,d)
                v.update(grader.verify.contrast(d,ref))
                if role in ('half','reverse') and v['action'] is not None:
                    assert actor.trace is not None and v['action']>=actor.trace['write']
                v.update(trace=actor.trace,common=t,initial=initial,final=actor.player.model.n)
            row[role] = v
        print(i,[(k,v['flights'],v.get('action')) for k,v in row.items()],row['half']['trace'])
        rows.append(row)
    totals = {k:sum(r[k]['flights'] for r in rows) for k in ROLES}
    contrasts = {k:difference(rows,'half',k) for k in ROLES if k!='half'}
    d = contrasts['table']['deltas']
    passed = (all(v['benefit'] for v in contrasts.values()) and min(d[1],d[3])>0
              and d[0]+d[2]>=0 and contrasts['aligned']['gains']==4)
    out = dict(rows=rows,totals=totals,contrasts=contrasts,passed=passed,cpu=cpu+process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):setup.study.snapshot.digest(f) for f in files})
    print(totals,contrasts,passed,out['cpu'])
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()
