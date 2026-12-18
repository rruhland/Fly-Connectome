"""CL569. Reissue from masked inputs and require identical first contact."""
from pathlib import Path
from time import process_time
import json
import numpy as np
from . import passive_start as run, aligned_hold as still, roll_prior_score as effects
from . import first_position as full, ray_seed as ray
from .passive_start import ROOT,ROLES,job,study,prior
from .roll_memory_score import margin,readings,grader,check


def first(d):
    return next(e for e in d['record']['tape']['events'] if e['kind']=='contact')


def report():
    start = process_time()
    result = prior.ROOT/'results.json'
    files = {Path(__file__),ROOT/'PROTOCOL.md',ROOT/'ALIGNMENT.md',result,prior.source.FIT}
    files.update(Path(m.__file__) for m in (run,still,prior,prior.source,job,study,margin,grader,grader.verify,
                 check,check.audit,study.snapshot,effects,effects.compare,full,ray))
    base = json.loads(result.read_text())
    rows = []
    cpu = 0.
    for i in range(4):
        row = dict(base['rows'][i])
        ref = prior.ROOT/f'hold-{i}.json.gz'
        files.add(ref)
        hold = check.audit.load(ref)[0]
        for role in ('aligned',*ROLES):
            path = ROOT/f'{role}-{i}.json.gz'
            files.add(path)
            d,score = check.audit.load(path)
            assert d['role']==role
            cpu += d['cpu']
            assert all(hold[k]==d[k] for k in ('profile_sha256','release','condition','case','rig','survey','twist'))
            actors = []
            def capture(k,make,*args):
                step = (still if role=='aligned' else run).transform(d['survey'],k,make,*args)
                if k!='aligned':
                    actors.append(step.__self__)
                return step
            v = grader.diagnostic(d,score,role,capture)
            if role=='aligned':
                aligned = d
                tape = np.asarray(d['record']['tape']['actions'])[:,:5]
                assert not tape[1:].any()
                step0 = np.max(abs(tape[0]*study.snapshot.restore().stride))/study.interface.pulses.PERIOD
                assert 0<step0<=.5
                v.update(tick_zero_counts=float(step0),old_impact=first(hold)==first(d))
            else:
                split = check.audit.inputs(aligned,d)
                assert first(aligned)==first(d)
                assert split>first(d)['step']
                # The first delivered x passes to the deferred odd internal step.
                seen = actors[0].seen
                public = None if seen is None else seen+1
                assert v['motion'] is None or public is not None and v['motion']>=public>first(d)['step']
                if v['motion'] is not None:
                    assert split==v['motion']
                v.update(reversal=public,matching_ticks=split)
            v.update(subsequent=max(0,v['flights']-1))
            row[role] = v
        for module,role in ((prior,'online'),(prior,'cold'),(full,'early'),(ray,'bearing'),(ray,'pair')):
            path = module.ROOT/f'{role}-{i}.json.gz'
            files.add(path)
            d,score = check.audit.load(path)
            assert all(aligned[k]==d[k] for k in ('release','condition','profile_sha256','survey'))
            move = check.audit.inputs(aligned,d)
            a,b = readings(d),readings(aligned)
            n = min(len(a),len(b))
            report = margin.timing(a[:n],b[:n],job.clock(move),int(first(d)['time']*1e9))
            row.setdefault('matched',{})[role] = report
            if role in ('online','cold'):
                row[role]['subsequent'] = max(0,score[0]-1)
        print(i,[(k,row[k]['flights'],row[k]['motion'],row[k].get('reversal')) for k in ('aligned',*ROLES)],
              {k:v['lead_ns'] for k,v in row['matched'].items()})
        rows.append(row)
    pairs = (('delayed','aligned'),('delayed','empty'),('online','delayed'),('online','empty'),('cold','empty'))
    comparisons = {k+'-'+v:effects.difference(rows,k,v) for k,v in pairs}
    total = {k:sum(r[k]['flights'] for r in rows) for k in ('online','cold','hold','aligned',*ROLES)}
    out = dict(rows=rows,total=total,comparisons=comparisons,cpu=cpu+process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):study.snapshot.digest(f) for f in files})
    print(total,comparisons,out['cpu'])
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()
