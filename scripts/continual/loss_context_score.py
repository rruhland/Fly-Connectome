"""CL572. Check first impact, delayed observation, learning and displacement."""
from pathlib import Path
from time import process_time
import json
import numpy as np
from . import loss_context as run, passive_start_score as previous
from .loss_context import ROOT,ROLES,PILOT,setup,source
from .roll_memory_score import grader,check,compare


def report():
    start = process_time()
    results = setup.ROOT/'results.json'
    files = {Path(__file__),ROOT/'PROTOCOL.md',results,source.FIT,source.split.DATA}
    files.update(Path(m.__file__) for m in (run,previous,setup,source,source.split,setup.prior,setup.study,
                 grader,grader.verify,check,check.audit,setup.study.snapshot,compare))
    past = json.loads(results.read_text())
    rows = []
    cpu = 0.
    for i in PILOT:
        path = setup.ROOT/f'aligned-{i}.json.gz'
        files.add(path)
        aligned,score = check.audit.load(path)
        row = dict(case=i,aligned=dict(flights=score[0]))
        for role in ('table','mixture','half','reverse'):
            path = ROOT/f'{role}-{i}.json.gz'
            files.add(path)
            d,score = check.audit.load(path)
            assert d['role']==role
            cpu += d['cpu']
            assert all(aligned[k]==d[k] for k in ('profile_sha256','release','condition','case','rig','survey','twist'))
            players = []
            def capture(k,make,*args):
                step = run.transform(d['survey'],k,make,*args)
                players.append(step.__self__)
                return step
            v = grader.diagnostic(d,score,role,capture)
            actor, = players
            assert previous.first(d)==previous.first(aligned)
            t = check.audit.inputs(aligned,d)
            assert t>previous.first(d)['step']
            assert actor.trace['seen']==past['rows'][i]['estimate']
            assert actor.trace['write']==past['rows'][i]['written']
            assert actor.player.learn and not actor.player.bias.history
            if role=='table':
                ref = d
            check.audit.inputs(ref,d)
            v.update(grader.verify.contrast(d,ref))
            assert v['action'] is None or v['action']>=actor.trace['write']
            v.update(trace=actor.trace,common=t)
            row[role] = v
        print(i,[(k,v['flights'],v.get('action')) for k,v in row.items() if k!='case'],row['mixture']['trace'])
        rows.append(row)
    totals = {k:sum(r[k]['flights'] for r in rows) for k in (*ROLES,'aligned')}
    contrasts = {}
    for k in (*ROLES[1:],'aligned'):
        v = compare.contrast(rows,'mixture',k)
        diff = np.array(v['deltas']).reshape(2,2)
        v.update(rigs=diff.sum(0).tolist(),damping=diff.sum(1).tolist())
        del v['halves']
        contrasts[k] = v
    a = contrasts['table']
    passed = (min(a['rigs'])>0 and a['without_best']>0 and a['damping'][0]>=0 and a['damping'][1]>0
              and totals['mixture']>max(totals['half'],totals['reverse']) and contrasts['aligned']['gains']==4)
    out = dict(rows=rows,totals=totals,contrasts=contrasts,spread=run.spread(),passed=passed,
        cpu=cpu+process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):setup.study.snapshot.digest(f) for f in files})
    print(totals,contrasts,passed,out['cpu'])
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()
