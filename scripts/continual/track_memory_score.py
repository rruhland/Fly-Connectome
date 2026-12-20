"""CL672. Attribute optical learning using independent native reintegration."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import json
import sys
import numpy as np
from . import track_memory as job
from .track_memory import ROOT,ROLES,BLOCKS,warm,worker,digest
from .motion_innovation_score import proof,audit


def measure(rows,a,b):
    d = np.array([r[a]['flights']-r[b]['flights'] for r in rows])
    high = np.array([r['gravity']>1. for r in rows])
    groups = [int(d[k].sum()) for k in (~high,high)]
    return dict(delta=d.tolist(),regimes=groups,without_best=int(d.sum()-d.max()),
        gains=int((d>0).sum()),losses=int((d<0).sum()),
        passed=bool(d.sum()>=3 and d.sum()>d.max() and min(groups)>0))


def report():
    sys.setrecursionlimit(6000)
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(job.__file__),Path(proof.__file__),Path(proof.proof.__file__)}
    bank = warm.warm(files)
    rows,cpu = [],0.
    for block in BLOCKS:
        ref,online = job.reference(block)
        for i in range(4):
            tag,angle,settings = job.condition(i,block)
            row = dict(block=block,index=i,gravity=settings[1][0]['gravity'])
            refs = {}
            for key,k in (('online',online),('static','static')):
                path = ref/f'{k}-{i}.json.gz'
                files.add(path)
                refs[key],s = audit.check.audit.load(path)
                row[key] = dict(flights=s[0])
            for role in ROLES:
                players = []
                def build(*args):
                    step = job.build(*args)
                    players.append(step.__self__.player)
                    return step
                with patch.object(audit,'ROOT',ROOT/block),patch.object(audit.job,'build',build),patch.object(
                        audit.check,'inspect',proof.inspect):
                    _,v,d = audit.replay(i,role,bank,files)
                cpu += d['cpu']
                assert (d['rig'],d['twist'],d['role'])==(tag,angle,role)
                assert [d['release'],d['condition']]==json.loads(json.dumps(settings))
                model = players[0].flight.center.flight
                anchor = refs['static' if role=='late' else 'online']
                assert all(d[k]==anchor[k] for k in ('profile_sha256','case','release_index','survey','release','condition'))
                first = audit.check.audit.inputs(anchor,d)
                t = model.breaks[1]+3 if len(model.breaks)>1 else None
                assert first>=(t if t is not None else min(len(r['record']['history']) for r in (d,anchor)))
                values = np.array(model.trace)
                if role=='late':
                    assert not values[values[:,0]+3<(t or np.inf),2].any()
                if role=='early' and t is not None:
                    np.testing.assert_array_equal(np.diff(values[:,2])[values[1:,0]+3>=t],0.)
                v.update(trace=model.trace,breaks=model.breaks,eligible=t,
                         before=t is not None and t/60<v['first_contact_s'],
                         changes=audit.grader.verify.contrast(d,anchor))
                row[role] = v
            print(block,i,[row[k]['flights'] for k in ('online','static',*ROLES)],flush=True)
            rows.append(row)
    result = {k:measure(rows,*args) for k,args in dict(carry=('online','erase'),
              continuing=('online','early'),delayed=('late','static'),initial=('early','static')).items()}
    totals = {k:sum(r[k]['flights'] for r in rows) for k in ('online','static',*ROLES)}
    print(totals,result)
    worker._write(ROOT/'results.json',dict(rows=rows,totals=totals,result=result,cpu=cpu+process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    report()
