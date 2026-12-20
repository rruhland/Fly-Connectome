"""CL683. Reconstruct new starts and stratify comparisons by schedule and camera."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import json
import sys
import numpy as np
from . import held_transfer as job
from .held_transfer import ROOT,ROLES,SOURCES,worker,digest
from .motion_innovation_score import audit,proof,base


def compare(scores,a,b):
    delta = np.subtract(scores[a],scores[b])
    fixtures = [int(delta[::2].sum()),int(delta[1::2].sum())]
    schedules = [int(delta[0]+delta[3]),int(delta[1]+delta[2])]
    return dict(delta=delta.tolist(),fixtures=fixtures,schedules=schedules,
        without_best=int(delta.sum()-delta.max()),passed=bool(delta.sum()>=2 and min(fixtures+schedules)>0
        and delta.sum()>delta.max()))


def summary(rows):
    scores = {k:[r[k]['flights'] for r in rows] for k in ROLES}
    tests = {}
    for s in SOURCES:
        key = s+'_success'
        early = all(r[key]['early']['early_stereo'] and r[key].get('timing',{}).get('detected') for r in rows)
        comparisons = {k:compare(scores,key,k) for k in (s+'_pooled',s+'_sample','practice','frozen','novice','aligned')}
        tests[s] = dict(early=early,comparisons=comparisons,
            passed=early and all(comparisons[k]['passed'] for k in (s+'_pooled',s+'_sample','practice')))
    return dict(scores=scores,totals={k:sum(v) for k,v in scores.items()},tests=tests,
                passed=all(t['passed'] for t in tests.values()))


def report():
    sys.setrecursionlimit(6000)
    start = process_time()
    files = {Path(__file__),Path(proof.__file__),Path(proof.proof.__file__),Path(audit.margin.__file__),
             Path(audit.clock.__file__),Path(base.__file__),Path(base.response.__file__)}
    banks,selection = job.checkpoints(files)
    with np.load(audit.source.split.DATA) as data:
        factor,_ = base.response.learn(data)
    rows,cpu = [],0.
    for i in range(4):
        row,records = {},{}
        for role in ROLES:
            if role=='aligned':
                path = ROOT/f'{role}-{i}.json.gz'
                files.add(path)
                d,s = audit.check.audit.load(path)
                def still(k,make,*_):
                    return job.build(banks,d['survey'],k,make,base,factor)
                with patch.object(audit.check,'inspect',proof.inspect):
                    v = audit.grader.diagnostic(d,s,role,still)
                assert v['motion'] is None
            else:
                def rebuild(_,view,k,make,*args):
                    return job.build(banks,view,k,make,*args)
                with patch.object(audit,'ROOT',ROOT),patch.object(audit.job,'build',rebuild),patch.object(
                        audit.check,'inspect',proof.inspect):
                    _,v,d = audit.replay(i,role,banks.get(role,banks['practice']),files)
            tag,angle,settings = job.condition(i)
            assert (d['rig'],d['twist'],d['role'])==(tag,angle,role)
            assert [d['release'],d['condition']]==json.loads(json.dumps(settings))
            assert (str(job.right.SCREEN) in d['pins'])==bool(i%2)
            cpu += d['cpu']
            records[role],row[role] = d,v
            if role=='aligned':
                continue
            aligned = records['aligned']
            assert all(d[k]==aligned[k] for k in ('profile_sha256','survey','release_index','case'))
            audit.check.audit.inputs(aligned,d)
            audit.check.audit.inputs(records['practice'],d)
            v['vs_practice'] = audit.grader.verify.contrast(d,records['practice'])
            if v['before_contact']:
                a,b = audit.readings(d),audit.readings(aligned)
                n = min(len(a),len(b))
                t = min(v['first_contact_s'],row['aligned']['first_contact_s'])
                v['timing'] = audit.margin.timing(a[:n],b[:n],audit.source.job.clock(v['motion']),int(t*1.e9))
        rows.append(row)
    result = summary(rows)
    print(result['totals'],result['scores'],result['passed'])
    worker._write(ROOT/'results.json',dict(rows=rows,**result,selection=selection,cpu=cpu+process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    report()
