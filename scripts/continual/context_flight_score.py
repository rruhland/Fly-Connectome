"""CL669. Rebuild the optical memories from the public exposures and check active recall."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import json
import numpy as np
from . import context_flight as job,motion_innovation_score as baseline
from .context_flight import ROOT,ROLES,BLOCKS,warm,worker,digest,prior
from .motion_innovation_score import audit,proof,base


def differences(scores,a,b):
    d = np.subtract(scores[a],scores[b])
    blocks = d.sum(axis=1)
    regimes = np.stack([d[0,2:]+d[1,:2],d[0,:2]+d[1,2:]]).sum(axis=1)
    return dict(deltas=d.tolist(),total=int(d.sum()),without_best=int(d.sum()-max(0,d.max())),
                regimes=regimes.tolist(),blocks=blocks.tolist(),gains=int((d>0).sum()),losses=int((d<0).sum()),
                passed=bool(d.sum()>=2 and d.sum()>d.max() and blocks[1]>0 and blocks[0]>=0))


def metrics(rows):
    scores = {k:[[r[k]['flights'] for r in block] for block in rows] for k in ROLES}
    tests = {k:differences(scores,'recall',k) for k in ROLES if k!='recall'}
    repeat = {k:differences(scores,'reset',k) for k in ('static','cold')}
    attention = [r['recall']['attention'] for r in rows[1]]
    # Exposures 1,3,5,7,9. First contrast uses three paired positions.
    preferred = [bool(len(a)>=3 and a[2][0]==9 and a[2][-2]>a[2][-1]) for a in attention]
    passed = (sum(preferred)>=3 and all(tests[k]['passed'] for k in ('pooled','reset'))
              and min(tests[k]['total'] for k in ('static','cold'))>0)
    return dict(scores=scores,tests=tests,repeat=repeat,preferred=preferred,passed=passed)


def report():
    sys.setrecursionlimit(6000)
    begin = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(job.__file__),prior.DATA,prior.ROOT/'results.json'}
    files.update(Path(m.__file__) for m in (proof,proof.proof,baseline,audit.margin,audit.clock,base,
                                           base.response,prior,job.stream))
    bank = warm.warm(files)
    with np.load(audit.source.split.DATA) as data:
        factor,_ = base.response.learn(data)
    saved = worker._read(prior.ROOT/'results.json')
    assert all(digest(k)==v for k,v in saved['pins'].items())
    rows,cpu = [],0.
    for index,block in enumerate(BLOCKS):
        group = []
        for i in range(4):
            records = {role:job.history(role,i,block,files) for role in ROLES}
            for role in ('pooled','recall'):
                assert records[role][0]==saved['rows'][i]['online']['trace'][-1][2]
                if index:
                    assert records[role][1]==rows[0][i][role]['last']
            row,actual = {},{}
            for role in ROLES:
                players = []
                def build(bank,*args):
                    step = job.build(bank,records,*args)
                    players.append(step.__self__.player)
                    return step
                with patch.object(audit,'ROOT',ROOT/block),patch.object(audit.job,'build',build),patch.object(
                        audit.check,'inspect',proof.inspect):
                    if role=='aligned':
                        path = ROOT/block/f'aligned-{i}.json.gz'
                        files.add(path)
                        d,s = audit.check.audit.load(path)
                        def stationary(k,make,*args):
                            return job.build(bank,records,d['survey'],k,make,base,factor)
                        v = audit.grader.diagnostic(d,s,role,stationary)
                        assert v['motion'] is None
                    else:
                        _,v,d = audit.replay(i,role,bank,files)
                tag,angle,setting = job.condition(i,block)
                assert (d['rig'],d['twist'],d['role'])==(tag,angle,role)
                assert [d['release'],d['condition']]==json.loads(json.dumps(setting))
                cpu += d['cpu']
                actual[role],row[role] = d,v
                aligned = actual['aligned']
                assert all(d[k]==aligned[k] for k in ('profile_sha256','case','release_index','survey'))
                if role=='aligned':
                    continue
                audit.check.audit.inputs(aligned,d)
                audit.check.audit.inputs(actual['recall'],d)
                v['vs_recall'] = audit.grader.verify.contrast(d,actual['recall'])
                if v['before_contact']:
                    a,b = audit.readings(d),audit.readings(aligned)
                    n = min(len(a),len(b))
                    end = min(v['first_contact_s'],row['aligned']['first_contact_s'])
                    v['timing'] = audit.margin.timing(a[:n],b[:n],audit.source.job.clock(v['motion']),int(end*1.e9))
                model = players[0].flight.center.flight
                v.update(last=model.trace[-1][2],records=records[role],attention=getattr(model,'attention',[]))
                if role=='static':
                    assert all(x[2]==0 for x in model.trace)
                if role in ('reset','static'):
                    v['errors'],trace = baseline.forecasts(d['record'],prior.weights(),v['stop'])
                    if role=='reset':
                        np.testing.assert_array_equal(trace,model.trace)
            if index==0:
                assert actual['pooled']['record']['tape']==actual['recall']['record']['tape']
            group.append(row)
            print(block,i,[(v['flights'],v['motion'],v['stop']) for v in row.values()],flush=True)
        rows.append(group)
    result = metrics(rows)
    print(result)
    worker._write(ROOT/'results.json',dict(rows=rows,**result,cpu=cpu+process_time()-begin,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    report()
