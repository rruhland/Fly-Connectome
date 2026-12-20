"""CL667. Verify public-only reissue and score velocity changes on identical tracks."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import json
import sys
import numpy as np
from . import motion_innovation as job,visible_gap_score as proof,achieved_drop as base
from .motion_innovation import ROOT,ROLES,warm,stream,worker,digest,frame
from .interleaved_play import audit


def benefit(a,b):
    d = np.subtract(a,b)
    halves = d.reshape(2,2).sum(1)
    return dict(deltas=d.tolist(),halves=halves.tolist(),passed=bool(
        d.sum()>=2 and d.sum()>d.max() and halves.min()>0))


def forecasts(r,weights,stop):
    q = frame.model.bus.pulses.sensor.encoder(np.array(r['history'][0][1]))
    plane = frame.prior.body.Arm().pose(q)[0,2]+.026
    clocks = {k:stream.Clock(job.Motion(weights,k),'keep') for k in ROLES[1:-1]}
    clocks['ballistic'] = stream.Clock(frame.visible_returns.Flight(),'keep')
    estimates = {}
    for j,(x,*_) in enumerate(r['history'][:stop]):
        if x is None:
            continue
        y = {k:c.update(j-1,x,plane) for k,c in clocks.items()}
        if y['online'] is not None and y['static'] is not None:
            estimates[j] = y
    prev = 0.
    result = []
    for e in r['tape']['events']:
        if e['kind']!='contact':
            continue
        t = e['time']
        tick = max((j for j in estimates if (j-3)/60>=prev and j/60<t),default=None)
        errors = {} if tick is None else {
            k:[1000*(v[0]/60-t),*(v[2]-e['incoming'])] for k,v in estimates[tick].items() if v is not None}
        result.append(dict(first=not prev,contact=t,tick=tick,errors=errors))
        prev = t
    return result,clocks['online'].center.flight.trace


def report():
    sys.setrecursionlimit(6000)
    begin = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(job.__file__),job.DATA,frame.prior.body.MODEL}
    files.update(Path(m.__file__) for m in (proof,proof.proof,audit.margin,audit.clock,base,
                        base.response,frame.visible_returns,frame.prior.body,frame.model.bus.pulses.sensor))
    bank,weights = warm.warm(files),job.weights()
    with np.load(audit.source.split.DATA) as data:
        factor,_ = base.response.learn(data)
    rows,errors,cpu = [],[],0.
    for i in range(4):
        row,actual = {},{}
        for role in ROLES:
            players = []
            def build(*args):
                step = job.build(*args)
                players.append(step.__self__.player)
                return step
            with patch.object(audit,'ROOT',ROOT),patch.object(audit.job,'build',build),patch.object(
                    audit.check,'inspect',proof.inspect):
                if role=='aligned':
                    path = ROOT/f'aligned-{i}.json.gz'
                    files.add(path)
                    d,s = audit.check.audit.load(path)
                    v = audit.grader.diagnostic(d,s,role,lambda k,make,*_:job.build(bank,d['survey'],k,make,base,factor))
                    assert v['motion'] is None
                else:
                    _,v,d = audit.replay(i,role,bank,files)
            tag,angle,setting = job.condition(i)
            assert (d['rig'],d['twist'],d['role'])==(tag,angle,role)
            assert [d['release'],d['condition']]==json.loads(json.dumps(setting))
            cpu += d['cpu']
            actual[role],row[role] = d,v
            aligned = actual['aligned']
            assert all(d[k]==aligned[k] for k in ('profile_sha256','case','release_index','survey'))
            if role=='aligned':
                continue
            audit.check.audit.inputs(aligned,d)
            audit.check.audit.inputs(actual['online'],d)
            v['vs_online'] = audit.grader.verify.contrast(d,actual['online'])
            if v['before_contact']:
                a,b = audit.readings(d),audit.readings(aligned)
                n = min(len(a),len(b))
                end = min(v['first_contact_s'],row['aligned']['first_contact_s'])
                v['timing'] = audit.margin.timing(a[:n],b[:n],audit.source.job.clock(v['motion']),int(end*1.e9))
            if role!='ballistic':
                trace = players[0].flight.center.flight.trace
                v['trace'] = trace
                if role=='static':
                    assert all(x[2]==0 for x in trace)
            if role in ('online','static'):
                v['errors'],shadow = forecasts(d['record'],weights,v['stop'])
                if role=='online':
                    np.testing.assert_array_equal(shadow,v['trace'])
                errors.extend(v['errors'])
        rows.append(row)
        print(i,[(v['flights'],v['motion'],v['stop']) for v in row.values()],flush=True)
    summary = []
    for first in (True,False):
        cases = [v for v in errors if v['first']==first]
        common = [v['errors'] for v in cases if v['errors']]
        mae = {k:np.mean(np.abs([a[k] for a in common]),axis=0).tolist() for k in ('online','static')} if common else {}
        summary.append(dict(n=len(cases),matched=len(common),mae=mae))
    scores = {k:[r[k]['flights'] for r in rows] for k in ROLES}
    pairs = {k:benefit(scores['online'],scores[k]) for k in ROLES if k!='online'}
    changed = [r['static']['vs_online']['action'] for r in rows]
    passed = (all(pairs[k]['passed'] for k in ('static','reverse','cold')) and
              sum(scores['online'])>sum(scores['aligned']) and any(t is not None for t in changed))
    print(summary,scores,changed,passed)
    worker._write(ROOT/'results.json',dict(rows=rows,scores=scores,summary=summary,comparisons=pairs,
        changed=changed,passed=passed,cpu=cpu+process_time()-begin,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    report()
