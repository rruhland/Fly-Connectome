"""CL671. Compare the unassisted arm with optical and joint ablations."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import json
import numpy as np
from . import earth_transfer as job,motion_innovation_score as baseline
from .earth_transfer import ROOT,ROLES,warm,worker,digest,prior
from .motion_innovation_score import audit,proof,base


def summarize(rows):
    scores = {k:[r[k]['flights'] for r in rows] for k in ROLES}
    totals = {k:sum(x) for k,x in scores.items()}
    changes = {}
    for k in ROLES:
        d = np.subtract(scores['online'],scores[k])
        blocks = [int(sum(d[i] for i in range(4) if job.omitted(i)==flag)) for flag in (False,True)]
        changes[k] = dict(delta=d.tolist(),schedules=blocks,without_best=int(d.sum()-d.max()))
    movement = all(r['online']['early']['early_stereo'] and r['online'].get('timing',{}).get('detected')
                   for r in rows)
    utility = (movement and min(changes['aligned']['delta'])>0 and totals['online']>=.8*totals['assisted']
               and changes['empty']['without_best']>0)
    improved = all(min(changes[k]['schedules'])>0 and changes[k]['without_best']>0 for k in ('static','frozen'))
    return dict(scores=scores,totals=totals,changes=changes,early=movement,utility=utility,improved=improved)


def report():
    sys.setrecursionlimit(6000)
    begin = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(job.__file__),prior.DATA}
    files.update(Path(m.__file__) for m in (proof,proof.proof,baseline,audit.margin,audit.clock,base,
                                           base.response,prior,job.stream))
    bank = warm.warm(files)
    with np.load(audit.source.split.DATA) as data:
        factor,_ = base.response.learn(data)
    rows,cpu = [],0.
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
                if role in ('aligned','assisted'):
                    path = ROOT/f'{role}-{i}.json.gz'
                    files.add(path)
                    d,s = audit.check.audit.load(path)
                    def other(k,make,*_):
                        return job.build(bank,d['survey'],k,make,base,factor)
                    v = audit.grader.diagnostic(d,s,role,other)
                    assert (v['motion'] is None)==(role=='aligned')
                else:
                    _,v,d = audit.replay(i,role,bank,files)
                    flight = players[0].flight.center.flight
                    v['trace'] = flight.trace
                    if role in ('frozen','static'):
                        assert all(x[2]==0 for x in flight.trace)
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
            v['early'] = audit.clock.early(d['record'],v['motion'])
            if v['before_contact']:
                a,b = audit.readings(d),audit.readings(aligned)
                n = min(len(a),len(b))
                end = min(v['first_contact_s'],row['aligned']['first_contact_s'])
                v['timing'] = audit.margin.timing(a[:n],b[:n],audit.source.job.clock(v['motion']),int(end*1.e9))
            impact = next(e for e in d['record']['tape']['events'] if e['kind']=='contact')
            v['first_speed'] = float(np.linalg.norm(impact['incoming']))
            if role in ('online','static'):
                v['errors'],trace = baseline.forecasts(d['record'],prior.weights(),v['stop'])
                if role=='online':
                    np.testing.assert_array_equal(trace,v['trace'])
        rows.append(row)
        print(i,[(v['flights'],v['motion'],v['stop']) for v in row.values()],flush=True)
    result = summarize(rows)
    print(result)
    worker._write(ROOT/'results.json',dict(rows=rows,**result,cpu=cpu+process_time()-begin,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    report()
