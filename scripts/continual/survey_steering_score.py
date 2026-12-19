"""CL638. Audit separate steering and compensation across crossed drift and roll."""
from pathlib import Path
import json
from time import process_time
import sys
import numpy as np
from . import survey_steering as job, steering_left, effort_match_score as audits
from .survey_steering import ROOT,ROLES,worker,digest,learned
from .effort_match_score import check,grader,margin,difference,clock,source,readings,rms


def summarize(rows):
    assert len(rows)==4
    totals = {k:sum(r[k]['flights'] for r in rows) for k in ROLES}
    contrasts = {k:difference(rows,'intact',k) for k in ('survey','reverse','simple','aligned')}
    for c in contrasts.values():
        c['rolls'] = c.pop('rigs')
    paired = all(r[k]['early']['early_stereo'] for r in rows for k in ROLES[1:])
    return dict(totals=totals,contrasts=contrasts,paired=paired,
                passed=paired and all(contrasts[k]['benefit'] for k in ('survey','reverse')))


def report():
    from . import achieved_drop as base
    sys.setrecursionlimit(6000)
    begin = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',job.survey.SCREEN,source.FIT,source.split.DATA}
    files.update(Path(m.__file__) for m in (job,steering_left,audits,clock,clock.first_stereo,
        job.trial,job.start,job.prior,source,source.split,grader,grader.verify,check,check.audit,
        grader.study,grader.study.snapshot,base,base.response,margin,source.job,grader.study.interface,
        learned,learned.prior,source.reflex))
    with np.load(source.split.DATA) as data:
        factor,_ = base.response.learn(data)
        slope = learned.fit(data,'success')
        steer = source.reflex.fit(data,'wins')[1,0]
    rows,cpu = [],0.
    for i in range(4):
        tag,roll,settings = job.condition(i)
        row,records = {},{}
        for role in ROLES:
            path = ROOT/f'{role}-{i}.json.gz'
            files.add(path)
            d,s = check.audit.load(path)
            records[role] = d
            assert (d['role'],d['rig'],d['twist'])==(role,tag,roll)
            assert [d['release'],d['condition']]==json.loads(json.dumps(settings))
            cpu += d['cpu']
            players = []
            def capture(k,make,*args):
                step = job.transform(d['survey'],k,make,base,factor)
                if k!='aligned':
                    p = step.__self__.player
                    players.append((p,p.model.n))
                return step
            v = grader.diagnostic(d,s,role,capture)
            row[role] = v
            r = d['record']
            apex = next(e for e in r['tape']['events'] if e['kind']=='bounce')
            v['apex_drift'] = float(np.linalg.norm(apex['velocity'][:2]))
            if role=='aligned':
                assert v['motion'] is None
                continue
            aligned = records['aligned']
            assert all(d[k]==aligned[k] for k in ('profile_sha256','case','survey','release_index'))
            check.audit.inputs(aligned,d)
            check.audit.inputs(records['intact'],d)
            (p,n), = players
            assert p.rise is None and not p.bias.history and p.slope==slope and p.model.n==n>0
            assert p.effect[1,0]==steer and not p.learn
            ticks,x,y = np.array(p.drive_log).T
            assert np.all(y==x[0])
            if role=='intact':
                first = x[0]
            np.testing.assert_allclose(first,x[0],rtol=0.,atol=1.e-12)
            count = np.array(r['tape']['actions'])[2::2,:5]*p.stride/(2*np.pi/4096)
            np.testing.assert_allclose(count,np.rint(count),atol=1.e-9)
            assert abs(count).max()<=8+1.e-9
            v.update(early=clock.early(r,v['motion']),reads=len(x),first_speed=x[0],
                     joint_counts_rms=rms(count),vs_main=grader.verify.contrast(d,records['intact']))
            if v['before_contact']:
                a,b = readings(d),readings(aligned)
                limit = min(len(a),len(b))
                contact = min(v['first_contact_s'],row['aligned']['first_contact_s'])
                v['timing'] = margin.timing(a[:limit],b[:limit],source.job.clock(v['motion']),int(contact*1.e9))
        print(i,{k:v['flights'] for k,v in row.items()},flush=True)
        rows.append(row)
    result = summarize(rows)
    print(steer,result)
    worker._write(ROOT/'results.json',dict(rows=rows,steer=steer,**result,cpu=cpu+process_time()-begin,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    report()
