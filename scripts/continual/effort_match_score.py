"""CL631. Check requested speed, actual motion and first-drop performance."""
from pathlib import Path
import json
import sys
from time import process_time
import numpy as np
from . import effort_match as job, drop_components_score as audit, drop_components_timing as clock
from .effort_match import ROOT,ROLES,FIT,source,worker,digest
from .drop_components_score import check,grader,readings,margin,difference


def summarize(rows):
    assert len(rows)==4
    totals = {k:sum(r[k]['flights'] for r in rows) for k in ROLES}
    pairs = {k:difference(rows,'half',k) for k in ROLES if k!='half'}
    for c in pairs.values():
        c['heights'] = [sum(c['deltas'][i::2]) for i in range(2)]
        c['passed'] = c['benefit'] and min(c['heights'])>0 and min(c['deltas'])>=-2
    return dict(totals=totals,pairs=pairs,passed=all(pairs[k]['passed'] for k in ROLES[2:]))


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def report():
    from . import achieved_drop as base
    sys.setrecursionlimit(6000)
    begin = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',FIT,source.FIT,source.split.DATA}
    files.update(Path(m.__file__) for m in (job,audit,clock,clock.first_stereo,job.trial,job.start,
        job.prior,source,source.split,grader,grader.verify,check,check.audit,grader.study,
        grader.study.snapshot,base,base.response,margin,source.job,grader.study.interface))
    fit = worker._read(FIT)
    assert all(digest(k)==v for k,v in fit['pins'].items())
    with np.load(source.split.DATA) as data:
        factor,_ = base.response.learn(data)
        slope = job.prior.learned.fit(data,'success')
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
            if role=='aligned':
                assert v['motion'] is None
                continue
            aligned = records['aligned']
            assert all(d[k]==aligned[k] for k in ('profile_sha256','case','survey','release_index'))
            check.audit.inputs(aligned,d)
            check.audit.inputs(records['half'],d)
            (p,n), = players
            assert p.rise is None and not p.bias.history and p.slope==slope and p.model.n>n>0
            r = d['record']
            ticks,x,y = np.array(p.drive_log).T
            np.testing.assert_array_equal(y,[job.speed(role,a,x[0],fit) for a in x])
            if role=='half':
                first = x[0]
            assert first==x[0]
            if role=='first':
                u = records['half']['record']['tape']['actions']
                assert u[v['motion']]==r['tape']['actions'][v['motion']]
            action = np.array(r['tape']['actions'])[2::2,:5]
            count = action*p.stride/(2*np.pi/4096)
            np.testing.assert_allclose(count,np.rint(count),atol=1.e-9)
            assert abs(count).max()<=8+1.e-9
            v.update(early=clock.early(r,v['motion']),reads=len(x),first_speed=first,
                     drive_rms=rms(slope*y),incoming_rms=rms(x),joint_counts_rms=rms(count),
                     vs_main=grader.verify.contrast(d,records['half']))
            if v['before_contact']:
                a,b = readings(d),readings(aligned)
                limit = min(len(a),len(b))
                contact = min(v['first_contact_s'],row['aligned']['first_contact_s'])
                v['timing'] = margin.timing(a[:limit],b[:limit],source.job.clock(v['motion']),int(contact*1.e9))
        print(i,{k:v['flights'] for k,v in row.items()},flush=True)
        rows.append(row)
    result = summarize(rows)
    print(result)
    worker._write(ROOT/'results.json',dict(rows=rows,**result,cpu=cpu+process_time()-begin,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    report()
