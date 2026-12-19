"""CL630. Reissue all controls, check shared inputs and test both contrasts."""
import json
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import drop_components as job, range_cross_score as audit
from .drop_components import ROOT,ROLES,previous,trial,source,learned
from .range_cross_score import grader,check,readings,margin,difference
from .drop_feedback import worker,digest

PAIRS = dict(joint=('half','empty'),joint_shuffled=('shuffle','both'),
             vertical=('half','shuffle'),vertical_empty=('empty','both'),
             updates=('half','static'),stationary=('half','aligned'),
             assisted=('half','assisted'))


def summarize(rows):
    assert len(rows)==4
    totals = {k:sum(r[k]['flights'] for r in rows) for k in ('aligned',*ROLES)}
    comp = {k:difference(rows,*pair) for k,pair in PAIRS.items()}
    for c in comp.values():
        c['passed'] = c['benefit'] and min(c['deltas'])>=-2
    interaction = [a-b for a,b in zip(comp['joint']['deltas'],comp['joint_shuffled']['deltas'])]
    joint = comp['joint']['passed'] and comp['joint_shuffled']['passed']
    vertical = comp['vertical']['passed'] and comp['vertical_empty']['passed']
    motor = comp['stationary']['gains']==4 and totals['half']>=.8*totals['assisted']
    return dict(totals=totals,comparisons=comp,interaction=interaction,joint=joint,vertical=vertical,
                motor=motor,updates=comp['updates']['passed'],advance=motor and comp['updates']['passed'])


def report():
    from . import achieved_drop as base
    sys.setrecursionlimit(6000)
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',previous.ROOT/'results.json',source.FIT,source.split.DATA}
    files.update(Path(m.__file__) for m in (job,audit,previous,trial,trial.start,trial.panel,
        trial.panel.job,trial.panel.job.source,trial.panel.job.source.assisted,learned,source,
        source.split,grader,grader.verify,check,check.audit,grader.study,grader.study.snapshot,
        base,base.response,margin,source.job,grader.study.interface))
    with np.load(source.split.DATA) as data:
        slopes = {k:float(learned.fit(data,k)) for k in ('success','shuffled')}
        factor,_ = base.response.learn(data)
    rows = []
    cpu = 0.
    for i in range(4):
        tag,roll,settings = job.condition(i)
        row,records = {},{}
        ordinary = previous.ROOT/f'ordinary-{i}.json.gz'
        files.add(ordinary)
        original,_ = check.audit.load(ordinary)
        for role in ('aligned',*ROLES):
            path = (previous.ROOT if role=='aligned' else ROOT)/f'{role}-{i}.json.gz'
            files.add(path)
            d,s = check.audit.load(path)
            records[role] = d
            assert (d['role'],d['rig'],d['twist'])==(role,tag,roll)
            assert [d['release'],d['condition']]==json.loads(json.dumps(settings))
            assert all(d[k]==original[k] for k in ('profile_sha256','case','survey','release_index'))
            if role!='aligned':
                cpu += d['cpu']
            players = []
            def capture(k,make,*args):
                step = (trial if k=='aligned' else job).transform(d['survey'],k,make,base,factor)
                if k not in ('aligned','assisted'):
                    p = step.__self__.player
                    assert p.rise is None and not p.bias.history
                    players.append((p,p.model.n))
                return step
            v = grader.diagnostic(d,s,role,capture)
            row[role] = v
            if role=='aligned':
                assert v['motion'] is None
                continue
            check.audit.inputs(records['aligned'],d)
            if role=='half':
                assert original['record']['tape']==d['record']['tape']
                check.audit.inputs(original,d)
            if role!='assisted':
                (p,n), = players
                assert (n==0)==(role in ('empty','both')) and (p.model.n>n)==(role!='static')
                key = 'shuffled' if role in ('shuffle','both') else 'success'
                assert p.slope==p.effect[0,0]==slopes[key] and not p.bias.history
                v.update(initial=n,final=p.model.n,slope=p.slope)
            if v['before_contact']:
                a,b = readings(d),readings(records['aligned'])
                limit = min(len(a),len(b))
                contact = min(v['first_contact_s'],row['aligned']['first_contact_s'])
                v['timing'] = margin.timing(a[:limit],b[:limit],source.job.clock(v['motion']),int(contact*1.e9))
        for k,(left,right) in PAIRS.items():
            a,b = records[left],records[right]
            check.audit.inputs(a,b)
            row[left].setdefault('contrast',{})[k] = grader.verify.contrast(a,b)
        print(i,{k:v['flights'] for k,v in row.items()},flush=True)
        rows.append(row)
    result = summarize(rows)
    print(slopes,result)
    worker._write(ROOT/'results.json',dict(rows=rows,**result,slopes=slopes,cpu=cpu+process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    report()
