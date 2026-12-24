"""CL905. Score complete paired starts, transfer, coverage and movement cost."""
import json
from pathlib import Path
from time import process_time

import numpy as np
from . import visual_prediction_replay as replay, grip_play_score as old, unassisted_score as shots
from .visual_prediction_replay import study, ROOT, ROLES, ANGLES, audit, job


def difference(a,b):
    d=np.subtract(a,b)
    return dict(net=int(d.sum()),trimmed=int(d.sum()-d.max()),longer=int(sum(d>0)),shorter=int(sum(d<0)),
                saved=[i for i,(x,y) in enumerate(zip(a,b,strict=True)) if x>0 and not y],
                lost=[i for i,(x,y) in enumerate(zip(a,b,strict=True)) if not x and y>0])


def batch_check(prior,role,games):
    # Fit the forecast from scratch on the prefix. The current outcome enters
    # only after its own opening decision. The camera correction is not a cue.
    p=prior
    w=np.array(p['coef']) if role in ('online','locked') else np.zeros(3)
    x,y=[],[]
    last=0
    rows=[]
    for i,g in enumerate(games):
        l=g['lesson']
        z=l['features']
        estimated=None
        if z is not None and role!='last':
            key=np.r_[1.,(np.array(z)-p['center'])/p['scale']]
            a=np.reshape(x,(-1,3))
            beta=np.linalg.solve(2*np.eye(3)+a.T@a,2*w+a.T@y)
            estimated=float(key@beta)
            np.testing.assert_allclose(estimated,l['prediction'],atol=1.e-12,rtol=0)
            if role!='locked' and l['label'] is not None:
                x.append(key)
                y.append(l['label'])
        else:
            assert l['prediction'] is None
        move=last if estimated is None else study.learn.action(estimated)
        evidence=[]
        for q in g['requests']:
            r=q['revision']
            assert move==r['action']
            if r['observed'] is not None:
                evidence.append(r['observed'])
                move=study.learn.action(r['observed'])
        assert l['label']==(float(np.median(evidence)) if evidence else None)
        last=move
        choice=g['requests'][0]['revision']['action']
        target=study.learn.action(ANGLES[i//3])
        rows.append(dict(seed=g['points'][0]['card']['id'],game=i,choice=choice,target=target,
                         score=g['returns'],forecast=estimated,visible=len(evidence),impact=l['label'],
                         motion=old.movement(g)))
    return rows


def analyze(rows):
    indices=dict(all=range(24),switch=range(3,24,3),restored=[9,10,11,21,22,23],
                 new=list(range(9)),later=list(range(9,24)),
                 repeat=[i for i in range(24) if i%3])
    panels={}
    for name,ids in indices.items():
        values={k:[r[i]['score'] for i in ids] for k,r in rows.items()}
        panels[name]=dict(totals={k:dict(old.summarize(v),matched=sum(rows[k][i]['choice']==rows[k][i]['target']
                          for i in ids)) for k,v in values.items()},
                          effects={k:difference(values['online'],values[k]) for k in ROLES[:-1]})
    q=panels['all']
    t=q['totals']
    a=t['online']
    checks=dict(impact=a['zeros']<t['last']['zeros'] and a['median']>=t['last']['median']
                and q['effects']['last']['trimmed']>0,
                restored=not panels['restored']['effects']['last']['lost'])
    for k in ('locked','cold'):
        checks[k]=a['zeros']<t[k]['zeros'] and a['returns']>t[k]['returns']
    return panels,checks


def describe(games):
    all_shots=[v for g in games for v in shots.breakdown(g)]
    replies=[v for v in all_shots if v['leg']]
    misses=sum(p['reason']=='opponent_miss' for g in games for p in g['points'])
    assert len(replies)+misses==sum(g['returns'] for g in games)
    ranges={}
    for k in ('x','depth','pace','angle','rise','spin'):
        x=np.array([r['ball'][k] for r in replies])
        if k=='spin':
            x=np.linalg.norm(x,axis=1)
        ranges[k]=[float(x.min()),float(x.max())]
    actual=[]
    for g in games:
        totals=np.zeros(4)
        for p in g['points']:
            q=np.asarray([obs[2] for obs in p['obs']])
            d=np.diff(q,axis=0)
            totals+=[len(d),abs(d).sum(),abs(np.diff(d,axis=0)).sum(),
                     ((d[1:]*d[:-1]<0)&(np.minimum(abs(d[1:]),abs(d[:-1]))>.001)).sum()]
        actual.append(totals[1:]*60/totals[0])
    return dict(replies=len(replies),misses=misses,ranges=ranges,
        alternatives=sum(s['choice']!=0 for s in replies),
        motion_per_sec=np.mean(actual,axis=0).tolist(),
        opening_motion=np.mean([old.movement(g) for g in games],axis=0).tolist(),
        changes={k:sum(r['change'][k] for r in replies) for k in (*shots.audit.SCALES,'spin','multi','repeated')})


def report():
    start=process_time()
    files={Path(m.__file__) for m in (study,replay,old,shots,shots.audit)}|{Path(__file__)}
    allocation=audit.load(study.DECK,files)
    files.add(ROOT/'sources.json.gz')
    sources=job.worker._read(ROOT/'sources.json.gz')
    assert all(audit.digest(k)==v for k,v in sources.items())
    training=audit.load(study.PRIOR,files)
    assert study.learn.practice(files)==training['fitted']
    cpu=training['cpu']
    records={}
    for j in range(4):
        data=audit.load(ROOT/f'replay-{j}.json', files)
        cpu+=data['cpu']
        for r in data['records']:
            records[r['index']]=r
    assert sorted(records)==list(range(24))
    rows,stats,games={},{},{}
    steps=unique=0
    for k,role in enumerate(ROLES):
        games[k]=[]
        for b in range(len(ANGLES)):
            d=audit.load(study.path(k,b),files)
            cpu+=d['cpu']
            for g in d['games']:
                i=len(games[k])
                record=records[i]
                j=record['roles'][k]
                proof=record['proofs'][str(j)]
                assert j<=k and g['points'][0]['card']==allocation['deck']['assessment'][i]
                if j!=k:
                    assert replay.same_physics(games[j][i],g)
                assert g['returns']==proof[-1]['count']['closing']==len(g['requests'])-1
                assert g['points'][-1]['reason']=='arm_fault'
                for p,v in zip(g['points'],proof,strict=True):
                    assert p['closing_count']==v['count']['closing']
                    steps+=v['steps']
                    if j==k:
                        unique+=v['steps']
                games[k].append(g)
        rows[role]=batch_check(training['fitted'],role,games[k])
        stats[role]=describe(games[k])
        assert stats[role]['replies']==sum(record['proofs'][str(record['roles'][k])][p]['stats']['answered']
            for i,record in records.items() for p in range(len(games[k][i]['points'])))
    panels,checks=analyze(rows)
    print(panels['all'],checks,steps,unique)
    out=dict(rows=rows,stats=stats,panels=panels,checks=checks,steps=steps,unique=unique,
             trajectories=sum(len(r['proofs']) for r in records.values()),cpu=cpu+process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):audit.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False)+'\n')


if __name__=='__main__':
    report()
