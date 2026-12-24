"""CL851. Reissue the public packets and contrast actual motions under matched clocks."""
import json
from pathlib import Path
import subprocess
from time import process_time
from unittest.mock import patch
from . import response_controls as study

old=study.previous
run,full,hold=old.run,old.full,old.hold
sim,prior=study.sim,study.study.prior
ROOT=study.ROOT
ROLES=study.BASE+study.EXTRA


def match(a,b):
    assert a['seed']==b['seed'] and a['prefix']==b['prefix']
    for t,u in zip(a['trace'],b['trace']):
        assert t['obs']==u['obs'] and t['measured']==u['measured']
        if t['issued']!=u['issued']:
            return t['i']
    return None


def assess(row,args,engine,actuator,g):
    last=row['trace'][-1]['i']
    with patch.object(sim.motor.long_offer,'LAST',last):
        view,info=prior.verify(row,*args,engine)
    if row['level'] is None:
        return dict(seed=row['seed'],allowed=any(t['started'] for t in view['trace']),
                    wrote=any(any(t['issued']) for t in view['trace']),**info),None
    assert row['end'] is not None
    m=full.measure(view,info,g)
    # Movement only, identical window as CL845. Contact scores always
    # use the complete history including the final apex.
    cutoff=dict(view,trace=view['trace'][:75])
    early=prior.audit.panel_score.audit.base.base.evaluate(cutoff)
    m['movement']={k:early[k] for k in ('actual','target')}
    return m,hold.audit(row,actuator)


def collect():
    run.check_source()
    source=json.loads(study.SOURCE.read_text())
    prior_path=ROOT/'donor.json'
    template=json.loads(prior_path.read_text())
    assert template==study.donor()
    groups={k:[] for k in ROLES}
    waits={k:[] for k in ROLES}
    holds=[]
    hashes={str(p):run.base.digest(p) for p in (study.SOURCE,prior_path,study.study.CAL)}
    with subprocess.Popen(['node',str(hold.SCRIPT)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                          text=True) as actuator:
        for g in study.study.SETTINGS:
            path=study.path(g)
            hashes[str(path)]=run.base.digest(path)
            batch=list(study.jobs(g,ROLES))
            orig=iter([t for t,args,d in run.cases(g) if t['role'] in study.BASE])
            incoming=iter(sim.play.read(path))
            with study.study.view(g),study.study.control.calibrated_engine(study.SCRIPT,(d for _,_,d in batch)) as engine:
                for _,args,d in batch:
                    role=args[4]
                    if role in study.BASE:
                        row=next(orig)
                        if row['level'] is not None:
                            row,_=old.append(row,hashes)
                    else:
                        row=next(incoming)
                    if role=='carry':
                        baseline=row
                    change=match(row,baseline)
                    metric,record=assess(row,args,study.bind(engine,role,template['taps']),actuator,g)
                    if record is None:
                        waits[role].append(metric)
                        continue
                    if role in study.BASE:
                        before=source['groups'][role][len(groups[role])]
                        assert all(before[k]==v for k,v in metric.items() if k not in ('threshold_from_target','movement'))
                    groups[role].append(dict(metric,diff=change))
                    holds.append(record)
            assert next(incoming,None) is None and next(orig,None) is None
    assert actuator.returncode==0
    return dict(groups=groups,waits=waits,holds=holds,hashes=hashes)


def paired_holds(holds,roles):
    rows={k:{r['seed']:r for r in holds if r['role']==k and r['status']=='hold'} for k in roles}
    common=sorted(set.intersection(*(set(v) for v in rows.values())))
    result=dict(common=common,extended={k:sum(v[s]['extension']>0 for s in common) for k,v in rows.items()})
    for source in ('assigned','quiet'):
        def pick(r):
            v=hold.ASSIGNED[r['sign']] if source=='assigned' else 'quiet'
            return r['motion'][v]['full']
        data={k:{s:pick(v[s]) for s in common} for k,v in rows.items()}
        result[source]={k:hold.describe(v) for k,v in data.items()}
    return result


def grade(groups,waits,holds,target='carry'):
    scores={k:full.summary(v) for k,v in groups.items()}
    motion={k:prior.audit.panel_score.summary([dict(r,**r['movement']) for r in v]) for k,v in groups.items()}
    common=full.strongest([r for rows in groups.values() for r in rows])
    settle=paired_holds(holds,groups)
    effects,tests={},{}
    for ref in groups:
        if ref==target:
            continue
        e=effects[ref]=full.compare(groups[target],groups[ref],common)
        for field in full.FIELDS:
            a=e[field]
            a['by_group']=[sum(t[field] for t in e['records'] if t['group']==g)
                           for g in sorted({r['group'] for r in groups[ref]})]
            a['drop_best_group']=a['net']-max(a['by_group'])
        inc=[e[k]['net'] for k in ('pair','triple')]
        r,s=(settle['assigned'][k] for k in (target,ref))
        gates=all(a['gate']==b['gate'] for a,b in zip(groups[target],groups[ref],strict=True))
        assert gates
        tests[ref]=dict(early=min(inc)>=0 and max(inc)>0 and max(len(e[k]['losses']) for k in ('pair','triple'))<=1,
                        total=min(e['active']['drop_best'],e['active']['drop_best_group'])>0,
                        band=e['band']['net']>=0,permission=gates and not motion[target]['early'] and
                        not any(w['allowed'] or w['wrote'] for w in waits[target]),
                        moving=prior.audit.audit.movement(motion[target],motion[ref]),
                        settling=bool(settle['common']) and r['excursion']['median']<=s['excursion']['median']
                        and sum(r['turns'])<=sum(s['turns']))
    return dict(scores=scores,motion=motion,omitted=common,effects=effects,tests=tests,settle=settle,
                specific=all(all(v[k] for k in ('early','total','band','permission')) for v in tests.values()),
                improved=all(all(v.values()) for v in tests.values()))


if __name__=='__main__':
    start=process_time()
    raw=collect()
    d=dict(grade(raw['groups'],raw['waits'],raw['holds']),**raw)
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False,separators=(',',':'))+'\n')
    print(d['tests'],'CPU',process_time()-start)
