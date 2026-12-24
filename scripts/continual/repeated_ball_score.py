"""CL789. Check that stored lessons are optical and the first drop is unmodified."""
from hashlib import sha256
import json
from statistics import median
from time import process_time
from unittest.mock import patch

from . import repeated_ball as study, lift_interval_score as audit

sim=study.sim


def measure(r,ref,old,group):
    last=r['trace'][-1]
    raw,opening,lesson=[last[k] for k in ['initial','opening','lesson']]
    expected=old
    if lesson:
        first=next(t for t in r['trace'] if t['lesson'])
        assert first['effect']['label'] and first['effect']['n']==1
        assert lesson['time']==first['effect']['request']['time'] and lesson['at']==(first['i']+15)/30
        assert lesson['delta']==max(-2/30,min(2/30,lesson['time']-raw['time']))
        expected=lesson['delta']
    assert r['memory']==(expected if r['role']=='carry' else None)
    if raw:
        assert raw['at']==opening['at']
        assert abs(opening['time']-raw['time'])<1e-10 or abs(opening['time']-raw['time']-old)<1e-10
    def error(p):
        if p and len(r['contacts'])>=2:
            return 1000*(p['time']-.5-r['contacts'][1]['time'])
    return dict(audit.metrics(r,ref),offer=r['offer'],group=group,level=r['level'],lesson=lesson,
                applied=raw!=opening,prior=old,raw_ms=error(raw),opening_ms=error(opening))


def load(verify=True,*,panel=study,streams=4):
    groups={k:[] for k in study.ROLES}
    hashes={}
    with patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(study.SCRIPT) as engine, \
            sim.play.engine(sim.SCRIPT) as baseline:
        for group in range(streams):
            for role in study.ROLES:
                memory=None
                path=panel.path(role,group)
                hashes[str(path)]=sha256(path.read_bytes()).hexdigest()
                rows=sim.play.read(path)
                if role=='plain':
                    base=rows
                for r,b,(key,level,j) in zip(rows,base,panel.cases(group),strict=True):
                    assert all(r[k]==v for k,v in key.items()) and r['role']==role
                    assert r['level']==level and r['offer']==j and r['trace'][-1]['i']==59
                    if verify:
                        with patch.object(sim.play.desk,'World',study.law(level)):
                            audit.verify(r,study.exchange(engine,memory))
                            if role=='plain':
                                audit.verify(dict(r,role='gradual'),baseline)
                    if not j:
                        assert r['trace']==b['trace']
                    assert r['trace'][-1]['initial']==b['trace'][-1]['initial']
                    groups[role].append(measure(r,b,memory,group))
                    memory=r['memory']
    return groups,hashes


def summarize(g):
    s=audit.summarize(g)
    errors=[abs(r['opening_ms']) for r in g if r['opening_ms'] is not None]
    return dict(s,eligible=len(errors),mae_ms=median(errors) if errors else None,
                learned=sum(bool(r['lesson']) for r in g),applied=sum(r['applied'] for r in g),
                curve=[sum(r['triple'] for r in g if r['offer']==j) for j in range(9)])


def grade(groups,streams=4):
    def subset(test):
        part={k:[r for r in g if test(r)] for k,g in groups.items()}
        d=audit.paired.contrast(part['carry'],part['plain'])
        d['streams']=[sum(r['triple'] for r,p in zip(d['records'],part['carry'],strict=True)
                          if p['group']==j) for j in range(streams)]
        return dict(scores={k:summarize(g) for k,g in part.items()},effect=d)
    panels=dict(initial=subset(lambda r:r['offer']==0),surprise=subset(lambda r:r['offer'] in (3,6)),
                repeats=subset(lambda r:r['offer']%3!=0),restored=subset(lambda r:r['offer']>=6),
                full=subset(lambda r:True),low=subset(lambda r:r['level']==.70 and r['offer']%3!=0),
                high=subset(lambda r:r['level']==.84 and r['offer']%3!=0))
    repeat=panels['repeats']
    s=repeat['scores']
    e=repeat['effect']
    full=panels['full']
    passed=(s['carry']['mae_ms']<=.8*s['plain']['mae_ms'] and e['triple']>=3 and e['triple_trim']>0
            and sum(v>0 for v in e['streams'])>=2 and e['net']>=0 and full['effect']['triple']>=1
            and all(audit.movement(v['scores']['carry'],v['scores']['plain']) for v in (repeat,full)))
    return dict(**panels,passed=passed)


if __name__=='__main__':
    start=process_time()
    groups,hashes=load()
    d=dict(grade(groups),groups=groups,hashes=hashes)
    for k in ['initial','surprise','repeats','restored','full','low','high']:
        print(k,*[(r['mae_ms'],r['pair'],r['triple'],r['all_active']) for r in d[k]['scores'].values()])
    print('Advance',d['passed'])
    (study.ROOT/'results.json').write_text(json.dumps(d,allow_nan=False,indent=2)+'\n')
    print('CPU',process_time()-start)
