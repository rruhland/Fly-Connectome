"""CL790. Recompute control semantics explicitly and compare untouched histories."""
from hashlib import sha256
from math import sqrt, isclose
from pathlib import Path
import json
from time import process_time
from unittest.mock import patch
from . import ball_controls as study, repeated_ball_score as primary

prev,sim=study.previous,study.sim
audit=primary.audit
GRAVITY=-json.loads(Path("artifacts/cl666_motion_frame/results.json").read_text())["symmetric"][0][3]


def correction(r,initial):
    raw=r['trace'][-1]['initial']
    note=r['trace'][-1]['lesson']
    role=r['role']
    old=initial['value'] if initial else None
    opening=r['trace'][-1]['opening']
    if raw:
        adjust=(old or 0)*(-1 if role=='reverse' else 1)
        time=raw['time']+adjust
        rise=raw['rise']+adjust*GRAVITY/2
        if not adjust or not raw['at']<time<raw['at']+14/30 or rise<=.25:
            assert raw==opening
        else:
            assert opening['time']==(raw['time'] if role=='demand' else time)
            slope=next(t['effect']['slope'] for t in r['trace'] if t['initial'])
            frame=(sqrt(2*GRAVITY*.16)-rise)/2
            effort=max(-.45,min(.45,frame+slope*(-rise-frame)))
            assert opening['rise']==(raw['rise'] if role=='time' else rise)
            assert isclose(opening['effort'],raw['effort'] if role=='time' else effort,abs_tol=1.e-12)
    if note:
        first=next(t for t in r['trace'] if t['lesson'])
        assert first['effect']['n']==1 and first['effect']['label']
        assert note['time']==first['effect']['request']['time']
        assert note['delta']==max(-2/30,min(2/30,note['time']-raw['time']))
    if role=='snapshot' and r['offer']>=2:
        assert r['memory']==initial
    else:
        assert r['memory']==dict(n=r['offer']+1,value=note['delta'] if note else old)
    return dict(prior=old,applied=raw!=opening,lesson=note,opening_ms=1000*(opening['time']-.5-r['contacts'][1]['time'])
                if opening and len(r['contacts'])>=2 else None)


def load(verify=True):
    baseline=json.loads((prev.ROOT/'results.json').read_text())
    groups=baseline['groups']
    hashes={}
    with patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(study.SCRIPT) as engine:
        for group in range(4):
            original=[]
            for mode in prev.ROLES:
                p=prev.path(mode,group)
                assert baseline['hashes'][str(p)]==sha256(p.read_bytes()).hexdigest()
                original.append(sim.play.read(p))
            for role in study.ROLES:
                memory=None
                path=study.path(role,group)
                hashes[str(path)]=sha256(path.read_bytes()).hexdigest()
                rows=sim.play.read(path)
                for r,b,a,(key,level,j) in zip(rows,*original,prev.cases(group),strict=True):
                    assert all(r[k]==v for k,v in key.items()) and r['role']==role
                    assert r['level']==level and r['offer']==j and r['trace'][-1]['i']==59
                    if verify:
                        with patch.object(sim.play.desk,'World',prev.law(level)):
                            audit.verify(r,prev.exchange(engine,memory))
                            assert r['memory']==engine('save',None)
                    if j==0 or role=='snapshot' and j==1:
                        assert r['trace']==a['trace']
                    assert r['trace'][-1]['initial']==b['trace'][-1]['initial']
                    m=dict(audit.metrics(r,b),group=group,level=level,offer=j,**correction(r,memory))
                    groups.setdefault(role,[]).append(m)
                    memory=r['memory']
    return groups,hashes


def grade(groups):
    def subset(f):
        part={k:[r for r in g if f(r)] for k,g in groups.items()}
        effects={}
        for k,g in part.items():
            if k=='carry':
                continue
            d=audit.paired.contrast(part['carry'],g)
            d['streams']=[sum(r['triple'] for r,p in zip(d['records'],g,strict=True)
                              if p['group']==i) for i in range(4)]
            effects[k]=d
        return dict(scores={k:primary.summarize(g) for k,g in part.items()},effects=effects)
    repeat=subset(lambda r:r['offer']%3!=0)
    middle=subset(lambda r:3<=r['offer']<6)
    surprise=subset(lambda r:r['offer'] in (3,6))
    full=subset(lambda r:True)
    d=repeat['effects']
    passed=(min(d[k]['triple_trim'] for k in ('snapshot','reverse'))>0 and
            sum(x>0 for x in d['reverse']['streams'])>=2)
    return dict(passed=passed,repeats=repeat,surprise=surprise,middle=middle,full=full)


if __name__=='__main__':
    start=process_time()
    groups,hashes=load()
    d=dict(grade(groups),groups=groups,hashes=hashes)
    for k,s in d['repeats']['scores'].items():
        print(k,s['mae_ms'],s['pair'],s['triple'],s['all_active'])
    print('Passed',d['passed'],'CPU',process_time()-start)
    (study.ROOT/'results.json').write_text(json.dumps(d,allow_nan=False,indent=2)+'\n')
