"""CL767. Within-release factorial contrasts and exact two-second audit."""
from hashlib import sha256
import json
from statistics import median
from time import process_time
from unittest.mock import patch
from . import sensor_switch as study, rebound_switch_score as prior
from .exposure_score import active

FACTORS=dict(age=study.AGES,shutter=study.SHUTTERS,level=study.LEVELS)
audit=prior.audit


def lead(a,b,key):
    for x,y in zip(a['trace'],b['trace'],strict=True):
        if x[key]!=y[key]:
            t=x['i']/30
            assert t>a['contacts'][1]['time']
            return [1000*(r['contacts'][2]['time']-t) if len(r['contacts'])>2 else None for r in (a,b)]
    return [None,None]


def delta(a,b):
    def outcome(r):
        ok=list(map(active,r['contacts']))
        return dict(second=ok[1],pair=ok[1:3]==[True]*2,triple=ok[1:4]==[True]*3,total=sum(ok))
    x,y=map(outcome,(a,b))
    return dict(seed=a['seed'],flex=a['flex'],initial=a['initial'],
                before=[a[k] for k in FACTORS],after=[b[k] for k in FACTORS],
                obs=lead(a,b,'obs'),write=lead(a,b,'issued'),movement=lead(a,b,'measured'),
                **{k:y[k]-v for k,v in x.items()})


def summarize(d):
    result=dict(n=len(d),total=sum(x['total'] for x in d))
    for k in ('second','pair','triple'):
        gains=[x['seed'] for x in d if x[k]>0]
        losses=[x['seed'] for x in d if x[k]<0]
        result[k]=dict(net=len(gains)-len(losses),gains=gains,losses=losses,
                       seeds=len(set(gains+losses)),changed=len(gains+losses))
    for k in ('obs','write','movement'):
        values=[min(x[k]) for x in d if None not in x[k]]
        result[k]=dict(n=len(values),before=sum(v>0 for v in values),ms=median(values) if values else None)
    result['pursue']=any(result[k]['changed']>=4 and result[k]['seeds']>=3 for k in ('pair','triple'))
    return result


def compare(records):
    pairs={f:[] for f in FACTORS}
    for factor,(low,high) in FACTORS.items():
        def key(r):
            return (r['seed'],*(r[k] for k in FACTORS if k!=factor))
        a,b=({key(r):r for r in records if r[factor]==v} for v in (low,high))
        assert len(a)==len(b)==32 and a.keys()==b.keys()
        pairs[factor]=[delta(a[k],b[k]) for k in a]
    return {k:summarize(g) for k,g in pairs.items()},pairs


def score(rows):
    metrics=[]
    for r in rows:
        m=audit.metrics(r,r)
        del m['difference']
        metrics.append(dict(m,initial=r['initial'],**{k:r[k] for k in FACTORS}))
    scores={k:{str(v):audit.summarize([r for r in metrics if r[k]==v]) for v in values}
            for k,values in FACTORS.items()}
    contrasts,pairs=compare(rows)
    return dict(metrics=metrics,scores=scores,contrasts=contrasts,pairs=pairs)


def read():
    rows=[]
    hashes={}
    with patch.object(study.motor.long_offer,'LAST',study.LAST),study.play.engine(study.SCRIPT) as engine:
        for part in range(4):
            path=study.ROOT/f'part-{part}.json.gz'
            hashes[str(path)]=sha256(path.read_bytes()).hexdigest()
            first={}
            for (key,params),r in zip(study.plans(part),study.play.read(path),strict=True):
                assert all(r[k]==v for k,v in {**key,**params}.items()) and r['role']=='gradual'
                with patch.object(study.play.desk,'World',study.change.law(r['level'])):
                    audit.verify(r,engine)
                prior.common(first.setdefault(r['seed'],r),r)
                rows.append(r)
    return rows,hashes


if __name__=='__main__':
    start=process_time()
    rows,hashes=read()
    data=dict(score(rows),hashes=hashes)
    (study.ROOT/'results.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(data['contrasts'])
    for f,levels in data['scores'].items():
        for k,g in levels.items():
            print(f,k,g['active'],g['pair'],g['triple'],g['all_active'],g['ends'])
    print('CPU',process_time()-start)
