"""CL762. Shared incoming state and exposure checks at second contact."""
from hashlib import sha256
import json
from statistics import median
from unittest.mock import patch

from . import rebound_switch as study,lift_interval_score as audit

old=study.study


def common(a,b):
    assert all(a[k]==b[k] for k in ('seed','flex','mode','sign','swap','role'))
    left,right=a['contacts'],b['contacts']
    assert left[0]==right[0] and left[0]['speed']<=.05
    for k in ('time','speed','radius','z'):
        assert left[1][k]==right[1][k]
    t=left[1]['time']
    assert all(x==y for x,y in zip(a['trace'],b['trace'],strict=True) if x['i']/30<=t)
    def before(r):
        return [m for m in r['detections'] if m['gate']['read']<=t]
    assert before(a)==before(b)
    return t


def detail(low,high):
    t=common(low,high)
    def diff(key):
        return next((1000*(x['i']/30-t) for x,y in zip(low['trace'],high['trace']) if x[key]!=y[key]),None)
    def lead(r):
        return 1000*(r['contacts'][2]['time']-t) if len(r['contacts'])>=3 else None
    return dict(seed=low['seed'],flex=low['flex'],time=t,obs_ms=diff('obs'),write_ms=diff('issued'),
                movement_ms=diff('measured'),low_ms=lead(low),high_ms=lead(high),
                low_out=low['contacts'][1]['outgoing'][2],high_out=high['contacts'][1]['outgoing'][2])


def main():
    roots=json.loads((old.ROOT/'results.json').read_text())['hashes']
    cases={}
    records={str(level):[] for level in study.LEVELS}
    changes=[]
    hashes={}
    with patch.object(audit.motor.long_offer,'LAST',old.LAST),study.play.engine(old.SCRIPT) as engine:
        for i in range(4):
            p=old.ROOT/f'part-{i}.json.gz'
            assert roots[str(p)]==sha256(p.read_bytes()).hexdigest()
            for r in study.play.read(p):
                if r['role']=='gradual':
                    cases[r['seed'],r['flex']]=r
            p=study.ROOT/f'part-{i}.json.gz'
            hashes[str(p)]=sha256(p.read_bytes()).hexdigest()
            for r,(key,value) in zip(study.play.read(p),study.cases(i),strict=True):
                assert r['level']==value and all(r[k]==v for k,v in key.items())
                with patch.object(study.play.desk,'World',study.law(value)):
                    audit.verify(r,engine)
                common(r,cases[r['seed'],r['flex']])
                if value==study.LEVELS[0]:
                    low=r
                else:
                    changes.append(detail(low,r))
                record=audit.metrics(r,r)
                del record['difference']  # The external intervention changes observations first.
                records[str(value)].append(record)
    scores={k:audit.summarize(g) for k,g in records.items()}
    effect=audit.paired.contrast(records['0.84'],records['0.7'])
    wins={r['seed'] for r in effect['records'] if r['triple']>0}
    energy=(effect['triple']>=4 and len(wins)>=3 and 0<effect['triple_flex']<effect['triple'])
    print('Prioritize energy',energy)
    print({k:v for k,v in effect.items() if k!='records'})
    for k,s in scores.items():
        print(k,s['active'],s['pair'],s['triple'],s['immediate'],s['all_active'],s['target_hits'],
              s['ends'],s['terminal_ready'],s['speed23'],s['at_least'])
    print({k:median(r[k] for r in changes if r[k] is not None)
           for k in ['obs_ms','write_ms','movement_ms','low_ms','high_ms','low_out','high_out']})
    result=dict(energy=energy,scores=scores,records=records,effect=effect,changes=changes,hashes=hashes)
    (study.ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
