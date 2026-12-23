"""CL729. Replay every branch including camera and encoder consequences of the disturbance."""
from hashlib import sha256
import json
from statistics import median
from . import recorded_motion as study, exposure_score as base
from .preview_split_score import value


def verify(row,ref):
    a,b = row['trace'],ref['trace']
    t = a[-1]['onset']
    assert t==b[-1]['onset']
    for j,(x,y) in enumerate(zip(a,b,strict=True)):
        if t is None or j<=t:
            assert x==y
    if not row['sign'] or t is None:
        assert row==dict(ref,sign=row['sign'])
    def difference(k):
        return next((x['i']/30 for x,y in zip(a,b,strict=True) if x[k]!=y[k]),None)
    onset = (t-15)/30 if t is not None else None
    if onset is not None:
        def completed(r):
            return [{k:v for k,v in h.items() if k!='rise'} for h in r['contacts'] if h['time']<=onset]
        assert completed(row)==completed(ref)
    return dict(base.evaluate(row),sign=row['sign'],onset=onset,
                first_diff={k:difference(k) for k in ('measured','obs','issued')})


def contrast(rows,ref):
    delta = []
    for a,b in zip(rows,ref,strict=True):
        assert a['seed']==b['seed'] and a['flex']==b['flex'] and a['role']==b['role']
        def pair(r):
            return int(r['active'][1:3]==[True,True])
        time = b['contacts'][2][-1] if len(b['contacts'])>=3 else None
        delta.append(dict(seed=a['seed'],flex=a['flex'],pair=pair(a)-pair(b),speed=value(a)-value(b),
                          before=time is not None and a['onset'] is not None and a['onset']<time,
                          third=time,**a['first_diff']))
    absolute = median(abs(v['speed']) for v in delta)
    changed = [v for v in delta if v['pair']]
    return dict(wins=sum(v['pair']>0 for v in delta),losses=sum(v['pair']<0 for v in delta),
                distinct=sorted(set(v['seed'] for v in changed)),median_abs=absolute,
                before=sum(v['before'] for v in delta),revised=sum(v['issued'] is not None for v in delta),
                response=sum(v['measured'] is not None and v['third'] is not None and
                             v['measured']<v['third'] for v in delta),
                sensitive=len(changed)>=2 or absolute>25,delta=delta)


def main():
    records,hashes = [],{}
    with study.play.engine('recorded_motion') as engine:
        for i in range(4):
            p = study.ROOT/f'part-{i}.json.gz'
            hashes[str(p)] = sha256(p.read_bytes()).hexdigest()
            data = study.play.read(p)
            assert [(r['seed'],r['flex'],r['role'],r['sign']) for r in data]==[
                (72901+n,f,k,s) for n in range(i,8,4) for f in (False,True)
                for k in study.ROLES for s in study.SIGNS]
            for row in data:
                assert row['mode']==('moved' if i%2 else 'fast')
                base.check(row,study.exchange(engine,row['sign']),authorization='verified')
                if not row['sign']:
                    ref = row
                records.append(verify(row,ref))
    scores,effects = {},{}
    for role in study.ROLES:
        for body,flex in [('rigid',False),('flex',True),('both',None)]:
            key = role+'_'+body
            scores[key],effects[key] = {},{}
            for sign in study.SIGNS:
                rows = [r for r in records if r['sign']==sign and r['role']==role and
                        (flex is None or r['flex']==flex)]
                times = [r['onset'] for r in rows if r['onset'] is not None]
                s = dict(base.summarize(rows),triggered=len(times),median_onset=median(times) if times else None,
                         absent=sum(len(r['contacts'])<3 for r in rows),third_speed=median(value(r) for r in rows))
                scores[key][sign] = s
                if sign==0:
                    original=rows
                else:
                    effects[key][sign] = contrast(rows,original)
                print(key,sign,s['pair'],s['active'][1:3],s['all_active'],s['near_end'],round(s['third_speed'],1),
                      {k:v for k,v in effects[key].get(sign,{}).items() if k!='delta'})
    out = dict(scores=scores,effects=effects,records=records,hashes=hashes)
    (study.ROOT/'results.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    main()
