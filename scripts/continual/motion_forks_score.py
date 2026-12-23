"""CL723. Effects are relative to the same offer, including absent or clipped writes."""
from hashlib import sha256
import json
import numpy as np
from .motion_forks import ROOT,play,choose,previous


def median(x):
    return float(np.median(x)) if x else None


def metrics(rows, name):
    def hit(row,j):
        return (row['hits'][j] if len(row['hits'])>j else None)
    def summary(r):
        active = r['active']+[False]*3
        return dict(second=int(active[1]),third=int(active[2]),pair=int(active[1] and active[2]))
    short, change, effect = [],[],[]
    updated,base = [],[]
    for row in rows:
        src = row['results']['base']
        tgt = row['results'][name] or src
        a,b = summary(src),summary(tgt)
        change.append(dict(seed=row['seed'],delta=b['pair']-a['pair'],lost_second=a['second']>b['second']))
        base.append(src)
        updated.append(tgt)
        if hit(src,2) and hit(src,2)['time']-hit(src,1)['time']<.280:
            short.append((hit(tgt,2)['speed'] if hit(tgt,2) else 0.)-hit(src,2)['speed'])
        j = tgt['index']
        if j is not None:
            def velocity(key):
                return np.diff(np.subtract(tgt[key][j:j+13],src[key][j:j+13]))*30000
            effect.append([velocity('encoder'),velocity('face')])
    def center(k):
        return median([r['motion'][k] for r in updated if r['motion'][k] is not None])
    avg = median(short)
    wins = sum(r['delta']==1 for r in change)
    losses = sum(r['delta']==-1 for r in change)
    lost = sum(r['lost_second'] for r in change)
    keep = (wins-losses>=2 and lost<=1) or (bool(short) and avg>.025 and
                                             sum(x>0 for x in short)>=len(short)*2/3)
    return dict(eligible=len(effect),edited=sum(bool(r['edits']) for r in updated),
                counts={k:sum(summary(r)[k] for r in updated) for k in ('second','third','pair')},
                wins=wins,losses=losses,lost_second=lost,
                short_delta_mm_s=[1000*x for x in short],short_median_mm_s=1000*avg,
                improved=sum(x>0 for x in short),keep=keep,
                speed=[median([1000*hit(r,j)['speed'] for r in updated if hit(r,j)]) for j in (1,2)],
                rise=[median([1000*hit(r,j)['rise'] for r in updated if hit(r,j)]) for j in (1,2)],
                radius=[median([1000*hit(r,j)['radius'] for r in updated if hit(r,j)]) for j in (1,2)],
                tilt=[median([float(np.degrees(np.arccos(np.clip(r['normal'][j][2],-1,1))))
                              for r in updated if hit(r,j)]) for j in (1,2)],
                reversals=center('reversals'),jerk_per_speed=center('jerk_per_speed'),
                effect_mm_s=np.mean(effect,axis=0).tolist() if effect else None)


def main():
    paths = [ROOT/f'case-{i}.json.gz' for i in range(4)]
    data = [r for p in paths for r in play.read(p)]
    assert [r['seed'] for r in data]==list(range(72201,72217))
    for r in data:
        old = next(x for x in play.read(previous.ROOT/f"case-{(r['seed']-72201)//4}.json.gz")
                   if x['seed']==r['seed'] and x['role']=='reset')
        assert old['contacts']==r['results']['base']['hits']
        for k,v in r['results'].items():
            if k=='base':
                continue
            index = choose(old['trace'],int(k.removeprefix('lower').removeprefix('lift')))
            assert (v is None)==(index is None)
            if v is not None:
                assert v['index']==index
                for field in ('encoder','face'):
                    assert v[field][:index+1]==r['results']['base'][field][:index+1]
    report = {k:metrics(data,k) for k in data[0]['results']}
    for k,r in report.items():
        print(k,r['edited'],r['counts'],r['wins'],r['losses'],r['lost_second'],
              round(r['short_median_mm_s'],1), r['improved'],r['keep'],
              [round(v,1) for v in r['speed']])
    report['hashes'] = {str(p):sha256(p.read_bytes()).hexdigest() for p in paths}
    (ROOT/'results.json').write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    main()
