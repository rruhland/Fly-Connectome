"""Score lateral recovery, displacement and usable contacts on every offer."""
from hashlib import sha256
import json
from statistics import mean
import math
from . import pitch_bias as study, exposure_score as base, rebound_preview_score as prev
from .motion_forks_score import median
from .rising_pair_score import change


def trial(row,ref):
    cold = row['role']=='cold'
    s = prev.detail(row,row if cold else ref)
    if cold:
        s['difference'] = change(ref,row)
        s['changed_early'] = row['contacts'][:2]!=ref['contacts'][:2]
    else:
        assert not s['changed_early']
    s['shaft']=[1000*h['outgoing'][1] for h in row['contacts']]
    s['impulse']=[b-a for a,b in zip(s['shaft'],s['shaft'][1:])]
    s['bias_deg'] = [math.degrees(c['bias']) for t in row['trace'] if
                     (c:=t['effect']['cue']) and 'bias' in c and c['at']==(t['i']+15)/30]
    return s


def read():
    groups = {k:[] for k in study.ROLES}
    hashes = {}
    with study.play.engine('pitch_bias') as engine:
        for i in range(4):
            path = study.ROOT/f'part-{i}.json.gz'
            hashes[str(path)] = sha256(path.read_bytes()).hexdigest()
            rows = study.play.read(path)
            assert [(r['seed'],r['role']) for r in rows]==[
                (study.START+n,k) for n in range(i,study.COUNT,4) for k in study.ROLES]
            for row in rows:
                assert row['swap']==(i>=2) and row['mode']==('moved' if i%2 else 'fast') and row['flex']
                base.check(row,study.exchange(engine,row['swap']),authorization='verified',
                           frequency=1.27 if row['swap'] else 1.)
                if row['role']=='base':
                    ref=row
                groups[row['role']].append(trial(row,ref))
    for g in groups.values():
        g.sort(key=lambda r:r['seed'])
    return groups,hashes


def streak(r):
    return r['active'][1:4]==[True]*3


def summarize(rows):
    def avg(k,missing):
        return mean(r['contacts'][3][k] if len(r['contacts'])>=4 else missing for r in rows)
    def column(k,j):
        return median([r[k][j] for r in rows if len(r[k])>j])
    return dict(base.summarize(rows),triple=sum(map(streak,rows)),
                edge=sum(r['end']=='edge' for r in rows),settled=sum(r['end']=='settled' for r in rows),
                fourth=sum(len(r['contacts'])>=4 for r in rows),height4=avg(1,0),radius4=avg(2,76),
                changed_second=sum(r['changed_early'] for r in rows),bias=column('bias_deg',0),
                impulse3=column('impulse',1),out3=column('shaft',2),
                moved_early=sum((r['difference'].get('motion_lead_ms') or 0)>0 for r in rows))


def contrast(a,b):
    result = prev.contrast(a,b)
    delta = [int(streak(x))-int(streak(y)) for x,y in zip(a,b,strict=True)]
    return dict(result,triple_delta=sum(delta),triple_trim=sum(delta)-max(delta),
                triple_wins=[x['seed'] for x,d in zip(a,delta) if d>0],
                triple_losses=[x['seed'] for x,d in zip(a,delta) if d<0])


def main():
    groups,hashes = read()
    scores = {k:summarize(g) for k,g in groups.items()}
    effects = {k:contrast(groups['online'],g) for k,g in groups.items() if k!='online'}
    for k,s in scores.items():
        print(k,s['active'],s['pair'],s['triple'],s['fourth'],s['edge'],s['near_end'],
              *[round(s[t],2) if s[t] is not None else None for t in ('height4','radius4','bias','impulse3','out3')])
    a,b = scores['online'],scores['lead']
    useful = (a['radius4']<=.85*b['radius4'] and len(effects['lead']['losses'])<=1
              and a['triple']>=b['triple'] and (a['triple']>=b['triple']+2 or a['fourth']>=b['fourth']+2))
    learning = useful and all(effects[k]['triple_delta']>=2 and effects[k]['triple_trim']>0
                              for k in ('fixed','reverse'))
    x,y = a['motion']['actual'],b['motion']['actual']
    smooth = x['reversals']<=y['reversals']+2 and x['jerk_per_speed']<=1.1*y['jerk_per_speed']
    print(useful,learning,smooth)
    out = dict(useful=useful,learning=learning,smooth=smooth,scores=scores,effects=effects,hashes=hashes,groups=groups)
    (study.ROOT/'results.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    main()
