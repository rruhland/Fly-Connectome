"""CL734. Score phase learning, release timing and movement separately."""
from hashlib import sha256
import json
from statistics import mean
from unittest.mock import patch

from . import phase_recall as study,exposure_score as base
from .rising_pair_score import change
from .rebound_preview_score import contrast


def timings(row):
    stats=[]
    for j in (1,2):
        if j>=len(row['contacts']):
            stats.append(None)
            continue
        time=row['contacts'][j]['time']
        fits=[t['effect']['imageFit'] for t in row['trace'] if t['effect']['n']==j and
              t['effect']['imageFit'] and t['i']/30<time]
        if not fits:
            stats.append(None)
            continue
        def error(fit):
            return 1000*(fit['time']-.5-time)
        stats.append(dict(first=error(fits[0]),last=error(fits[-1]),n=len(fits),
                          lead=1000*(time+.5-fits[0]['now'])))
    return stats


def load():
    groups={k:[] for k in study.ROLES}
    hashes={}
    with patch.object(study.study.play,'rig_for',study.study.rig_for):
        for i in range(4):
            p=study.ROOT/f'part-{i}.json.gz'
            hashes[str(p)]=sha256(p.read_bytes()).hexdigest()
            records=study.study.play.read(p)
            assert [(r['seed'],r['role']) for r in records]==[
                (73401+4*i+s,k) for s in range(4) for k in study.ROLES]
            memory=study.empty()
            for j,row in enumerate(records):
                role,swap=row['role'],row['swap']
                slot=j//len(study.ROLES)
                assert row['mode']==study.mode(i,slot) and row['flex'] and swap==(i>=2)
                assert row['prior']==memory[role]
                with study.exchange(memory[role],swap) as (step,finish):
                    base.check(row,step,authorization='verified',frequency=1.27 if swap else 1.)
                    assert finish(row)==row['record']
                memory[role]=row['record']['memory']
                if role=='lead':
                    ref=row
                diff=change(ref,row)
                if slot==0 and role!='fixed':
                    assert diff['write'] is None
                groups[role].append(dict(base.evaluate(row),slot=slot,history=i,swap=swap,
                    update=row['record']['label'] is not None,difference=diff,errors=timings(row)))
    return groups,hashes


def summarize(g):
    s=base.summarize(g)
    s.update(edge=sum(r['end']=='edge' for r in g),updated=sum(r['update'] for r in g),
             changed=sum(r['difference']['write'] is not None for r in g))
    for moment in ('first','last'):
        def stats(times):
            values=[abs(t[moment]) for t in times if t]
            return dict(n=len(values),error=mean(values) if values else None)
        s[moment]=[stats([r['errors'][j] for r in g]) for j in (0,1)]
        s[moment+'_all']=stats([t for r in g for t in r['errors']])
    return s


def compare(a,b):
    outcome=contrast(a,b)
    pairs=[[(abs(u['first']),abs(v['first'])) for x,y in zip(a,b,strict=True) if x['history']==i
            for u,v in zip(x['errors'],y['errors'],strict=True) if u and v] for i in range(4)]
    gains=[mean(v-u for u,v in g) if g else 0. for g in pairs]
    flat=[p for g in pairs for p in g]
    left,right=[mean(col) for col in zip(*flat,strict=True)]
    return dict(outcome,count=len(flat),first=left,reference=right,gains=gains,
                trimmed=mean(sorted(gains)[:-1]),pass_clock=left<=.90*right and sum(gains)>max(gains))


def main():
    groups,hashes=load()
    scores={k:[summarize([r for r in g if r['slot']==s]) for s in range(4)] for k,g in groups.items()}
    later={k:[r for r in g if r['slot']] for k,g in groups.items()}
    summary={k:summarize(g) for k,g in later.items()}
    effects={k:compare(later['phase'],g) for k,g in later.items() if k!='phase'}
    clock=all(effects[k]['pass_clock'] for k in ('lead','cross','global'))
    play=all(v['net']>=2 for v in effects.values())
    a,b=[summary[k]['motion']['actual'] for k in ('phase','lead')]
    smooth=a['reversals']<b['reversals']+2 and a['jerk_per_speed']<1.1*b['jerk_per_speed']
    for k,s in summary.items():
        print(k,s['pair'],s['active'],s['all_active'],s['near_end'],s['updated'],s['changed'],
              s['first_all'],s['last_all'],[v['pair'] for v in scores[k]])
    print(clock,play,smooth,effects)
    report=dict(clock=clock,play=play,smooth=smooth,summary=summary,scores=scores,effects=effects,
                groups=groups,hashes=hashes)
    (study.ROOT/'results.json').write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    main()
