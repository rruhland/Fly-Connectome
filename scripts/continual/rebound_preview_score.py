"""CL724. Assess the first forecast on a shared prefix, then score its use separately."""
from hashlib import sha256
import json
import numpy as np
from . import exposure_score as base, rebound_preview as study
from .rising_pair_score import change
from .motion_forks_score import median


def detail(row,ref):
    result = base.evaluate(row)
    delta = change(ref,row)
    cues, labels = {},[]
    for j,t in enumerate(row['trace']):
        e = t['effect']
        if e['label']:
            assert e['label']['index']+1<=j
            labels.append(e['label']['now']-.5)
        c = e['cue']
        if c:
            assert c['n']==len(labels) and c['index']+1<=j and c['at']<=j/30
            assert c==cues.setdefault(c['n'],c)
    c = cues.get(1)
    third = ref['contacts'][2]['time'] if len(ref['contacts'])>=3 else None
    error = lead = optical = None
    if c:
        # No effect of the candidate on the observations used for this forecast.
        assert delta['write'] is None or delta['write']+.5+1e-8>=c['at']
        if third is not None:
            error = 1000*(c['time']-.5-third)
            lead = 1000*(third+.5-c['at'])
    if len(labels)>=2 and len(row['contacts'])>=3:
        optical = 1000*(row['contacts'][2]['time']-labels[1])
    def first_two(r):
        return [{k:v for k,v in h.items() if k!='rise'} for h in r['contacts'][:2]]
    return dict(result,swap=row['swap'],difference=delta,changed_early=first_two(row)!=first_two(ref),
                high=len(ref['contacts'])>=2 and ref['contacts'][1]['rise']>=.1,
                cue=c,labels=labels,error_ms=error,lead_ms=lead,optical_ms=optical)


def summarize(rows):
    def metric(k,absolute=False):
        return median([abs(r[k]) if absolute else r[k] for r in rows if r[k] is not None])
    return dict(base.summarize(rows),forecasts=sum(r['error_ms'] is not None for r in rows),
                median_abs_ms=metric('error_ms',True),bias_ms=metric('error_ms'),
                lead_ms=metric('lead_ms'),optical_ms=metric('optical_ms'),
                altered_early=sum(r['changed_early'] for r in rows),
                write_lead_ms=median([r['difference']['write_lead_ms'] for r in rows
                                      if r['difference'].get('write_lead_ms') is not None]),
                moved_before_third=sum((r['difference'].get('motion_lead_ms') or 0)>0 for r in rows),
                radius_mm=[median([r['contacts'][j][2] for r in rows if len(r['contacts'])>j])
                           for j in (1,2)],
                low_high=[[sum(r['active'][1:3]==[True,True] for r in rows if r['high']==h),
                           sum(r['high']==h for r in rows)] for h in [False,True]])


def contrast(rows,other):
    def pairs(group):
        return np.array([r['active'][1:3]==[True,True] for r in group],int)
    assert [r['seed'] for r in rows]==[r['seed'] for r in other]
    delta = pairs(rows)-pairs(other)
    loss = sum(b['active'][1:2]==[True] and a['active'][1:2]!=[True] for a,b in zip(rows,other))
    family = [int(sum(d for d,r in zip(delta,rows) if r['swap']==swap)) for swap in (False,True)]
    return dict(net=int(sum(delta)),by_body=family,without_best=int(sum(delta)-max(delta)),
                wins=[r['seed'] for r,d in zip(rows,delta) if d==1],
                losses=[r['seed'] for r,d in zip(rows,delta) if d==-1],lost_second=loss)


def run(study=study,name='rebound_preview'):
    groups = {k:[] for k in study.ROLES}
    hashes = {}
    with study.play.engine(name) as engine:
        for i in range(4):
            p = study.ROOT/f'part-{i}.json.gz'
            hashes[str(p)] = sha256(p.read_bytes()).hexdigest()
            data = study.play.read(p)
            assert [(r['seed'],r['role']) for r in data]==[
                (study.START+n,k) for n in range(i,study.COUNT,4) for k in study.ROLES]
            for r in data:
                n = r['seed']-study.START
                assert r['swap']==(n%4>=2) and r['mode']==('moved' if n%2 else 'fast') and r['flex']
                base.check(r,study.exchange(engine,r['swap']),authorization='verified',
                           frequency=1.27 if r['swap'] else 1.)
                if r['role']==study.ROLES[0]:
                    ref = r
                groups[r['role']].append(detail(r,ref))
    for g in groups.values():
        g.sort(key=lambda r:r['seed'])
    return groups,hashes


def main():
    groups,hashes = run()
    scores = {k:summarize(g) for k,g in groups.items()}
    for k,s in scores.items():
        print(k,s['pair'],s['all_active'],s['active'],s['low_high'],
              [round(s[m],1) if s[m] is not None else None for m in
               ('median_abs_ms','bias_ms','lead_ms','optical_ms','write_lead_ms')])
    effects = {k:contrast(groups['full'],g) for k,g in groups.items() if k!='full'}
    a = effects['base']
    benefit = a['net']>=3 and a['without_best']>0 and min(a['by_body'])>0 and a['lost_second']<=1 and not scores['full']['early']
    learned = benefit and all(effects[k]['net']>=2 and effects[k]['without_best']>0 for k in ('constant','reverse'))
    report = dict(scores=scores,effects=effects,benefit=benefit,learned=learned,hashes=hashes,groups=groups)
    print(effects,benefit,learned)
    (study.ROOT/'results.json').write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    main()
