"""CL725. Paired effects of changing one part of the same provisional request."""
import json
from statistics import median
from . import preview_split as study, rebound_preview_score as prev


def value(r):
    return r['contacts'][2][0] if len(r['contacts'])>=3 else 0.


def factor(groups, contrasts):
    differences = []
    for index,r in enumerate(groups['base']):
        def effect(a,b):
            return value(groups[a][index])-value(groups[b][index])
        differences.append(dict(seed=r['seed'],swap=r['swap'],high=r['high'],
                                delta=sum(effect(a,b) for a,b in contrasts)/len(contrasts)))
    def stats(rows):
        v = [r['delta'] for r in rows]
        return dict(n=len(v),median=median(v) if v else None,positive=sum(x>0 for x in v))
    subgroups = {k:[stats([r for r in differences if r[k]==v]) for v in (False,True)]
                 for k in ('swap','high')}
    paired = [prev.contrast(groups[a],groups[b]) for a,b in contrasts]
    pairs = sum(a['net'] for a in paired)/len(paired)
    lost = max(a['lost_second'] for a in paired)
    total = stats(differences)
    passed = (total['median']>=40 and total['positive']>=2*total['n']/3
              and all((s['median'] or 0)>0 for s in subgroups['swap']) and pairs>=2 and lost<=1)
    return dict(total=total,subgroups=subgroups,pair_delta=pairs,paired=paired,
                contrasts=contrasts,passed=passed,details=differences)


def main():
    groups,hashes = prev.run(study,'preview_split')
    scores = {}
    for k,g in groups.items():
        scores[k] = dict(prev.summarize(g),absent=sum(len(r['contacts'])<3 for r in g),
                         median_speed=median(value(r) for r in g),vs_base=prev.contrast(g,groups['base']))
        s = scores[k]
        print(k,s['pair'],s['active'],s['absent'],s['all_active'],s['best'],s['near_end'],
              round(s['median_speed'],1),s['low_high'],s['vs_base'])
    for batch in zip(*groups.values(),strict=True):
        _,a,b,c,d = [r['cue'] for r in batch]
        if a is None:
            assert b is c is d is None
        else:
            assert a['time']==c['time'] and b['time']==d['time']
            assert a['effort']==b['effort'] and c['effort']==d['effort']
            assert a['at']==b['at']==c['at']==d['at']
    time = factor(groups,[('deadline','full'),('both','effort')])
    effort = factor(groups,[('effort','full'),('both','deadline')])
    for x in (time,effort):
        print(x['total'],x['subgroups'],x['pair_delta'],x['passed'])
    result = dict(scores=scores,time=time,effort=effort,hashes=hashes,groups=groups)
    (study.ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    main()
