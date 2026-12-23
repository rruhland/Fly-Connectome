"""CL726. Conditional action contrasts and a separate prequential encoder check."""
import json
from statistics import median
import numpy as np
from . import motion_credit as study, rebound_preview_score as prev
from .preview_split_score import value


def predict(trace):
    # Exploratory re-fit on unmodified baseline paths. At every read assess
    # the last prediction before consuming that read to train the next one.
    step = 360/4096
    init = np.tile([0,.25,.5,.25,0,0,0,0],(3,1))
    A = np.tile(np.eye(8)*.25,(3,1,1))
    b = init*.25
    weights = init.copy()
    x = np.zeros_like(init)
    old,issued = None,np.zeros(3)
    error = {k:[] for k in ('online','frozen','crossed','zero')}
    for t in trace:
        if not t['started'] or t['stopped']:
            continue
        q = np.floor(np.array(t['measured'][1:4])/step+.5)*step
        if old is not None:
            delta = q-old
            if np.any(x):
                for k,w in zip(error,[weights,init,weights[[1,0,2]],np.zeros_like(init)],strict=True):
                    error[k].append(float(np.mean(abs(delta-(x*w).sum(axis=1)))))
            A += x[:,:,None]*x[:,None,:]
            b += delta[:,None]*x
            weights = np.linalg.solve(A,b[:,:,None])[:,:,0]
        u = np.array(t['issued'][1:4])
        x[:,1:] = x[:,:-1].copy()
        x[:,0] = u-issued
        old,issued = q,u
    return error


def main():
    groups,hashes = prev.run(study,'motion_credit')
    scores = {}
    for k,g in groups.items():
        scores[k] = dict(prev.summarize(g),absent=sum(len(r['contacts'])<3 for r in g),
                         median_speed=median(value(r) for r in g),vs_base=prev.contrast(g,groups['base']))
        s = scores[k]
        print(k,s['pair'],s['active'],s['absent'],s['all_active'],s['best'],s['near_end'],
              round(s['median_speed'],1),s['low_high'],s['vs_base'])
    effects = {k:prev.contrast(groups['online'],g) for k,g in groups.items() if k!='online'}
    base,act = scores['base'],scores['online']
    good = (min(effects['base']['by_body'])>0 and effects['base']['net']>=3
            and effects['base']['lost_second']<=1 and not act['early']
            and all(effects[k]['without_best']>0 and effects[k]['net']>=2 for k in ('base','lead','frozen')))
    a,b = act['motion']['actual'],base['motion']['actual']
    smooth = (a['reversals']<=b['reversals']+2 and a['jerk_per_speed']<=1.1*b['jerk_per_speed']
              and act['near_end']>=base['near_end']-2)
    prediction = {r['seed']:predict(r['trace']) for i in range(4)
                  for r in study.play.read(study.ROOT/f'part-{i}.json.gz') if r['role']=='base'}
    mean_errors = {k:[float(np.mean([np.mean(v[k][:n]) for v in prediction.values() if v[k]]))
                      for n in (5,None)] for k in next(iter(prediction.values()))}
    result = dict(scores=scores,effects=effects,benefit=good,smoothness=smooth,
                  learning=good and effects['crossed']['net']>=2,
                  pending=good and effects['omit']['net']>=2,
                  first5_all_deg=mean_errors,baseline_errors=prediction,hashes=hashes,groups=groups)
    print(good,smooth,effects,mean_errors)
    (study.ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    main()
