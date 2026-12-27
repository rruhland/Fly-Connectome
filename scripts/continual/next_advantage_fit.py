"""CL1816. Assign action advantage using earlier experiences in other histories."""
from pathlib import Path

import numpy as np

from .next_advantage import ROOT, base, pair, cross, src


def features(rows):
    rows = [dict(r,key=np.asarray(r['key']),error=np.asarray(r['error'])) for r in rows]
    prep,experience,index = [],[],[]
    for i,r in enumerate(rows):
        j = cross.earlier(i,rows)['near']
        index.append(j)
        key = np.asarray(r['key'])
        prep.append(key)
        if j is None:
            experience.append(np.zeros(6))
        else:
            d = key-rows[j]['key']
            experience.append(np.r_[rows[j]['error'],np.linalg.norm(d[:3]),np.linalg.norm(d[3:])])
    return np.array(prep),np.array(experience),index


def fit(x,y,test):
    center = x.mean(0)
    z = x-center
    mu = y.mean(0)
    w = np.linalg.solve(z.T@z+4.*np.eye(z.shape[1]),z.T@(y-mu))
    return (test-center)@w+mu


def predict(g,prepared,experience,values):
    indices = np.arange(48)
    train = indices[(indices//6!=g)&(indices%6!=0)]
    test = indices[(indices//6==g)&(indices%6!=0)]
    a = prepared[train]
    b = experience[train]
    test_a,test_b = prepared[test],experience[test]
    y = values[train]
    # Rotate complete training histories, leaving order inside each one intact.
    rotated = np.roll(b,5,axis=0)
    return dict(context=fit(np.c_[a,b],y,np.c_[test_a,test_b]),
                prepare=fit(a,y,test_a),past=fit(b,y,test_b),
                shuffle=fit(np.c_[a,rotated],y,np.c_[test_a,test_b]),
                constant=np.tile(y.mean(0),(len(test),1)))


def decisions(data,rows):
    a,b,previous = features(rows)
    values = np.array([d['value'] for d in data])
    selected = []
    for g in range(8):
        y = predict(g,a,b,values)
        for j in range(5):
            i = g*6+j+1
            best = {k:int(v[j].argmax()) for k,v in y.items()}
            ref = previous[i]
            best.update(reset=0,hindsight=int(values[i].argmax()),
                        previous=int(values[ref].argmax()) if ref is not None else 0)
            selected.append(dict(i=i,source=ref,choice=best))
    return selected


def report(data,chosen):
    out = {}
    for role in chosen[0]['choice']:
        idx = [r['choice'][role] for r in chosen]
        def get(name,k):
            return np.array([data[r['i']][name][r['choice'][k]] for r in chosen])
        p = get('nominal',role)
        ref = get('nominal','reset')
        x = p-ref
        t = dict(indices=idx,n=int(p.sum()),through=[int((p>=j).sum()) for j in (1,2,3,4,8)],
                 gain=int(x.clip(min=0).sum()),loss=int((-x).clip(min=0).sum()),
                 displaced=int(np.sum((p==0)&(ref>0))),values=float(get('value',role).sum()),
                 tail_max=float(get('tail',role).max()))
        t.update({k:int(get(k,role).sum()) for k in ('high','floor','strong','measured','issued','changed')})
        for name,slots in [('repeat',(1,2,4)),('change',(3,)),('restore',(5,))]:
            t[name] = int(sum(v for v,r in zip(p,chosen) if r['i']%6 in slots))
        if len(x)==40:
            t['history'] = x.reshape(8,5).sum(1).tolist()
            t['omit_best'] = int(x.sum()-max(t['history']))
        out[role] = t
    return out

def main():
    files = [ROOT/f'scan-{g}.json.gz' for g in range(8)]
    archives = [pair.read(p) for p in files]
    earlier = cross.ROOT/'results.json.gz'
    archive = pair.read(earlier)
    assert all(src.pins(list(map(Path,x['pins'])))==x['pins'] for x in [*archives,archive])
    data = [r for item in archives for r in item['rows']]
    assert [r['i'] for r in data]==list(range(48))
    rows = archive['inputs']
    chosen = decisions(data,rows)
    stats = report(data,chosen)
    s,r = stats['context'],stats['reset']
    passes = (s['n']>=r['n']+2 and s['omit_best']>0 and not s['displaced'] and
              s['measured']<=r['measured'] and s['floor']>=r['floor'] and s['strong']>=r['strong'] and
              all(s['n']>stats[k]['n'] for k in ('prepare','constant','shuffle')))
    caps = {}
    for k in ('weak','lively','all'):
        scored = [data[q['i']] for q in chosen if k=='all' or (rows[q['i']]['material']<.7)==(k=='weak')]
        a = np.array([d['nominal'] for d in scored])
        f = np.array([d['floor'] for d in scored])
        caps[k] = dict(n=int(a[:,0].sum()),count=len(a),best=int(a.max(1).sum()),
                       improve=int((a.max(1)>a[:,0]).sum()),possible=int((a>a[:,:1]).sum()),
                       floor=int(f[:,0].sum()),best_floor=int(f.max(1).sum()))
    files += [earlier,Path(__file__)]
    out = dict(chosen=chosen,stats=stats,passes=passes,caps=caps,pins=src.pins(files),
               cpu=pair.cpu()+sum(d['cpu'] for d in archives))
    base.write(ROOT/'results.json.gz',out)


if __name__=='__main__':
    main()
