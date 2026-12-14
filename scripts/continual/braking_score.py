"""CL024. Physical coverage and sequential practice comparisons."""
import json
from math import comb
from pathlib import Path
import numpy as np
from .braking import DATA,ROOT,SIZE,N,read,digest

OPTIONS = dict(ramp=np.arange(SIZE), brake=np.r_[0,np.arange(SIZE,2*SIZE-1)])


def order(awards, mode):
    chosen = [0]
    if mode=='fixed':
        return list(range(awards.shape[1]))
    assert mode in ('frequency','coverage')
    weight = .2 if mode=='coverage' else 1.
    for _ in range(awards.shape[1]-1):
        votes = weight**awards[:,chosen].sum(1) @ awards
        votes[chosen] = -1.
        chosen.append(int(votes.argmax()))
    return chosen


def expected(y,n):
    pool = y.shape[1]-1
    return sum(1. if row[0] else 1.-comb(pool-int(row[1:].sum()),n-1)/comb(pool,n-1)
               for row in y)


def curve(y,paired,order):
    results = {}
    for n in (1,6,24,SIZE):
        x = y[:,order[:n]]
        first = np.argmax(x,axis=1)
        found = np.any(x,axis=1)
        stable = paired[:,order][np.arange(len(x)),first] & found
        results[str(n)] = dict(solved=int(found.sum()),stable=int(stable.sum()))
    return results


def compare(facts):
    result = {}
    for name, mask in facts.items():
        choices = {k:mask[:,v].any(1) for k,v in OPTIONS.items()}
        a,b = choices.values()
        result[name] = dict(ramp=int(a.sum()),brake=int(b.sum()),both=int((a&b).sum()),
                            union=int((a|b).sum()),added=np.flatnonzero(b&~a).tolist(),
                            displaced=np.flatnonzero(a&~b).tolist())
    return result


def practice(y,stable):
    block = y[N:]
    data = {}
    for mode in ('fixed','coverage','frequency'):
        idx = order(y[:N],mode)
        data[mode] = dict(order=idx,curve=curve(block,stable[N:],idx))
    data['shuffle'] = {str(n):expected(block,n) for n in (1,6,24,SIZE)}
    c,f = data['coverage']['curve'],data['fixed']['curve']
    best = max(f['6']['solved'],data['frequency']['curve']['6']['solved'],data['shuffle']['6'])
    data['advance'] = (c['6']['solved']>=best+2 and c['24']['solved']>=f['24']['solved']
                       and c['6']['stable']>=f['6']['stable'])
    return data


def report():
    cases = read(ROOT/'cases.json')
    assert all(digest(k)==v for k,v in cases['pins'].items())
    rows = cases['rows']
    assert [r['panel'] for r in rows]==['tt2260']*14+['tt2280']*10+['tt2290']*10
    assert not {r['launch'] for r in rows[:N]} & {r['launch'] for r in rows[N:]}
    history = read(Path('artifacts/tt2361_gap_audit/summary.json'))['rows']
    assert all((r['launch'],r['leg'])==(p['launch'],p['leg'])
               for p,r in zip(history,rows[:N],strict=True))
    with np.load(DATA) as d:
        a,m,y,stress = (d[k] for k in ('approach','motion','win','stress'))
        assert (d['changes']>1e-8).all()
    hit = a[...,18]>0
    assert not (y & ~hit).any() and not (stress & ~y[:,:,None]).any()
    normal = a[...,7:10]*np.sign(a[...,8:9])
    off = m[...,:3]-a[...,4:7]
    face = hit & (np.linalg.norm(np.cross(off,normal),axis=2)<=.076) & ((normal*off).sum(2)>0)
    stable = y & stress.all(2)
    facts = dict(hit=hit,face=face,win=y,face_win=y&face,paired=stable,paired_face=stable&face)
    groups = dict(train=np.arange(N),gaps=np.array([r['i'] for r in history if not r['covered']]),
                  held=np.arange(N,34),fast=np.array([j for j in range(N,34) if rows[j]['fast']]))
    summary = {}
    for name,idx in groups.items():
        result = compare({k:v[idx] for k,v in facts.items()})
        joint = hit[idx,1:SIZE]&hit[idx,SIZE:]
        delta = np.linalg.norm(m[idx,1:SIZE,6:9]-m[idx,SIZE:,6:9],axis=2)[joint]
        assert np.isfinite(delta).all()
        summary[name] = dict(indices=idx.tolist(),comparison=result,mutual=len(delta),
                             median_velocity=float(np.median(delta)),
                             total={k:{lab:int(v[idx][:,options].sum()) for lab,v in facts.items()}
                                    for k,options in OPTIONS.items()})
    h = summary['held']['comparison']
    keep = (len(h['paired']['added'])>=2 and h['paired']['brake']>=h['paired']['ramp']
            and (len(h['face_win']['added'])>=2 or len(h['paired_face']['added'])>=1)
            and summary['held']['median_velocity']>=.15)
    return dict(groups=summary,advance=keep,native=int(y.size+2*y.sum()),
                practice={k:practice(y[:,idx],stable[:,idx]) for k,idx in OPTIONS.items()})


if __name__=='__main__':
    r = report()
    (ROOT/'results.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    print(r['advance'],r['native'])
    for key,g in r['groups'].items():
        print(key,g['median_velocity'],g['comparison']['paired'],g['total'])
    for k,v in r['practice'].items():
        print(k,v['advance'],v['shuffle'],[v[n]['curve'] for n in ('fixed','coverage','frequency')])
