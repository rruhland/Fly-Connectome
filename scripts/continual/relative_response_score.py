"""CL137. Paired selected outcomes and write-free probes on a second roster."""
from pathlib import Path
from time import process_time
import numpy as np
from . import relative_response as run
from .relative_response import ROOT,PANELS,ROLES,NEUTRAL,digest,_write

DATA = ROOT/'actions.npz'


def metrics(d,ids,other,pack):
    acts,probes,goals,slots,first = pack
    # dimensions are schedules, learners, prior runs, time, height changes
    sides = d['sides'][slots,ids].transpose(0,1,3,2)
    y = sides[np.arange(len(slots))[:,None,None,None],np.arange(len(ids)),acts]
    matches = y==goals[:,None,None,:,None]
    hit = matches[...,0]
    legal = y[...,0]!=0
    base = ROLES.index('frozen')
    ref = hit[:,base:base+1]
    orig = legal[:,base:base+1]
    measures = dict(target=hit,legal=legal,stable=matches.all(-1),
        kept=hit&ref,lost=~hit&ref,gained=hit&~ref,legal_lost=~legal&orig,legal_gained=legal&~orig)
    z = d['sides'][NEUTRAL,other,0][np.arange(len(other)),probes]
    won = z==first[:,None,None,None,None]
    assert np.array_equal(probes[:,base,:,0],probes[:,base,:,1])
    a,b = won[...,0,:],won[...,1,:]
    measures.update(initial=a,final=b,survived=a&b,displaced=a&~b,added=~a&b,
                    probe_legal_before=z[...,0,:]!=0,probe_legal_after=z[...,1,:]!=0)
    def count(sub):
        t = {k:v.sum(-1).mean((0,2)) for k,v in sub.items()}
        return {r:{k:float(row[j]) for k,row in t.items()} for j,r in enumerate(ROLES)}
    stages = []
    for block in range(3):
        ix = np.flatnonzero(run.s.schedule(d['launch'][ids])==block)
        def subset(n):
            return count({k:measures[k][...,ix[:n]] for k in ('target','legal','gained','lost')})
        stages.append(dict(n=len(ix),first=subset(1),five=subset(5),all=subset(len(ix))))
    return dict(total=count(measures),stages=stages)


def assess(total,n):
    c = total['carry']
    def diff(r,k='target'):
        return c[k]-total[r][k]
    learned = (diff('frozen')>=2 and min(diff('cold'),diff('reset'))>=1 and diff('frozen','legal')>=0
               and min(diff('simple'),diff('reversed'))>0)
    survival = c['survived']/c['initial'] if c['initial'] else 0.
    return dict(practice=n,acquisition=learned,both=min(diff('legal'),diff('illegal'))>=1,
                survival=survival,retention=survival>=.90 and diff('frozen','legal')>=-1,
                legal_probe_change=c['probe_legal_after']-c['probe_legal_before'])


def report(save=False):
    start = process_time()
    d,visual,features,states,files = run.inputs()
    files.add(Path(__file__))
    panels,archive = {},{}
    for name,ids in PANELS.items():
        other = next(ix for k,ix in PANELS.items() if k!=name)
        panels[name] = {}
        for n,models in states.items():
            scores = {}
            shifted = []
            for size in (0,1,3):
                for change in (0,1):
                    entries = []
                    for twist in ((-size,size) if size else (0,)):
                        for first in (-1,1):
                            a,b,g,s,_ = run.trial(d,visual,features,models,ids,other,twist,first,change)
                            entries.append((a,b,g,s,first))
                    pack = tuple(np.stack(z) for z in zip(*entries))
                    key = f'{size}-{change}'
                    scores[key] = metrics(d,ids,other,pack)
                    for label,z in zip(('actions','probes'),pack):
                        archive[f'{name}-{n}-{key}-{label}'] = z.astype(np.int8)
                    if size:
                        shifted.append(pack)
            average = metrics(d,ids,other,tuple(np.concatenate(z) for z in zip(*shifted)))
            panels[name][str(n)] = dict(conditions=scores,shifted=average,
                                        criteria=assess(average['total'],n))
    if save:
        np.savez_compressed(DATA,**archive)
    else:
        with np.load(DATA) as prior:
            assert set(archive)==set(prior)
            for k,v in archive.items():
                np.testing.assert_array_equal(v,prior[k])
    files.add(DATA)
    return dict(panels=panels,cpu=process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    out = report(True)
    _write(ROOT/'results.json',out)
    print(out['cpu'])
    for name,panel in out['panels'].items():
        for n,data in panel.items():
            print(name,n,data['criteria'])
            print({k:[round(row[s],2) for s in ('target','legal')] for k,row in data['shifted']['total'].items()})
