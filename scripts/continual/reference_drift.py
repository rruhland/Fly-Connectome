"""CL1068. Distinguish apparent late recovery from stable reference drift."""
from pathlib import Path
from time import process_time
import numpy as np

from . import return_window as study
from .return_window import worker,digest,alt

ROOT = Path('artifacts/cl1068_reference_drift')
DEG = 180./np.pi


def warnings(q,home,center):
    # Online diagnostic. First eligible time comes entirely from the prefix.
    z = alt.live.base.encoder(q)*DEG
    for i in range(11,len(q)):
        quiet = np.ptp(z[i-11:i+1],axis=0).max()<.1
        close = abs(center[i]-home).max()*DEG<.1
        if quiet and close and abs(z[i]-home*DEG).max()>1.:
            return i
    return None


def rows(d):
    for i,(g,traces) in enumerate(zip(d['games'],d['traces'],strict=True)):
        offset = 0
        for p,trace in zip(g['points'],traces,strict=True):
            obs = p['obs']
            offers = [r for r in g['requests'] if offset<=r['tick']<offset+len(obs)]
            home = np.array(obs[0][3][:5])
            for a,b in zip(offers,offers[1:]):
                t,end = a['recovery']-offset,b['tick']-offset
                q = np.array([v[2][:5] for v in obs[t:end+1]])
                ref = np.array(obs[end-1][3][:5])
                center = np.array([v[2] for v in trace[t:end]])
                j = int(np.argmax(abs(q[-1]-home)))
                warn = warnings(q[:-1,1:4],home[1:4],center)
                def peak(x):
                    return float(abs(x).max()*DEG)
                yield dict(game=i,tick=a['recovery'],axis=j,off=peak(q[-1]-home),
                           excursion=peak(np.ptp(q[-13:],axis=0)),reference=peak(ref-home),
                           center=peak(center[-1]-home[1:4]),tracking=peak(q[-2]-ref),
                           command=float(np.abs([v[0] for v in trace[end-12:end]]).max()),
                           prior=None if warn is None else end-t-warn)
            offset += len(obs)


def grade(group):
    dx = [r for r in group if r['off']>1.]
    stable = [r for r in dx if r['excursion']<.1]
    warned = [r for r in group if r['prior'] is not None]
    return dict(n=len(group),off=len(dx),stable=len(stable),
                axes=[sum(r['axis']==j for r in stable) for j in range(5)],
                mistaken=sum(r['reference']>1 and r['center']<.1 and r['tracking']<.1 for r in stable),
                idle=sum(r['command']<1.e-6 for r in stable),warnings=len(warned),
                false=sum(r['off']<=1. for r in warned),
                leads=[r['prior'] for r in warned if r['off']>1.])


def main():
    start = process_time()
    prior = study.ROOT/'results.json'
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(alt.live.base.__file__),prior,Path(study.__file__)}
    result = worker._read(prior)
    records = {}
    for k,source in result['rows'].items():
        path = study.PANELS[k]
        files.add(path)
        group = records[k] = list(rows(worker._read(path)))
        for r,s in zip(group,source,strict=True):
            assert r['game']==s['game'] and r['tick']==s['tick'] and abs(r['off']-s['at_cue'])<1.e-10
    scores = {k:grade(v) for k,v in records.items()}
    print(scores)
    d = dict(rows=records,scores=scores,cpu=process_time()-start,
             pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
    worker._write(ROOT/'results.json',d)
    print(d['cpu'])


if __name__=='__main__':
    main()
