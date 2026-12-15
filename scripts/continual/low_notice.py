"""CL273. When is there a first usable inward packet?"""
from pathlib import Path
import numpy as np
from . import prep_time as prior
from .prep_time import cap,capture,_read,_write,digest

ROOT = Path('artifacts/cl273_low_notice')
OFFSETS = (0,2,4)


def samples(log,award):
    if award is None:
        return []
    seq = []
    for t,x,*_ in log:
        if t<=award:
            continue
        inward = x is not None and x[4]<-.85
        if seq and (not inward or t!=seq[-1][0]+1):
            break
        if inward:
            seq.append((t,x))
            if x[1]<=.15 or len(seq)==5:
                break
    return seq


def arrivals(files):
    path = prior.ROOT/'results.json'
    files.add(path)
    assert all(digest(f)==v for f,v in _read(path)['pins'].items())
    low = set()
    for panel in (0,1):
        f = prior.previous.ROOT/f'trial-{panel}.npz'
        files.add(f)
        with np.load(f) as z:
            low.update((int(a),int(b)) for a,b,h in zip(z['launch'],z['leg'],z['later'],strict=True) if h[1]<1.)
    assert len(low)==11
    for idx,(panel,path,g) in enumerate(capture.games(files)):
        for j,p in enumerate(g['points']):
            for k,w in enumerate(p['windows'],1):
                c = p['credit'][k-1]
                seq = samples(w.get('anticipation',[]),c['t'] if c['legal'] else None)
                if k==len(p['windows']):
                    assert not seq
                    continue
                t,h = cap.index(p,k)
                launch = p['card']['id']
                first = seq[0][0] if seq else t
                assert first<=t
                contact = 60*p['placements']['delivered'][k]['far_contact']['time']
                info = dict(game=idx,point=j,panel=panel,leg=k,launch=launch,low=(launch,k) in low,
                    first=first,normal=t,lead=t-first,packets=seq,opponent=contact,premature=first<=contact,
                    legal=p['credit'][k]['legal'],onset=p['windows'][k]['t'])
                yield info,p


def report():
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(cap.__file__),Path(capture.__file__)}
    rows = [r for r,_ in arrivals(files)]
    assert len(rows)==85 and sum(r['low'] for r in rows)==11
    def summary(group):
        out = []
        for k in OFFSETS:
            leads = [r['lead']-k for r in group if len(r['packets'])>k]
            out.append(dict(packet=k+1,n=len(leads),twelve=sum(n>=12 for n in leads),
                      times=np.percentile(leads,[0,50,100]).tolist() if leads else []))
        return out
    return dict(all=summary(rows),low=summary([r for r in rows if r['low']]),
        premature=sum(r['premature'] for r in rows),rows=rows,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    print(r['all'],r['low'],r['premature'])
    for d in r['rows']:
        if d['low']:
            print(d['panel'],d['launch'],d['lead'],d['onset']-d['first'],len(d['packets']))
    _write(ROOT/'notice.json',r)
