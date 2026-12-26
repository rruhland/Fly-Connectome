"""CL1274. Decompose motion errors at known simulated impacts. Never used in play."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import first_write_frontier as linear, lift_cycle, edge_track

ROOT = Path('artifacts/cl1274_contact_motion')
PANELS = dict(balanced=lift_cycle.setup.ROOT,online=ROOT.parent/'cl1272_elbow_play')


def foretell(trace,j,h):
    u = np.asarray([t['issued'][1:4] for t in trace])
    q = np.asarray([t['encoder'] for t in trace])
    w = np.asarray(trace[j]['readout']['weights'])
    steps = int(np.ceil(h))
    # The interpolated velocity can include the following interval even
    # though the next command has no effect before this contact.
    extra = int(h-steps>-.5)
    assert j>=9 and j+steps+extra<len(trace)
    delta = np.diff(u,axis=0)
    future = np.array([np.sum(delta[i-8:i][::-1].T*w,axis=1) for i in range(j,j+steps+extra)])
    if extra:
        future[-1] -= delta[j+steps-1]*w[:,0]
    return u,np.diff(q[:j+steps+1+extra],axis=0),np.vstack([np.diff(q[:j+1],axis=0),future])


def filters(dq,t,taps):
    base = dq@linear.LEVER
    v = np.interp(t-.5-np.arange(taps.shape[1]),np.arange(len(base)+2)-1,np.r_[0.,base,0.])
    return float(30*np.mean(taps@v))


def rotation(dq,t,y):
    rate = np.interp(t-.5,np.arange(len(dq)+2)-1,np.r_[0.,dq.sum(axis=1),0.])
    return float(-30000*np.deg2rad(rate)*y)


def vibration(dq,t,modes):
    # Each measured interval represents a linear encoder ramp. Evaluate halfway
    # through the final collision substep to avoid taking the next velocity.
    lag = (t-1/40-np.arange(len(dq)))/30
    age = np.maximum(lag,0.)
    response = 1-sum(g*np.exp(-d*age)*(np.cos(w*age)-d/w*np.sin(w*age)) for w,d,g in modes)
    return float((response*(lag>=0))@np.diff(30*(dq@linear.LEVER),prepend=0.))


def impacts(r,s,taps):
    trace = r['trace']
    tracker = edge_track.Track(r['delay_ms']*.001)
    pred = [tracker.observe(t['obs']).get('track') for t in trace]
    modes = list(lift_cycle.setup.TOOLS.values())
    g = s['group']
    hits = r['contacts']
    landings = s['recovery']['blade']['landings']
    assert len(hits)==len(landings)
    for i,c in enumerate(hits[1:],1):
        good = c['speed']>.05 and c['rise']>=.045
        row = dict(room=g,seed=r['seed'],index=i+1,speed=1000*c['speed'],powered=good)
        candidates = [(j,(c['time']-t['obs']['now'])*30) for j,t in enumerate(trace) if t['readout']]
        j,h = min(candidates,key=lambda a:abs(a[1]-3),default=(-1,0))
        if 2-1.e-9<=h<=4+1.e-9 and j+int(np.ceil(h+.5))<len(trace):
            u,actual,forecast = foretell(trace,j,h)
            p,a = linear.linearize(trace[:j+1],np.array(r['prefix']['origin'][1:4]),taps,h)
            delta = np.diff(u[j-1:j+int(np.ceil(h))],axis=0)/linear.STEP
            center = float((p+a@delta.ravel())[1:].mean())
            assert abs(filters(forecast,j+h,taps)-center)<1.e-7,(j,h,center,filters(forecast,j+h,taps))
            y = landings[i]['y']
            shift = rotation(forecast,j+h,np.clip(pred[j] or 0.,-.076,.076))
            vib = [vibration(forecast,j+h,m) for m in modes]
            enc = [vibration(actual,j+h,m) for m in modes]
            row.update(y=y,visible=pred[j],lead=h,scores=dict(center=center,track=center+shift,
                reverse=center-shift,location=center+rotation(forecast,j+h,y),
                encoder=filters(actual,j+h,taps),rigid=vibration(forecast,j+h,[]),
                others=(sum(vib)-vib[g])/3,swapped=vib[g^1],matched=vib[g],both=enc[g],
                whole=enc[g]+rotation(actual,j+h,y)))
        yield row
        if not good:
            break


def summary(rows):
    out = dict(n=len(rows))
    rows = [r for r in rows if 'scores' in r]
    if not rows:
        return out
    out.update(scored=len(rows),visible=sum(r['visible'] is not None for r in rows))
    def errors(group):
        return {k:float(np.mean([abs(r['scores'][k]-r['speed']) for r in group])) for k in rows[0]['scores']}
    out['mae'] = errors(rows)
    cuts = [errors([r for r in rows if r['room']!=g]) for g in range(4) if any(r['room']!=g for r in rows)]
    out['worst_ratio'] = {k:max(v[k]/v['center'] for v in cuts) for k in out['mae']}
    return out


def main():
    start = process_time()
    taps = linear.kernels(json.loads(linear.FILTERS.read_text()))
    files = {Path(__file__),Path(linear.__file__),linear.FILTERS,Path(edge_track.__file__),
             Path(lift_cycle.setup.__file__),Path(lift_cycle.__file__),ROOT/'PROTOCOL.md'}
    panels = {}
    for k,src in PANELS.items():
        runs = src/'results.json'
        files.add(runs)
        lookup = {s['seed']:s for s in json.loads(runs.read_text())['groups'][k]}
        rows = []
        for g in range(4):
            path = src/f'part-{g}.json.gz'
            files.add(path)
            with gzip.open(path) as f:
                for r in json.load(f):
                    if r['role']==k and r['offer']<8:
                        s = lookup[r['seed']]
                        assert s['group']==g
                        rows.extend(impacts(r,s,taps))
        panels[k] = dict(rows=rows,all=summary(rows),second=summary([r for r in rows if r['index']==2]),
                         third=summary([r for r in rows if r['index']==3]),
                         powered=summary([r for r in rows if r['powered']]),
                         missed=summary([r for r in rows if not r['powered']]))
        print(k,panels[k]['all'])
    d = dict(panels=panels,cpu=process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
