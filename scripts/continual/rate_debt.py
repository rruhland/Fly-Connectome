"""CL1018. How much speed does the direct readout credit to unissuable motion?"""
import json
from pathlib import Path
from statistics import median
from time import process_time

import numpy as np
from . import next_contact as src, rebound_power_score as transfer
from .next_contact import first,fresh,score,load
from .camera_carry import sim
from .rebound_power_score import LEVER,TAPS,FILTERS

ROOT = Path('artifacts/cl1018_rate_debt')
LIMIT = 8*360/4096


def columns(weights,h):
    lag = h-np.arange(int(np.ceil(h)))
    rows = []
    for gain,w in zip(LEVER,weights,strict=True):
        angle = np.clip(lag[:,None]-np.arange(len(w)),0.,1.)@w
        rates = []
        for tap in TAPS:
            v = np.convolve(w,tap)
            rates.append(.030*gain*np.interp(lag-.5,np.arange(-1,len(v)+1),np.r_[0,v,0]))
        rows.append(np.column_stack([angle,*rates]))
    return np.stack(rows,axis=1)


def inspect(note):
    design = columns(note['weights'],note['h']).reshape(-1,1+len(TAPS))
    target = np.r_[note['aim'],np.repeat(note['demand'],len(TAPS))]
    ridge = np.diag([.35**2]+[.016**2*len(TAPS)]*len(TAPS))
    x = design@np.linalg.solve(design.T@design+ridge,target-note['pending'])
    np.testing.assert_allclose(x[:3],note['change'],atol=1e-8,rtol=0)
    raw = np.array(note['pending'])+x@design
    clipped = np.array(note['pending'])+x.clip(-LIMIT,LIMIT)@design
    return dict(peak=float(abs(x).max()),over=int((abs(x)>LIMIT).sum()),pitch=float(clipped[0]-raw[0]),
                raw=1000*float(raw[1:].mean()),loss=1000*float((raw-clipped)[1:].mean()))


def examine(r,status):
    hits = r['contacts']
    third = hits[2]
    seq = r['trace']
    delta = np.diff(np.array([t['issued'][1:4] for t in seq]),axis=0,prepend=0.)
    assert abs(delta[1:]).max()<=LIMIT
    rows = []
    for j,t in enumerate(seq):
        time = t['i']/30.
        if not hits[1]['time']<=time<third['time']-1e-10 or t['stopped']:
            continue
        e,a = t['effect'],t['readout']
        if not a or not ((e['n']==1 and e['cue']) or (e['n']==2 and not e['cue'])):
            continue
        h = third['time']*30-t['i']
        k = columns(a['weights'],h)[:,:,1:].mean(axis=2)
        actual = (k*delta[j:j+len(k)]).sum()
        pending = third['speed']-actual
        cap = pending+LIMIT*abs(k).sum()
        assert cap>=third['speed']-1e-10
        rows.append(dict(i=t['i'],lead=1000*h/30,error=1000*(a['h']-h)/30,confirmed=e['n']==2,
                         pending=float(1000*pending),cap=float(1000*cap),**inspect(a)))
    return dict(seed=r['seed'],level=r['level'],stage=status['stage'],actual=1000*third['speed'],rows=rows)


def summarize(records):
    def window(rows):
        if not rows:
            return dict(n=0)
        return dict(n=len(rows),over=sum(bool(v['over']) for v in rows),capacity=sum(v['cap']>50 for v in rows),
                    **{k:median(v[k] for v in rows) for k in ('lead','error','loss','raw','pitch','peak','pending','cap')})
    first = window([r['rows'][0] for r in records if r['rows']])
    confirm = window([next(v for v in r['rows'] if v['confirmed']) for r in records if any(v['confirmed'] for v in r['rows'])])
    last = window([next(v for v in reversed(r['rows']) if v['cap']>50) for r in records if any(v['cap']>50 for v in r['rows'])])
    return dict(n=len(records),first=first,confirm=confirm,last=last)


def grade(data):
    groups = {f'{level}_{stage}':summarize([r for r in data if r['level']==level and (r['stage']=='pair')==(stage=='pair')])
              for level in (.74,.83) for stage in ('pair','lost')}
    low = groups['0.74_lost']
    return dict(groups=groups,priority=low['first']['over']*2>=low['n'] and low['first']['loss']>30)


def main():
    begin = process_time()
    files = {Path(__file__),Path(src.__file__),Path(transfer.__file__),FILTERS,ROOT/'PROTOCOL.md'}
    old = load(src.ROOT/'results.json',files)
    files.update(map(Path,old['pins']))
    data = []
    for panel in (first,fresh):
        cases = {v['seed']:v for v in old['data'][panel.ROOT.name] if v['second']=='active' and
                 v['third']!='missing' and v['stage']!='start'}
        for g in range(4):
            for r in sim.play.read(panel.path(g)):
                if r['role']=='nearest' and r['seed'] in cases:
                    data.append(examine(r,cases.pop(r['seed'])))
        assert not cases
    result = dict(**grade(data),data=data,cpu=process_time()-begin,pins={str(p):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    for k,v in result['groups'].items():
        print(k,v['n'],v['first'],v['confirm'].get('capacity'),v['last'].get('lead'))
    print(result['priority'],result['cpu'])


if __name__=='__main__':
    main()
