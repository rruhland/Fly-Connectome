"""CL1234. Fixed contact analysis of missed fourth lifts. Evaluation only."""
import gzip
import json
from pathlib import Path
from statistics import median
from time import process_time
import numpy as np
from . import joint_margin as old
from .joint_margin import energy,linear

ROOT = Path('artifacts/cl1234_fourth_margin')
BASE = ROOT.parent/'cl1232_response_blend'


def assessment(r,taps):
    hits = r['contacts']
    if len(hits)<4 or not all(c['speed']>.05 and c['rise']>=.045 for c in hits[1:3]):
        return
    trace = r['trace']
    origin = np.asarray(r['prefix']['origin'][1:4])
    grade = energy.evaluate(dict(r,contacts=hits[2:4]))
    stages = {}
    commands = np.asarray([t['issued'][1:4] for t in trace])/linear.STEP
    t4 = hits[3]['time']
    for j,t in enumerate(trace):
        h = (t4-t['obs']['now'])*30
        n,e = t['readout'],t['effect']
        if h<=1.e-8 or not n or e['n']+int(bool(e['cue']))!=3:
            continue
        stage = 'provisional' if e['cue'] else 'confirmed'
        if stage in stages:
            continue
        u = commands[j-1]
        args = u,origin/linear.STEP,u-commands[j-2],commands[j]-u
        def model(left):
            p,a = linear.linearize(trace[:j+1],origin,taps,left)
            actual = np.diff(commands[j-1:j+a.shape[1]//3],axis=0).ravel()
            pred = p+a@actual
            return p,a,float(pred[1:].mean()),float(pred[0])
        p,a,speed,angle = model(h)
        p[1:] -= grade['minimum']
        m = [(p,a)]
        raw = linear.frontier(m,*args,None)
        smooth = linear.frontier(m,*args,None,smooth=True)
        aim = linear.frontier(m,*args,n['aim'],smooth=True)
        avg = linear.frontier(m,*args,None,smooth=True,average=True)
        _,_,forecast,_ = model(n['h'])
        stages[stage] = dict(i=t['i'],lead=h*1000/30,error=(n['h']-h)*1000/30,
            prediction=speed,forecast=forecast,request=1000*n['demand'],angle=angle,target=n['aim'],
            remaining=float((u-np.maximum(-34,origin/linear.STEP-34)).mean()),
            raw=raw,smooth=smooth,aim=aim,average=avg)
    return dict(grade,stages=stages)


def summary(rows):
    out = {}
    for level in (.66,.76):
        v = [r for r in rows if r['level']==level]
        group = out[str(level)] = dict(n=len(v),actual=median(r['actual'] for r in v),
                                      minimum=median(r['minimum'] for r in v))
        for k in ('provisional','confirmed'):
            pairs = [(r,r['stages'][k]) for r in v if k in r['stages']]
            if not pairs:
                continue
            stats = group[k] = dict(n=len(pairs),**{x:median(s[x] for r,s in pairs)
                                for x in ('lead','error','remaining','request','prediction','forecast')})
            stats['mae'] = median(abs(s['prediction']-r['actual']) for r,s in pairs)
            stats['bias'] = median(s['prediction']-r['actual'] for r,s in pairs)
            for name in ('raw','smooth','aim','average'):
                stats[name] = {c:sum(s[name][c] is not None and s[name][c]>=0 for r,s in pairs)
                               for c in ('free','issued','hold')}
    return out


def main():
    start = process_time()
    taps = linear.kernels(json.loads(linear.FILTERS.read_text()))
    rows = []
    for g in range(4):
        with gzip.open(BASE/f'part-{g}.json.gz') as f:
            rows.extend(v for r in json.load(f) if r['role']=='fresh' and (v:=assessment(r,taps)))
    src = BASE/'results.json'
    files = {src,*map(Path,json.loads(src.read_text())['pins']),Path(__file__),ROOT/'PROTOCOL.md',
             Path(old.__file__),Path(energy.__file__),Path(linear.__file__),linear.FILTERS}
    assert len(rows)==13 and not any(r['active'] for r in rows)
    d = dict(rows=rows,summary=summary(rows),cpu=process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):energy.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['summary'],d['cpu'])


if __name__=='__main__':
    main()
