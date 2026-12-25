"""CL1046. Public estimates of remaining lift after clipping, before a reversal."""
import json
from pathlib import Path
from statistics import mean
from time import process_time

import numpy as np

from . import response_sign as check,lift_window as window,pending_lift as movement
from .response_sign import STEP,fit,load,score,sim,rates

ROOT = Path('artifacts/cl1046_speed_margin')


def tap(params):
    t = np.diff(np.r_[0.,fit.kernel(params),0.])
    t[0] += 1.
    return t


def margin(trace,origin,params):
    a = trace[-1]['readout']
    pending = movement.predict(trace,params)
    h = a['h']
    x = rates.columns(a['weights'],h).reshape(-1,5)
    loads = np.r_[a['aim'],np.repeat(a['demand'],4)]-a['pending']
    ridge = np.diag([.35**2]+[.016**2*4]*4)
    ideal = (x@np.linalg.solve(x.T@x+ridge,loads)).reshape(-1,3)
    np.testing.assert_allclose(a['change'],ideal[0],atol=1e-8,rtol=0)
    kernels = {k:tap(p) for k,p in params.items()}
    kernels['bank'] = np.mean(rates.TAPS,axis=0)
    results = {}
    for name,kernel in kernels.items():
        # The current command and both conditional evaluations use the
        # same position origin and quantization as the deployed readout.
        gain = np.stack([check.impulse(a['weights'],kernel,h-i) for i in range(len(ideal))])
        for mode in ('clip','reverse'):
            speed = pending[name]
            old = np.array(trace[-2]['issued'][1:4])
            for i,u in enumerate(ideal):
                du = check.issue(old,origin,u if not i or mode=='clip' else np.full(3,-8*STEP))
                speed += float(du@gain[i])
                old += du
            results[f'{mode}_{name}'] = speed
    return results


def predict(m,role):
    groups = [[r for r in sim.play.read(m.path(g)) if r['role']==role] for g in range(4)]
    models = []
    for rows in groups:
        first = rows[0]
        models.append(fit.fit.identify(fit.fit.camera.observe(first['trace'],0,2.,0.),first.get('delay_ms',50.)))
    records = []
    for g,rows in enumerate(groups):
        params = dict(local=models[g],rotated=models[(g+2)%4])
        for r in rows[1:]:
            trace = r['trace']
            rec = dict(seed=r['seed'],values={})
            for j,v in enumerate(trace):
                e,a = v['effect'],v['readout']
                if not a or v['stopped'] or not 2<a['h']<=5:
                    continue
                if not ((e['n']==1 and e['cue']) or (e['n']==2 and not e['cue'])):
                    continue
                rec.update(i=v['i'],values=margin(trace[:j+1],np.array(r['prefix']['origin'][1:4]),params))
                rec['values']['duration'] = (e['cue']['rise'] if e['cue'] else -e['request']['incoming'])
                break
            if r['level'] is None:
                assert not rec['values']
                continue
            if rec['values'] and len(r['contacts'])>=3:
                rec['lead'] = 1000*(r['contacts'][2]['time']-rec['i']/30)
            records.append(rec)
    return records


def order(rows,key,outcome):
    pairs = [(a,b) for a in rows for b in rows if a[outcome]<b[outcome]]
    return mean(.5+.5*float(np.sign(b['values'][key]-a['values'][key])) for a,b in pairs) if pairs else None


def grade(rows):
    v = [r for r in rows if r.get('lead',0)>0]
    out = {}
    for k in v[0]['values']:
        entry = dict(slow_order=order(v,k,'fast'),support_order=order(v,k,'support'))
        if k!='duration':
            entry.update(mae=mean(abs(r['values'][k]-r['third']) for r in v),
                         flagged=[r['seed'] for r in v if r['values'][k]<50],
                         false=[r['seed'] for r in v if r['values'][k]<50 and r['fast']])
        out[k] = entry
    return dict(n=len(rows),read=sum(bool(r['values']) for r in rows),scored=len(v),
                slow=[r['seed'] for r in v if not r['fast']],metrics=out)


def main():
    begin = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md'}
    for m in (check,window,movement):
        ref = load(m.ROOT/'results.json',files)
        files.update(map(Path,ref['pins']))
    actual = {r['seed']:r for r in json.loads((window.ROOT/'results.json').read_text())['rows']}
    data = {}
    for m,k in ((fit.base.source,'nearest'),(fit.base,'startup')):
        rows = predict(m,k)
        for r in rows:
            if r.get('lead',0)>0:
                label = actual[r['seed']]
                r.update(third=label['third'],fast=int(label['third']>50),support=label['support'])
        data[m.ROOT.name] = rows
    parts = {k:grade(v) for k,v in data.items()}
    result = dict(data=data,parts=parts,cpu=process_time()-begin,pins={str(p):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    for k,v in parts.items():
        print(k,v)
    print(result['cpu'])


if __name__=='__main__':
    main()
