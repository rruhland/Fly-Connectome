"""CL892. Is nominal-height uncertainty explained by the movement in progress?"""
from pathlib import Path
import json
from time import process_time

import numpy as np

from . import rebound_power_score as source, stop_forecast_score as body
from .rebound_power_score import job, base, donor

ROOT = Path('artifacts/cl892_moving_deadline')
LEVER = np.array(source.LEVER)*.001
METHODS = ('original','present','pending','fixed','reverse','bias')


def displacement(history,w,h):
    # history[j,0] was issued one read ago. Only its remaining taps can contribute.
    return np.interp(h,np.arange(16),np.r_[0.,body.queued(history,w)@LEVER])


def propose(trace,origin,fixed):
    u = np.array([t['issued'][1:4] for t in trace])
    dif = np.diff(u,axis=0,prepend=u[:1])
    seen = set()
    for i,t in enumerate(trace):
        e = t['effect']
        j = e['n']+1
        note = t['readout']
        if j not in (2,3) or j in seen or not note or e['cue'] or not e['request']:
            continue
        now = t['obs']['now']
        h = note['h']
        dt = e['request']['time']+trace[0]['obs']['now']-now
        assert t['started'] and not t['stopped'] and abs(h-30*dt)<1.e-9 and i>=8
        speed = -e['request']['incoming']
        assert speed>0
        w = np.array(note['weights'])
        history = dif[i-8:i][::-1].T
        z = (np.array(t['encoder'])-origin[1:4])@LEVER
        delta = displacement(history,w,h)
        frozen = displacement(history,fixed,h)
        seen.add(j)
        yield dict(j=j,now=now,deadline=now+dt,speed=speed,z=z,shift=delta,
                   original=0.,present=-z/speed,pending=-(z+delta)/speed,
                   fixed=-(z+frozen)/speed, reverse=(z+delta)/speed)


def measure(rows):
    if not rows:
        return None
    groups = {}
    for r in rows:
        groups.setdefault(r['seed'],[]).append([1000*abs(r[k]-r['offset']) for k in METHODS])
    matrix = np.array([np.mean(v,axis=0) for v in groups.values()])
    best = matrix[:,0]-matrix[:,2]
    return dict(n=len(rows),drops=len(matrix),mae=dict(zip(METHODS,matrix.mean(0).tolist())),
                lead_ms=float(np.median([1000*(r['actual']-r['now']) for r in rows])),
                drop_best=float(np.delete(best,best.argmax()).mean()) if len(best)>1 else None,
                improved=int((best>0).sum()))


def score(rows):
    paired = [r for r in rows if 'actual' in r]
    for r in paired:
        r['bias'] = float(np.mean([s['offset'] for s in paired if s['j']==r['j'] and s['g']!=r['g']]))
    d = {k:measure([r for r in paired if r['j']==j]) for j,k in [(2,'second'),(3,'third')]}
    d['all'] = measure(paired)
    a = d['all']['mae']
    passed = d['second']['n']>=16 and a['pending']<min(a['present'],a['reverse'],.90*a['original'])
    return dict(d,passed=passed and d['all']['drop_best']>0)


def main():
    start = process_time()
    state = json.loads(donor.STATE.read_text())
    fixed = np.array(state['broad']['mean']).reshape(3,8)
    files = [Path(__file__),Path(source.__file__),Path(body.__file__),donor.STATE,
             ROOT/'PROTOCOL.md',job.ROOT/'results.json']
    rows = []
    for g in range(4):
        files.append(job.path(g))
        for row in body.study.read(job.path(g)):
            if row['role']!='plain':
                continue
            source.ref.source.posterior(row,'broad',state,True)
            for sample in propose(row['trace'], np.array(row['prefix']['origin']), fixed):
                j = sample['j']
                if len(row['contacts'])>=j:
                    actual = row['contacts'][j-1]['time']
                    sample.update(actual=actual,offset=actual-sample['deadline'])
                rows.append(dict(sample,g=g,seed=row['seed']))
    d = score(rows)
    print(d)
    d.update(rows=rows,hashes={str(p.resolve().relative_to(Path.cwd())):base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,separators=(',',':'),allow_nan=False)+'\n')
    print('CPU',process_time()-start)


if __name__=='__main__':
    main()
