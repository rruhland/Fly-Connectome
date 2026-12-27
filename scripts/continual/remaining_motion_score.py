"""CL1712. Fixed-history, prospective checks on public and simulated receipts."""
import gzip
import json
from io import StringIO
from pathlib import Path
from hashlib import sha256
from time import process_time

import numpy as np

from . import remaining_motion as source, arm_profile
from .arm_profile import logs
from .plant_switch import path,src

ROOT = Path('artifacts/cl1712_remaining_motion')
MODES = ('all','frozen','cold','table','zero','unexplained','holds')


def trials(records,warm):
    ref = logs.replay(records,warm)
    look = {(r['id'],r['at']):r for r in ref['rows']}
    prior = json.loads(arm_profile.PRIOR.read_bytes())['broad']['mean']
    group = {k:source.Remaining(np.zeros(24) if k=='zero' else prior,
             k if k in ('unexplained','holds') else 'all') for k in MODES}
    rows = []
    for j,(key,tape) in enumerate(records):
        for model in group.values():
            model.reset()
        pending = {}
        for i,(t,u,q) in enumerate(tape):
            if i-3 in pending:
                at,angles,forecast = pending.pop(i-3)
                if j>=warm and len({tuple(x[1]) for x in tape[i-4:i]})==1:
                    truth = np.array([x[2] for x in tape[i-2:i+1]])-angles
                    peak = float(abs(truth).max())
                    r = look.pop((key,at))
                    assert abs(peak-r['travel'])<1.e-10
                    near = r['forecast']['online']
                    rows.append(dict(key=key,index=j,i=i-3,at=at,dt=t-at,
                                peak=peak,truth=truth.tolist(),pred={k:a.tolist() for k,a in forecast.items()},
                                travel=dict(neighbors=near['travel'],**{k:float(abs(v).max()) for k,v in forecast.items()}),
                                prob=near['probability']))
            pred = {}
            for k,model in group.items():
                update = not (k=='table' or k=='cold' and j<warm or k=='frozen' and j>=warm)
                pred[k] = model.read(q,update)
                model.write(u)
            if i:
                pending[i] = t,q,pred
    assert not look
    return rows


def summary(rows):
    y = np.array([r['peak'] for r in rows])
    event = y>=logs.THRESHOLD
    results = {}
    for k in (*MODES,'neighbors'):
        p = np.array([r['travel'][k] for r in rows])
        d = abs(p-y)
        mask = p>=logs.THRESHOLD if k!='neighbors' else np.array([r['prob']>=.5 for r in rows])
        item = dict(mae=float(d.mean()),miss=int(sum(event&~mask)),false=int(sum(~event&mask)),
                    tail=float(d.max()),material=float(d[event].mean()) if event.any() else None)
        if k in MODES:
            item['signed'] = float(np.abs([np.subtract(r['truth'],r['pred'][k]) for r in rows]).mean())
        results[k] = item
    return dict(n=len(rows),events=int(event.sum()),duration=np.percentile([r['dt'] for r in rows],[0,50,100]).tolist(),
                by=results)


def stage(rows):
    s = summary(rows)
    by = {g:summary([r for r in rows if r['group']==g]) for g in sorted({r['group'] for r in rows})}
    s['groups'] = by
    s['omit'] = {}
    for k in (*MODES,'neighbors'):
        delta = [v['by'][k]['mae']-v['by']['all']['mae'] for v in by.values()]
        s['omit'][k] = float(np.mean(sorted(delta)[:-1]))
    print(s['n'],s['events'],{k:round(x['mae'],4) for k,x in s['by'].items()})
    return s


def simulation(g,files):
    file = path(g,'prior')
    files.append(file)
    records = []
    for r in json.loads(gzip.decompress(file.read_bytes()))[:-1]:
        active = [x for x in r['trace'] if x['started']]
        q0 = active[0]['encoder']
        start = r['prefix']['origin'][1:4]
        tape = [(1000*x['obs']['now'],tuple(np.subtract(x['issued'][1:4],start).tolist()),
                 tuple(np.subtract(x['encoder'],q0).tolist())) for x in active]
        records.append((str(r['seed']),tape))
    return [r|{'group':g} for r in trials(records,2)]


def main():
    t = process_time()
    files = [ROOT/'PROTOCOL.md',Path(__file__),Path(source.__file__),Path(arm_profile.__file__),
             Path(logs.__file__),arm_profile.PRIOR,Path(__file__).with_name('plant_switch.py')]
    raw = logs.recorded()
    real = list(logs.read(StringIO(raw)))
    desk = [r|{'group':r['key']} for r in trials(real,10)]
    assert len(desk)==37
    sim = sum((simulation(g,files) for g in range(4)),[])
    scores = {k:stage(rows) for k,rows in [('desk',desk),('sim',sim),
                  ('changed',[r for r in sim if r['index']<4]),('restored',[r for r in sim if r['index']>=4])]}
    with (ROOT/'results.json.gz').open('xb') as f:
        d = dict(desk=desk,sim=sim,scores=scores,pins=src.pins(files),cpu=process_time()-t,
                 git={logs.SOURCE:sha256(raw.encode()).hexdigest()})
        f.write(gzip.compress(json.dumps(d,allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main()
