"""CL1371. Score predictions before adapting, with hidden labels only for evaluation."""
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess
from time import process_time

import numpy as np
from . import rise_forecast as model, ready_report_score as ready
from .rise_forecast import ROOT,MODEL,arc

TRAIN = ['cl1272_elbow_play','cl1339_short_follow/initial','cl1336_changing_arm/initial']
TEST = ['cl1296_sliding_switch','cl1327_uncertain_drop/learned','cl1343_hand_release/online/initial',
        'cl1368_surface_feedback/online']


def panel(label,files):
    for g in range(4):
        path = ROOT.parent/label/f'part-{g}.json.gz'
        files.add(path)
        with gzip.open(path) as f:
            group = [r for r in json.load(f) if r['role']=='online' and r['level'] is not None and r['offer']<8]
        assert len(group)==8
        inputs,truth = [],[]
        for r in group:
            x = ready.simulated(r)
            obs = model.record(*arc.report.native(x))
            inputs.append(obs)
            second = r['contacts'][1] if len(r['contacts'])>1 else None
            info = dict(seed=r['seed'],group=g,offer=r['offer'],level=r['level'])
            if second and obs:
                info.update(rise=second['rise']*1000,lead=1000*(second['time']-x['active']+100)-obs['at'])
            truth.append(info)
        yield inputs,truth


def score(rows,target):
    valid = [r for r in rows if r.get(target) is not None and r.get('lead',1)>0]
    d = dict(n=len(valid),offers=len(rows))
    if valid:
        errors = {k:np.array([abs(r[target]-r['forecast'][k]) for r in valid]) for k in valid[0]['forecast']}
        d['mae'] = {k:float(a.mean()) for k,a in errors.items()}
        d['omit'] = {k:{j:float((b-a).sum()-(b-a).max()) for j,b in errors.items()}
                     for k,a in errors.items()}
    return d


def main():
    start = process_time()
    src = ROOT.parent/'cl1348_arc_crossing/results.json'
    old = json.loads(src.read_text())
    files = {Path(__file__),Path(model.__file__),ROOT/'PROTOCOL.md',src,*map(Path,old['pins'])}
    samples = [r for label in TRAIN for inputs,_ in panel(label,files)
               for r in inputs if r and r['label'] is not None]
    x = np.array([r['x'] for r in samples])
    y = np.array([r['label'] for r in samples])
    w = np.linalg.solve(x.T@x+4*np.eye(x.shape[1]),x.T@(y-model.CENTER))
    MODEL.write_text(json.dumps(dict(w=w.tolist(),panels=TRAIN,n=len(y)),allow_nan=False)+'\n')
    files.add(MODEL)
    blobs = [subprocess.check_output(['git','show',k]) for k in (arc.report.optics.DESK,arc.report.arm.logs.SOURCE)]
    assert [sha256(v).hexdigest() for v in blobs]==list(old['blobs'].values())
    records = list(arc.report.paired(*(StringIO(b.decode('utf-8-sig')) for b in blobs)))
    histories = {}
    for lag in (10,40,70):
        histories[f'desk{lag}'] = list(model.review([model.record(*r,lag) for r in records],w))
    for label in TEST:
        rows = histories[label] = []
        for inputs,truth in panel(label,files):
            for t,out in zip(truth,model.review(inputs,w),strict=True):
                rows.append(dict(t,**out))
    stats = {}
    for key,rows in histories.items():
        target = 'observed' if key.startswith('desk') else 'rise'
        sets = dict(all=rows,first=[r for r in rows if not r['n']],later=[r for r in rows if r['n']])
        if target=='rise':
            sets.update(turn=[r for i,r in enumerate(rows) if r['offer'] and r['level']!=rows[i-1]['level']],
                        repeat=[r for i,r in enumerate(rows) if r['offer'] and r['level']==rows[i-1]['level']],
                        early=[r for r in rows if r.get('lead',0)>=100])
        info = stats[key] = {k:score(v,target) for k,v in sets.items()}
        info['predicted'] = sum('forecast' in r for r in rows)
        info['lessons'] = sum(r.get('observed') is not None for r in rows)
        info['late'] = sum(r.get('lead',1)<=0 for r in rows)
        print(key,info['predicted'],info['lessons'],info['late'],info['later']['n'],
              {k:round(v,2) for k,v in info['later'].get('mae',{}).items()})
    d = dict(groups=histories,stats=stats,blobs=old['blobs'],cpu=process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()
