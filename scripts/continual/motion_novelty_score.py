"""CL1372. Independent histories with competing local and transferred forecasts."""
from hashlib import sha256
import gzip
from io import StringIO
import json
from pathlib import Path
import subprocess
from time import process_time
import numpy as np

from . import motion_novelty as study, rise_forecast_score as old
from .rise_forecast_score import ready,arc

ROOT = study.ROOT.relative_to(Path.cwd())
TEST = [*old.TEST,'cl1321_landing_bias','cl1358_coast_play/base']


def groups(name,files):
    for g in range(4):
        path = ROOT.parent/name/f'part-{g}.json.gz'
        files.add(path)
        role = 'nearest' if name.startswith('cl1321') else 'online'
        with gzip.open(path) as f:
            raw = [r for r in json.load(f) if r['level'] is not None and r['role']==role and r['offer']<8]
        assert len(raw)==8
        rows = []
        for r in raw:
            x = ready.simulated(r)
            obs = study.read(*arc.report.native(x))
            truth = dict(seed=r['seed'],g=g,offer=r['offer'],level=r['level'])
            if obs and len(r['contacts'])>=2:
                second = r['contacts'][1]
                truth.update(rise=second['rise']*1000,lead=1000*(second['time']+100-x['active'])-obs['at'])
            rows.append((obs,truth))
        yield rows


def replay(rows,bank):
    result = study.replay((r for r,_ in rows),bank)
    return [dict(t,**p) for (_,t),p in zip(rows,result,strict=True)]


def report(rows,target):
    d = old.score(rows,target)
    d['predicted'] = sum('forecast' in r for r in rows)
    d['transfer'] = float(np.mean([r['transfer'] for r in rows if 'transfer' in r])) if d['predicted'] else None
    d['late'] = sum(r.get('lead',1)<=0 for r in rows)
    if d.get('omit'):
        d['omit'] = d['omit']['adapt']
    return d


def main():
    start = process_time()
    src = old.ROOT/'results.json'
    reference = json.loads(src.read_text())
    files = {Path(__file__),Path(study.__file__),ROOT/'PROTOCOL.md',src,study.BANK,*map(Path,reference['pins'])}
    prior = study.reference([[x for x,_ in batch] for k in old.TRAIN for batch in groups(k,files)])
    prior.update(w=json.loads(old.MODEL.read_text())['w'])
    study.BANK.write_text(json.dumps(prior,allow_nan=False)+'\n')
    print('scale',prior['scale'],len(prior['motion']))
    blobs = [subprocess.check_output(['git','show',k]) for k in (arc.report.optics.DESK,arc.report.arm.logs.SOURCE)]
    assert [sha256(v).hexdigest() for v in blobs]==list(reference['blobs'].values())
    records = list(arc.report.paired(*(StringIO(b.decode('utf-8-sig')) for b in blobs)))
    histories,stats,streams = {},{},{}
    for lag in (10,40,70):
        streams[f'desk{lag}'] = [[(study.read(*r,lag),dict(seed=51+i,offer=i)) for i,r in enumerate(records)]]
    for k in TEST:
        streams[k] = list(groups(k,files))
    for k,v in streams.items():
        rows = histories[k] = [r for session in v for r in replay(session,prior)]
        target = 'observed' if k.startswith('desk') else 'rise'
        sets = dict(all=rows,first=[r for r in rows if not r['n']],later=[r for r in rows if r['n']])
        if target=='rise':
            sets['changed'] = [r for j,r in enumerate(rows) if r['offer'] and r['level']!=rows[j-1]['level']]
            sets['repeat'] = [r for j,r in enumerate(rows) if r['offer'] and r['level']==rows[j-1]['level']]
        info = stats[k] = {n:report(a,target) for n,a in sets.items()}
        print(k,info['all']['predicted'],round(info['all']['transfer'],3),info['later']['n'],
              {n:round(a,2) for n,a in info['later']['mae'].items() if n not in ('passive','constant','offset','cold')})
    returns = {}
    desk = streams['desk40'][0]
    for name in TEST:
        sim,real = [],[]
        for batch in streams[name]:
            sim.extend(replay(batch[:4]+desk+batch[4:],prior)[-4:])
            real.extend(replay(desk[:4]+batch+desk[4:],prior)[-4:])
        returns[name] = dict(sim=report(sim,'rise'),real=report(real,'observed'))
    d = dict(groups=histories,stats=stats,returns=returns,blobs=reference['blobs'],cpu=process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()
