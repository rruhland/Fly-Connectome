"""CL1255. Move a visual predictor from simulated play to saved optical traces."""
from hashlib import sha256
import gzip
from io import StringIO
import json
from pathlib import Path
import subprocess
from time import process_time

import numpy as np
from . import camera_future as model,desk_landmarks as data,return_track

ROOT = Path('artifacts/cl1255_camera_future')
SOURCE = ROOT.parent/'cl1251_clip_play'
PANEL = ROOT.parent/'cl1253_drop_start'


def simulation(path,role):
    for r in json.load(gzip.open(path)):
        if r['role']==role and r['offer']<8:
            yield str(r['seed']),data.sim_marks(r['detections'])


def score(records):
    def summarize(subset):
        rows = [r for d in subset for r in d['rows']]
        mae = model.summary(rows)
        gain = {}
        for k in ('frozen','reset','cold'):
            def margin(r,j):
                y = r['target'][j]
                return abs(r['pred'][k][j]-y)-abs(r['pred']['online'][j]-y)
            s = []
            for j in range(2):
                by_id = [sum(margin(r,j) for r in d['rows']) for d in subset if d['rows']]
                if by_id:
                    s.append(dict(better=sum(v>1.e-9 for v in by_id),worse=sum(v< -1.e-9 for v in by_id),
                                  outside=sum(by_id)-max(by_id)))
            gain[k] = s
        return dict(n=len(rows),offered=sum(r['offered'] for r in subset),mae=mae,gain=gain)
    return dict(first=summarize([r for r in records if not r['ordinal']]),
                later=summarize([r for r in records if r['ordinal']]),all=summarize(records))


def main():
    start = process_time()
    files = {Path(__file__),Path(model.__file__),Path(return_track.__file__),Path(data.__file__),ROOT/'PROTOCOL.md'}
    fit = model.Fit()
    for g in range(4):
        path = SOURCE/f'part-{g}.json.gz'
        files.add(path)
        player = model.Learner(np.zeros((model.DIM,2)))
        player.online = fit
        assert len(list(model.replay(simulation(path,'online'),player)))==8
    weights = fit.weights()
    model.WEIGHTS.write_text(json.dumps(dict(weights=weights.tolist(),n=fit.n),allow_nan=False)+'\n')
    files.add(model.WEIGHTS)
    sim = []
    for g in range(4):
        path = PANEL/f'part-{g}.json.gz'
        files.add(path)
        sim.extend(dict(r,ordinal=i) for i,r in enumerate(model.replay(simulation(path,'balanced'),model.Learner(weights))))
    assert len(sim)==32
    raw = subprocess.check_output(['git','show',data.DESK])
    desk = [dict(r,ordinal=i) for i,r in enumerate(model.review(StringIO(raw.decode('utf-8-sig'))))]
    assert len(desk)==8
    records = dict(sim=sim,desk=desk)
    for panel in records.values():
        for r in panel:
            assert len({v['frame'] for v in r['rows']})==len(r['rows'])
            for v in r['rows']:
                assert v['received']>=v['frame'] and abs(v['frame']-v['at']-100.)<=20.+1.e-9
                if not r['prior']:
                    assert v['pred']['online']==v['pred']['reset']
    stats = {k:score(rows) for k,rows in records.items()}
    result = dict(stats=stats,records=records,source=data.DESK,sha256=sha256(raw).hexdigest(),
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files},
                  cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(fit.n,result['cpu'])
    for k,v in stats.items():
        for b,s in v.items():
            print(k,b,s['n'],s['offered'],{n:[round(a,3) for a in t] for n,t in s['mae'].items()})


if __name__=='__main__':
    main()
