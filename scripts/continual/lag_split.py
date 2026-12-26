"""CL1302. Isolate the optical effect of compliance without changing any command."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import process_time
from unittest.mock import patch

from . import ready_lag_score as audit,sliding_impact as fork
from .desk_cameras import Sensor

ROOT = Path('artifacts/cl1302_lag_split')
SOURCE = audit.ROOT/'results.json'
NAMES = ('detected','projected','rigid')


def worker(g):
    start = process_time()
    model = audit.replay.export()
    rows = [r for r in fork.sim.base.sim.play.read(fork.run.path(g)) if r['role']=='online' and r['level']]
    out = []
    advance = fork.run.Ball.advance
    def replay(w,i,steps):
        advance(w,i,steps)
        if i!=59 or w.kind!='drop':
            return
        r = rows[len(out)]
        assert r['contacts']==w.hits
        data = audit.replay.convert(r)
        age = audit.drop_start.SIDE[g][int(1<=r['offer']<5)]
        sensor = Sensor(age=age*.001)
        cam = w.rig.table()
        record = dict(seed=r['seed'],age=age,group=g)
        for key in NAMES:
            trial = deepcopy(data)
            if key!='detected':
                for mark,d in zip(trial['marks'],r['detections'],strict=True):
                    if not mark[0]:
                        continue
                    frames = [w.sample(t) for t in sensor.exposure(d['gate']['stamp'])]
                    pos = [f.base if key=='rigid' else w.rig.face(f) for f in frames]
                    mark[0] = cam.project(pos).mean(axis=0).tolist()
            record[key] = audit.trial.measure(trial,model['lever'])
        out.append(record)
    with patch.object(fork.run.Ball,'advance',replay),patch.object(fork.sim,'perturb',lambda *_:()):
        fork.capture(g)
    assert len(out)==8
    return out,process_time()-start


def main():
    with ProcessPoolExecutor(4) as pool:
        parts,cpu = zip(*pool.map(worker,range(4)))
    rows = sum(parts,[])
    valid = [r for r in rows if all(r[k] for k in NAMES)]
    stats = {}
    for k in NAMES:
        errors = [r[k]['ms']-r['age'] for r in valid]
        stats[k] = dict(n=len(valid),mae=mean(map(abs,errors)),bias=mean(errors),
                        missing=[r['seed'] for r in rows if not r[k]],
                        rooms=[mean(r[k]['ms']-r['age'] for r in valid if r['group']==g) for g in range(4)])
    src = fork.ROOT/'results.json'
    files = {Path(__file__),Path(audit.__file__),ROOT/'PROTOCOL.md',src,SOURCE,
             *map(Path,json.loads(src.read_text())['pins']),*map(Path,json.loads(SOURCE.read_text())['pins'])}
    result = dict(rows=rows,stats=stats,cpu=sum(cpu),
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(stats,sum(cpu))


if __name__=='__main__':
    main()
