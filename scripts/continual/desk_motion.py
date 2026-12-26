"""CL1323. Recorded early travel vs the active simulated learner."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from statistics import median
import subprocess
from time import process_time
from unittest.mock import patch

import numpy as np

from . import desk_coverage as cover, hold_forecast as logs, opening_replay as tangent
from . import landing_bias as run, sliding_impact as fork

ROOT = Path('artifacts/cl1323_desk_motion')
DATA = ROOT/'results.json'


def capture(g):
    reader = fork.sim.base.sim.play
    original = reader.read

    def read(path):
        # Fast capture uses the 'online' tag for the elbow-shaped actuator.
        return [dict(r,role='online') for r in original(path) if r['role']=='nearest']

    with (patch.object(fork,'run',run),patch.object(run,'FRICTION',run.prior.prior.FRICTION,create=True),
          patch.object(reader,'read',read)):
        return fork.capture(g)


def travel(t,u,q):
    assert t[0]==0 and t[-1]>=200 and np.all(np.diff(t)>0)
    out = dict(first=float(np.max(abs(u[0]))/fork.sim.STEP))
    for name,values in [('requested',u),('encoder',q-q[0])]:
        for ms in (100,200):
            out[name+str(ms)] = float(np.interp(ms,t,values@tangent.LEVER))
    return out


def compare(raw,real,recording):
    optics = cover.examine(real,raw)
    desk = {int(key):travel(*map(np.asarray,zip(*v))) for key,v in logs.read(StringIO(recording))
            if int(key) in real}
    sim = {}
    for r in raw:
        active = [t for t in r['trace'] if t['started']]
        sim[r['seed']] = travel(np.arange(len(active))*1000/30,
            np.array([t['issued'][1:4] for t in active])-r['prefix']['origin'][1:4],
            np.array([t['encoder'] for t in active]))
    links = {i:[j for j in row['matches'] if abs(sim[j]['encoder200']-desk[i]['encoder200'])<=5]
             for i,row in optics['standard']['links'].items()}
    medians = {label:{k:median(row[k] for row in table.values()) for k in desk[51]}
               for label,table in [('desk',desk),('sim',sim)]}
    return dict(optics=optics,desk=desk,sim=sim,linked=links,medians=medians)


def main():
    start = process_time()
    with ProcessPoolExecutor(4) as pool:
        packs,cpu = zip(*pool.map(capture,range(4)))
    rows = sum(packs,[])
    with fork.runtime() as simulate:
        audit = fork.verify(simulate,rows)
    raw = [r for g in range(4) for r in run.play.sim.play.read(run.path(g))
           if r['role']=='nearest' and r['offer']<8]
    for r,record in zip(rows,raw,strict=True):
        assert r['seed']==record['seed']
        r['panel'] = 'nearest'
        v = record['trace'][r['cut']:][:r['length']]
        t = v[0]
        r['h'] = 30*(t['opening']['time']-.5-t['obs']['now'])
        r['ratio'] = t['opening']['ratio']
        r['response'] = [sum(w[:3]) for w in t['readout']['weights']]
        r['effects'] = [a['effect'] for a in v]
    vid = subprocess.check_output(['git','show',cover.lens.DESK])
    recording = logs.recorded()
    stats = compare(raw,cover.physical(vid),recording)
    sources = [run.ROOT/'results.json',ROOT.parent/'cl1317_momentum/starts.json']
    files = {*sources,ROOT/'PROTOCOL.md',*(Path(m.__file__) for m in (cover,cover.lens,logs,tangent)),
             *(Path(p) for src in sources for p in json.loads(src.read_text())['pins']),
             *(run.path(g) for g in range(4)),Path(__file__)}
    d = dict(audit=audit,rows=rows,cpu=process_time()-start+sum(cpu),stats=stats,
             recordings={cover.lens.DESK:sha256(vid).hexdigest(),logs.SOURCE:sha256(recording.encode()).hexdigest()},
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    DATA.write_text(json.dumps(d,allow_nan=False)+'\n')
    print(audit,d['cpu'],stats['medians'],stats['linked'])


if __name__=='__main__':
    main()
