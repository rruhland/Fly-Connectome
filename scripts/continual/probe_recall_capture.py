"""CL391. Supply only measured probe responses from separate native calibration."""
from pathlib import Path
import os
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import probe_recall as agent,earned_vote_trials as archive, motor_dictionary_fit as fit
from .motor_dictionary_fit import source,_read,_write,digest

ROOT = Path('artifacts/cl391_probe_recall')


def population(slot,files):
    path = source.ROOT/'results.json'
    files.add(path)
    banned = set(_read(path)['launches'])|{5566}
    return [(i,r,s) for i,r,s in archive.inputs(files,slot,set()) if r['id'] not in banned]


def change(slot,index):
    sign = ((1,-1)[slot],0,(-1,1)[slot])[(index//2)%3]
    if sign==0:
        return 0,np.eye(5)
    m = np.diag(1.+sign*np.array([.15,-.10,.12,-.07,.09])+.025*np.sin(index+np.arange(5)))
    m[[0,3,4,1,2],[3,2,1,4,0]] = sign*np.array([.27,.19,-.24,-.26,.16])
    return sign,m


def short_commands():
    u = np.zeros((45,5))
    u[0] = first
    u[4] = -first
    return u


first = source.probe.commands()[0].copy()


def run(slot):
    sys.setrecursionlimit(6000)
    os.sched_setaffinity(0,{sorted(os.sched_getaffinity(0))[slot]})
    from . import unassisted as game
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    from scripts.experimental import tt29_arm_clearance as clearance
    start = process_time()
    path = source.ROOT/'results.json'
    d = _read(path)
    files = {Path(__file__),ROOT/'PROTOCOL.md',path,Path(fit.__file__),Path(game.__file__),Path(archive.__file__),
             *map(Path,d['pins'])}
    assert all(digest(k)==v for k,v in d['pins'].items())
    idle = np.array(d['rows']['idle']['counts'][-1])
    p = _read(source.HISTORY)['games'][0]['points'][0]
    ready = _read(w.G.S.C.NEAR.source.PLAN)['ready']
    limits = np.load(game.motor.BANK)['limits'][:,:5]
    rows = []
    with (game.cap.opening.live.base.stand.arena_context(),w.G.S.C.speed.fast_court(),
          w.W.court(ready) as (a,cad),patch.object(w.N,'S',far),w.N.course(a),
          w.G.S.C.NEAR.local.partner.enabled([])):
        game.cap.opening.geometry(a.model,'stock')
        a.max_steps = 1000000
        guard = clearance.ArmClearance(cad.model)
        assert cad.model.geom('cl026_support').id in guard.second
        for i,(_,r,_) in enumerate(population(slot,files)):
            sign,m = change(slot,i)
            def record():
                v = source.capture(a,guard,w.W.motor.MP.FAR_COMMAND,p,np.asarray(ready[:5]),limits,m,False)
                v['drift'] = int(abs(v['counts'][-1]-idle).max())
                assert not v['clipped'] and not v['violations'] and v['drift']<=2,(i,v['drift'],v['clipped'])
                return v
            long = record()
            with patch.object(source.probe,'commands',short_commands):
                short = record()
            assert long['counts'][:5]==short['counts'][:5]
            rows.append(dict(id=r['id'],sign=sign,actual=m.tolist(),long=long,short=short))
    _write(ROOT/f'capture-{slot}.json.gz',dict(rows=rows,cpu=process_time()-start,
             pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    print(slot,len(rows),flush=True)


if __name__=='__main__':
    run(int(sys.argv[1]))
