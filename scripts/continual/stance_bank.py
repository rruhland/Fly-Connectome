"""CL1112. Keep distinct stroke solutions until a waiting posture is known."""
from pathlib import Path
from time import process_time
import sys
from unittest.mock import patch
import numpy as np
from . import early_motion as vision,free_stance as free
from .free_stance import model,fit,prior
from .reverse_trials import states,load,digest,worker,engine

ROOT = Path('artifacts/cl1112_shared_stance')


def choices(arm,shift,ref,cap,f,limits):
    last = {}
    residual = fit.residual
    def record(h,body,offset,start,*args):
        e = residual(h,body,offset,start,*args)
        last.update(h=h,initial=start,e=e)
        return e
    with patch.object(fit,'residual',record):
        report = model.solve(arm,shift,ref,cap,f,limits,'free')
    h,initial,e = last['h'],last['initial'],last['e']
    t,q,_,v = fit.endpoints(h,initial,cap,60*f[2])
    x = fit.target(f,h)[0]
    pose = arm.pose(q)
    sink = model.sink(pose[:,:3]+shift,pose[:,3:])
    err = np.column_stack([e,sink/.002,np.maximum(0.,.78-x[:,2])/.003,np.maximum(0.,7.-t[:,0])/.03])
    cost = np.square(err).sum(1)
    assert np.min(abs(cost-report['cost']))<1.e-8
    return np.column_stack([q-4*v,v,t,cost])


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1065_rotary_transfer as optical
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',optical.MODEL,engine.forecast.optics.gap.DATA,engine.motor.BANK}
    files.update(Path(m.__file__) for m in (vision,free,model,prior,model.teach,fit,model.teach.geometry,
                 model.teach.geometry.warning,engine,engine.motor,optical,states,states.capture))
    arm,shift = optical.Arm(),engine.load_shift()
    limits = engine.motor.Motor(False).limits[:,:5]
    cap = np.array(load(prior.ROOT/'results.json',files)['cap'])
    keys = {(r['id'],r['leg']):r for r in load(vision.ROOT/'results.json.gz',files)['result']['0']['rows']}
    batch = []
    for s,p,t,j,r,h in states.cases(slot,files):
        if not j:
            continue
        uid = p['card']['id']
        rec = keys[uid,j]
        f,ref = np.array(r['choice']['f']),np.array(h['ref'][:5])
        options = choices(arm,shift,ref,cap,f,limits)
        batch.append(dict(id=uid,game=int(s['index'][0]),leg=j,f=f.tolist(),ref=ref.tolist(),
                         lead=rec['lead'],key=rec['key'],options=options.tolist()))
    worker._write(ROOT/f'moves-{slot}.json.gz',dict(rows=batch,cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
