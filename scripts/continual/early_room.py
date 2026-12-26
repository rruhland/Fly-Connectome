"""CL1457. Re-evaluate the direct motor after intervening on one pitch step."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import gradual_drive as drive, spin_prefix as source, signed_effect_score as prior

ROOT = Path('artifacts/cl1457_early_room')
DELTA = np.array([0,-1,1,-2,2,-4,4])
EVENTS = ('opening','brake','revision','rollover')


def play(r,event,change=DELTA):
    o = np.asarray(r['params'][111:114])
    body = np.asarray(r['response'])
    lo,hi = np.maximum(-34,-34-o),np.minimum(34,34-o)
    n = len(change)
    u = v = np.zeros((n,3))
    tape = np.broadcast_to(r['commands'][0],(n,len(r['commands'][0]),5)).copy()
    time,ratio = r['time'],.55
    at = None
    period = False
    for j in range(r['lock'],r['length']):
        updated = r['update'] and j>=r['update'][0]
        if updated:
            _,time,ratio = r['update']
        h = time-j
        if updated and h<=0:
            period = True
            a = (ratio-.64)/.10
            b = (r['incoming']-2.1)/.35
            first = max(r['update'][0],np.ceil(time))
            h += float(np.clip(np.dot(WEIGHTS['clock'],[1,a,b,a*b,a*a,time-first]),2,11))
        w = np.array(WEIGHTS['w'])[None] if period else drive.model.W
        d = drive.model.motor.change(w,h,ratio,r['incoming'],body,np.zeros(3),u,v) if h>=-10 else np.zeros_like(u)
        step = drive.model.demand(drive.fit.data.W,h,ratio,r['incoming'],.62,u,v,d)
        cap = 4 if period else 7
        step = np.clip(step,v-cap,v+cap)
        if at is None:
            brake = not updated and v[0].sum()!=0 and (step[0]-v[0])@v[0]<0
            fire = dict(opening=True,brake=brake,revision=updated,rollover=period)[event]
            if fire:
                at = j
                offset = change[:,None] if change.ndim==1 else change
                step = np.clip(step+offset,np.maximum(-8,v-cap),np.minimum(8,v+cap))
        y = np.clip(u+step,lo,hi)
        tape[:,j,1:4] = y+o
        v,u = y-u,y
    tape[:,r['length']:,1:4] = (u+o)[:,None]
    return tape,at


WEIGHTS = json.loads(drive.MODEL.read_text())


def measure(r,sim,event):
    u,at = play(r,event)
    np.testing.assert_array_equal(u[0],r['commands'][0],err_msg=str(r['seed']))
    origin = np.array(r['params'][110:115])
    assert np.max(abs(np.diff(u,axis=1)))<=8 and np.max(abs(u))<=34 and np.max(abs(u-origin))<=34
    assert (u[:,:at]==u[:1,:at]).all()
    out = sim(r['params'],u)
    np.testing.assert_allclose(out[0,out[0,:,3]>0],r['checks'][0],atol=1e-7,rtol=0)
    changes = u[:,at,1:4]-u[0,at,1:4] if at is not None else np.zeros((len(u),3))
    scores = [prior.run_length(h) for h in out]
    return dict(seed=r['seed'],offer=r['offer'],group=r['group'],time=at,delta=changes.tolist(),
                runs=scores,contacts=out[:,:4].tolist())


def summarize(rows):
    changes = np.array([r['delta'] for r in rows])
    move = (changes!=0).any(2)
    exact = (changes==DELTA[None,:,None]).all(2)
    h = np.array([r['contacts'] for r in rows])
    runs = np.array([r['runs'] for r in rows])
    diff = runs-runs[:,:1]
    def both(x):
        return (x[:,1::2]&x[:,2::2]).sum(0).tolist()
    return dict(at=sum(r['time'] is not None for r in rows),moves=move.sum(0).tolist(),both=both(move),
                exact=both(exact),total=runs.sum(0).tolist(),gain=(diff>0).sum(0).tolist(),
                loss=(diff<0).sum(0).tolist(),pairs=(runs>=2).sum(0).tolist(),
                missed_second=((runs==0)&(runs[:,:1]>0)).sum(0).tolist(),
                third_speed=(1000*h[:,:,2,0]).mean(0).tolist(),third_rise=(1000*h[:,:,2,1]).mean(0).tolist(),
                best=int(runs.max(1).sum()),best_one=int(runs[:,:3].max(1).sum()),
                saved=[r['seed'] for r,z in zip(rows,diff) if z.max()>0])


def main():
    start = process_time()
    src = prior.ROOT/'results.json'
    files = {Path(__file__),ROOT/'PROTOCOL.md',src,drive.MODEL,
             *map(Path,json.loads(src.read_text())['pins']),*map(Path,WEIGHTS['pins'])}
    sets = {}
    with drive.fork.runtime() as sim:
        for panel in source.HISTORIES:
            data = json.loads((source.ROOT/(panel+'.json')).read_text())['rows']
            sets[panel] = {}
            for event in EVENTS:
                rows = [measure(r,sim,event) for r in data]
                s = summarize(rows)
                print(panel,event,s['at'],s['both'],s['total'],s['best'],s['saved'],flush=True)
                sets[panel][event] = dict(stats=s,rows=rows)
    results = dict(delta=DELTA.tolist(),panels=sets,cpu=process_time()-start,
                   pins={str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files})
    (ROOT/'results.json').write_text(json.dumps(results,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
