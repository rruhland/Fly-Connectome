"""CL171. Native diagnostics only. No estimates or targets for deployed control."""
from collections import Counter
from pathlib import Path
from time import process_time
import numpy as np
from . import pan_authority as job,exit_signal as flight
from .pan_authority import ROOT,DATA,prev,digest,_write
from .exit_signal import _read

GRID = [.3,.6,.9,1.2]


def projection(exit,spin,drag,lift,forward=0.,up=0.,center=False):
    x,y,z = exit[5:8].tolist()
    u,v,w = exit[2:5].tolist()
    v += forward
    w += up
    if v<=0.:
        return 'back'
    if center:
        u = -x*v/(.685-y)
    return flight.kind(flight.project((x,y,z,u,v,w),spin,drag,lift))


def opportunities(exits,spin,drag,lift,center=False):
    counts = np.zeros((5,5),int)
    which = Counter()
    for e,s in zip(exits,spin,strict=True):
        ok = np.array([[projection(e,s,drag,lift,y,z,center)=='in' for z in [0.]+GRID] for y in [0.]+GRID])
        counts += ok
        for name,flag in [('forward',ok[1:,0].any()),('up',ok[0,1:].any()),
                         ('joint',ok[1:,1:].any()),('any',ok.any()),('unmodified',ok[0,0])]:
            which[name] += int(flag)
    return dict(n=len(exits),counts=counts.tolist(),**which)


def grade(d,b,idx,obs,spin):
    assert np.all(obs[:,:,11:13]==obs[0,0,11:13])
    drag,lift = obs[0,0,11:13]
    e = d['exit'][idx,1]
    legal = d['outcome'][idx,1,0]
    def predict(s):
        pred = [projection(v,h,drag,lift) for v,h in zip(e,s,strict=True)]
        return dict(classes=dict(Counter(pred)),correct=int(((np.array(pred)=='in')==legal).sum()))
    bad = ~legal&(e[:,3]>0.)
    def test(scale=1.,center=False):
        return opportunities(e[bad],spin[bad,0],scale*drag,lift,center)
    def med(x):
        return np.median(x,axis=0).tolist()
    def dynamics(j):
        v,pos,ref,command,force,low,high,limit,*_ = obs[:,j].T
        role = (1,3)[j]
        a = d['approach'][idx,role]
        pre = d['pre'][idx,role]
        n = a[:,7:10]*np.sign(a[:,8:9])
        scheduled = (LEAD-b['start_pad'][idx])+d['clock'][idx,role]
        side = np.sign(d['q'][idx,role,0])
        aligned = v*side/limit
        return dict(speed=med(v*side),near_limit=int((aligned>=.90).sum()),
                    fraction=med(aligned),reference=med(command*side),tracking=med((ref-pos)*side),
                    force_limit=int(np.isclose(force,np.where(side>0,high,low),atol=1.e-7).sum()),
                    stopped=int(np.isclose(command,0.).sum()),early=int((60*a[:,0]<scheduled-1).sum()),
                    late=int((60*a[:,0]>scheduled+1).sum()),clock=med(60*a[:,0]-scheduled),
                    normal_speed=med((pre[:,6:9]*n).sum(1)),center_forward=med(pre[:,13]),
                    surface_forward=med(pre[:,7]),exit_forward=med(d['exit'][idx,role,3]))
    p = d['pre'][idx]
    speed = abs(obs[:,:,0])
    return dict(n=len(idx),legal=int(legal.sum()),no_load=med(obs[:,0,7]),drag=drag,lift=lift,
                pan=dynamics(0),drive=dynamics(1),unchanged=int((speed[:,0]==speed[:,1]).sum()),
                speed_change=med(speed[:,1]-speed[:,0]),surface_change=med(p[:,3,7]-p[:,1,7]),
                flight=predict(spin[:,0]),no_spin=predict(spin[:,0]*0),
                nominal=test(),center=test(center=True),less_drag=test(.9),more_drag=test(1.1))


LEAD = job.LEAD


def report():
    meta = ROOT/'checks.json'
    rec = _read(meta)
    assert all(digest(f)==v for f,v in rec['pins'].items())
    d,b,_,files = prev.study.load(prev.job)
    start = process_time()
    with np.load(DATA) as f:
        idx,obs,spin = f['index'],f['obs'],f['spin']
    pieces = []
    for panel in (0,1):
        m = d['panel'][idx]==panel
        pieces.append(grade(d,b,idx[m],obs[m],spin[m]))
    reliable = sum(p['flight']['correct'] for p in pieces)>=26
    forward = reliable and all(2*p['nominal']['forward']>=p['nominal']['n'] for p in pieces)
    ceiling = all(2*p['pan']['near_limit']>=p['n'] for p in pieces)
    files.update([Path(__file__),meta,DATA,Path(job.__file__),Path(flight.__file__)])
    return dict(groups=pieces,reliable=reliable,forward=forward,ceiling=ceiling,
                cpu=rec['cpu']+process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['reliable'],r['forward'],r['ceiling'],r['cpu'])
    for p in r['groups']:
        print({k:v for k,v in p.items() if k not in ('nominal','center','less_drag','more_drag')})
        for k in ('nominal','center','less_drag','more_drag'):
            print(k,{a:b for a,b in p[k].items() if a!='counts'})
