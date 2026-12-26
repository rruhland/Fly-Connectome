"""CL1463. Physical branches only. A forecast before activation is privileged."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import resource
import numpy as np
from . import early_room as archive, edge_axis, spin_ambiguity as spin
from .early_room import drive, WEIGHTS

ROOT = Path('artifacts/cl1463_lead_cost')
MENU = np.array([(0,0,0),*product(range(4),[1,2],range(-8,9,4))])


def play(r):
    o = np.asarray(r['params'][111:114])
    body = np.asarray(r['response'])
    lo,hi = np.maximum(-34,-34-o),np.minimum(34,34-o)
    start = r['lock']-MENU[:,0]
    assert start.min()>=0
    end = r['lock']+MENU[:,1]
    u = v = np.zeros((len(MENU),3))
    tape = np.tile(r['commands'][0],(len(MENU),1,1))
    time,ratio = r['time'],.55
    period = False
    for j in range(start.min(),r['length']):
        if r['update'] and j==r['update'][0]:
            _,time,ratio = r['update']
        h = time-j
        if r['update'] and j>=r['update'][0] and h<=0:
            period = True
            a = (ratio-.64)/.10
            b = (r['incoming']-2.1)/.35
            first = max(r['update'][0],np.ceil(time))
            h += float(np.clip(np.dot(WEIGHTS['clock'],[1,a,b,a*b,a*a,time-first]),2,11))
        w = np.array(WEIGHTS['w'])[None] if period else drive.model.W
        d = drive.model.motor.change(w,h,ratio,r['incoming'],body,np.zeros(3),u,v) if h>=-10 else np.zeros_like(u)
        step = drive.model.demand(drive.fit.data.W,h,ratio,r['incoming'],.62,u,v,d)
        step[j<end] = MENU[j<end,2:3]
        step[j<start] = 0
        cap = 4 if period else 7
        y = np.clip(u+np.clip(step,v-cap,v+cap),lo,hi)
        tape[:,j,1:4] = y+o
        v,u = y-u,y
    tape[:,r['length']:,1:4] = (u+o)[:,None]
    np.testing.assert_array_equal(tape[0],r['commands'][0])
    assert np.max(abs(np.diff(tape,axis=1)))<=8
    assert np.max(abs(tape))<=34 and np.max(abs(tape-r['params'][110:115]))<=34
    return tape


def measure(r,test,where):
    u = play(r)
    rows = []
    for k in (1,-1,0):
        p = np.array(r['params'])
        p[-4] *= k
        h,z = test(p,u),where(p,u)
        hit = h[:,1,3]>0
        assert (z[:,:2,3]>0).all()
        np.testing.assert_allclose(h[hit,1,2],spin.mm(z,1)[hit]/1000,rtol=0,atol=1e-7)
        if k==1:
            np.testing.assert_allclose(h[0,h[0,:,3]>0],r['checks'][0],rtol=0,atol=1e-7)
            first = h[:,0].copy()
        else:
            np.testing.assert_array_equal(first[:,[0,2,3,4]],h[:,0][:,[0,2,3,4]])
        rows.append(np.stack([spin.runs(h),hit,spin.mm(z,1),h[:,0,0]*1000,h[:,0,1]*1000,
                              1000*(z[:,1,3]-z[:,0,3]),h[:,1,0]*1000],axis=-1))
    return dict(seed=r['seed'],lock=r['lock'],branches=np.array(rows).tolist())


def stats(rows):
    run,touch,mm,speed,rise,flight,second = np.moveaxis(np.array([r['branches'] for r in rows]),-1,0)
    power = run>0
    shared = power[:,0]&power[:,1]
    def menu(x):
        return x.sum(0).astype(int).tolist()
    def med(x):
        return np.round(np.median(x,axis=0),2).tolist()
    def any_at(x):
        return [int(x[:,MENU[:,0]<=k].any(1).sum()) for k in range(4)]
    return dict(hits=menu(run),second=menu(power),contact=menu(touch),radius=med(mm),
                first_speed=med(speed[:,0]),rise=med(rise[:,0]),duration=med(flight),
                gains=menu(power&~power[:,:,:1]),losses=menu(~power&power[:,:,:1]),
                robust=menu(shared),lift=menu(speed[:,0]>=121),
                possible=dict(lift=any_at(speed[:,0]>=121),powered=any_at(power[:,0]),
                  both=any_at(shared),lift_and_power=any_at((speed[:,0]>=121)&power[:,0]),
                  lift_and_both=any_at((speed[:,0]>=121)&shared),
                  lift_and_still=any_at((speed[:,0]>=121)&power[:,2])))


def main():
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(archive.__file__),Path(spin.__file__),
             Path(edge_axis.__file__),drive.MODEL,Path(drive.fork.__file__),drive.fork.CONTACT,
             drive.fork.sim.CPP,*map(Path,WEIGHTS['pins'])}
    results = {}
    with drive.fork.runtime() as test,edge_axis.crossings() as where:
        for panel in spin.HISTORIES:
            path = spin.ROOT/(panel+'.json')
            files.add(path)
            rows = [measure(r,test,where) for r in json.loads(path.read_text())['rows']]
            s = stats(rows)
            print(panel,s['possible'],flush=True)
            results[panel] = dict(rows=rows,stats=s)
    pins = {str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in sorted(files)}
    cpu = sum(r.ru_utime+r.ru_stime for r in map(resource.getrusage,(resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN)))
    (ROOT/'results.json').write_text(json.dumps(dict(menu=MENU.tolist(),spin=[1,-1,0],
       results=results,cpu=cpu,pins=pins),allow_nan=False)+'\n')
    print(cpu)


if __name__=='__main__':
    main()
