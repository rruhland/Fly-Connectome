"""CL1468. Compare possible recovery timing under an identical first impulse."""
from hashlib import sha256
import json
from pathlib import Path
import resource
import numpy as np

from . import lead_cost as trial

ROOT = Path('artifacts/cl1468_flight_restoration')
OPTIONS = [(0,0)]+[(step,j) for step in (4,8) for j in range(14)]
OPENINGS = {'original':[0,0,0],'lift':[3,2,-8],'dip':[3,2,8]}


def recover(r,tape,lock):
    o = np.array(r['params'][111:114])
    lo,hi = np.maximum(-34,o-34),np.minimum(34,o+34)
    y = np.tile(tape,(len(OPTIONS),1,1))
    steps,cut = np.array(OPTIONS).T
    assert 2<=lock<r['length']
    for j in range(lock,r['length']):
        z = y[:,j-1,1:4]
        v = z-y[:,j-2,1:4]
        want = np.where(j-lock<cut,steps,-steps)[:,None]
        target = np.clip(z+np.clip(want,v-7,v+7),lo,hi)
        y[1:,j,1:4] = target[1:]
    y[:,r['length']:] = y[:,r['length']-1:r['length']]
    np.testing.assert_array_equal(y[0],tape)
    assert abs(np.diff(y,axis=1)).max()<=8 and abs(y).max()<=34 and abs(y-r['params'][110:115]).max()<=34
    return y


def compare(r,test):
    all_u = trial.play(r)
    result = {}
    for key,m in OPENINGS.items():
        tape = all_u[trial.MENU.tolist().index(m)]
        ref = test(r['params'],tape[None])[0,0]
        lock = max(r['lock']+2,int(np.ceil(30*ref[3]-r['params'][107]-1.e-8)))
        u = recover(r,tape,lock)
        outcomes = []
        for spin in (1,-1,0):
            p = np.array(r['params'])
            p[-4] *= spin
            h = test(p,u)
            np.testing.assert_array_equal(h[:,0][:,[0,2,3,4]],np.tile(ref[[0,2,3,4]],(len(u),1)))
            outcomes.append((trial.spin.runs(h)>0).astype(int).tolist())
        result[key] = dict(first=ref.tolist(),lock=lock,power=outcomes)
    return dict(seed=r['seed'],out=result)


def summarize(x,ref):
    hit = x.any(1)
    block = x[:,1:].reshape(len(x),2,-1)
    wide = (block[:,:,:-2]&block[:,:,1:-1]&block[:,:,2:]).any((1,2))
    totals = x.sum(0)
    j = 1+int(totals[1:].argmax())
    return dict(n=len(x),unchanged=int(x[:,0].sum()),possible=int(hit.sum()),
                gain=int((hit&~ref).sum()),loss=int((~hit&ref).sum()),
                three=int(wide.sum()),common=int(totals[j]),setting=OPTIONS[j],counts=totals.tolist())


def stats(rows):
    result = {}
    ref = np.array([r['out']['original']['power'] for r in rows],bool)
    for key in OPENINGS:
        entries = [r['out'][key] for r in rows]
        power = np.array([e['power'] for e in entries],bool)
        high = np.array([e['first'][0]>=.121 for e in entries])
        def subset(mask):
            return {name:summarize(p[mask],q[mask]) for name,p,q in [
                 ('same',power[:,0],ref[:,0,0]),('reverse',power[:,1],ref[:,1,0]),
                 ('zero',power[:,2],ref[:,2,0]),('both',power[:,0]&power[:,1],ref[:,0,0]&ref[:,1,0])]}
        result[key] = dict(all=subset(np.ones(len(rows),bool)),high=subset(high) if high.any() else None)
    return result


def main():
    src = trial.ROOT/'results.json'
    files = {src,ROOT/'PROTOCOL.md',Path(__file__),*map(Path,json.loads(src.read_text())['pins'])}
    data = {}
    with trial.drive.fork.runtime() as test:
        for panel in trial.spin.HISTORIES:
            rows = [compare(r,test) for r in json.loads((trial.spin.ROOT/(panel+'.json')).read_text())['rows']]
            s = stats(rows)
            data[panel] = dict(stats=s,rows=rows)
            for name,a in s.items():
                print(panel,name,[(v['unchanged'],v['possible'],v['three'],v['common']) for v in a['all'].values()],flush=True)
    pins = {str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in sorted(files)}
    cpu = sum(r.ru_utime+r.ru_stime for r in map(resource.getrusage,(resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN)))
    (ROOT/'results.json').write_text(json.dumps(dict(results=data,options=OPTIONS,cpu=cpu,pins=pins),allow_nan=False)+'\n')
    print(cpu)


if __name__=='__main__':
    main()
