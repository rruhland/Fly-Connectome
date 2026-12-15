"""CL173. Test learning of context-specific residuals across different tools."""
from pathlib import Path
from time import process_time
import numpy as np
from . import camera_recall as job
from .camera_recall import ROOT,TOOLS,drop,_read,_write,digest

ROLES = ('context','frozen','global_last','global_mean','local_last','cold','nearest','wins','faults')


def mask(rgb):
    r,g,b = rgb.astype(float).transpose(2,0,1)
    return (r>55)&(g>.55*r)&(g<1.05*r)&(b<.32*r)


def distance(a,b):
    return 1.-np.count_nonzero(a&b)/max(1,np.count_nonzero(a|b))


class Memory:
    def __init__(self,role,original):
        self.role = role
        self.keys = []
        self.values = []
        if role not in ('cold','nearest'):
            self.keys.append(original)
            self.values.append([0.])

    def find(self,key):
        if not self.keys:
            return None
        if self.role in ('global_mean','global_last'):
            return 0
        ds = [distance(x,key) for x in reversed(self.keys)]
        best = int(np.argmin(ds))
        if ds[best]>.05 and self.role!='nearest':
            return None
        return len(ds)-1-best

    def predict(self,key,base):
        i = self.find(key)
        if self.role in ('cold','nearest'):
            base = 0.
        if i is None or self.role=='frozen':
            return base
        values = self.values[i]
        delta = values[-1] if self.role in ('local_last','global_last','nearest') else np.mean(values)
        return float(np.clip(base+delta,-.24,.24))

    def observe(self,key,base,reading,legal):
        if reading is None or self.role=='frozen':
            return
        if self.role in ('wins','faults') and (self.role=='wins')!=legal:
            return
        i = self.find(key)
        if i is None or self.role=='nearest':
            i = len(self.keys)
            self.keys.append(key)
            self.values.append([])
        self.values[i].append(reading if self.role in ('cold','nearest') else reading-base)


def mae(seq):
    return float(np.mean(np.abs(seq)))


def evaluate(role,seq,nominal,anchor):
    memory = Memory(role,anchor)
    def error(v):
        return memory.predict(v['key'],v['base'])-v['truth']
    start = mae([error(v) for v in nominal])
    errors,probe = [],[]
    for i,v in enumerate(seq):
        errors.append(error(v))
        if i+1<len(seq):
            nxt = seq[i+1]
            before = abs(error(nxt))
        memory.observe(v['key'],v['base'],v['reading'],v['legal'])
        if i+1<len(seq) and v['reading'] is not None:
            probe.append((v['legal'],before-abs(error(nxt))))
    def effect(legal):
        x = [z for won,z in probe if legal==won]
        return dict(n=len(x),improved=sum(v>1.e-10 for v in x),hurt=sum(v< -1.e-10 for v in x),
                    total=float(sum(x)))
    return dict(mae=mae(errors),errors=errors,blocks=[mae(v) for v in np.reshape(errors,(4,4))],
                revisit=mae(errors[8::4]),before=start,after=mae([error(v) for v in nominal]),
                keys=len(memory.keys),wins=effect(True),faults=effect(False))


def decoded(frame,model):
    return dict(key=mask(frame),base=model.predict(drop.prior.feature(frame)))


def report():
    files = {Path(__file__),Path(job.__file__),Path(drop.prior.__file__)}
    model = drop.prior.train(files)[0]['carry']
    origin = drop.live.folder(0,'carry')/'grip-00.npz'
    with np.load(origin) as f:
        anchor = mask(f['rgb'])
    records = _read(drop.ROOT/'results.json')
    assert all(digest(k)==h for k,h in records['pins'].items())
    bank,nominal = {},[]
    cpu = 0.
    start = process_time()
    for slot in range(4):
        path = ROOT/f'views-{slot}.json'
        probe = drop.prior.ROOT/f'first-{slot}.npz'
        files.update([path,probe,path.with_suffix('.npz')])
        m = _read(path)
        assert all(digest(k)==h for k,h in m['pins'].items())
        cpu += m['cpu']
        with np.load(probe) as f:
            nominal.append(dict(**decoded(f['rgb'],model),truth=drop.prior.TOOLS[slot]))
        with np.load(path.with_suffix('.npz')) as f:
            frames = f['rgb']
        for i,group in enumerate(frames):
            v = records['rows'][4*slot+i]
            for j,frame in enumerate(group):
                bank[slot,i,j] = dict(**decoded(frame,model),truth=TOOLS[slot],
                                      reading=v['angles'][1],legal=v['legal'])
    results = {}
    for a,b in [(1,2),(2,1),(3,4),(4,3)]:
        seq = [bank[k,i,j] for i,j in enumerate((a,b,a,b)) for k in range(4)]
        scores = {r:evaluate(r,seq,nominal,anchor) for r in ROLES}
        c,g = scores['context'],scores['global_last']
        passes = c['mae']<=.7*scores['frozen']['mae'] and c['mae']<=.85*g['mae'] and (
            c['revisit']<g['revisit'] and c['after']<=c['before']+.01)
        results[str(a)] = dict(scores=scores,passed=passes)
    return dict(groups=results,advance=all(v['passed'] for v in results.values()),cpu=cpu+process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['advance'],r['cpu'])
    for k,v in r['groups'].items():
        s = v['scores']
        print(k,v['passed'],{a:round(b['mae'],4) for a,b in s.items()})
        print({a:b for a,b in s['context'].items() if a!='errors'})
