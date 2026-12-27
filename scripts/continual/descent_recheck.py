"""CL1833. Stereo opportunity bounds and sensor stress learned from public mark histories."""
from dataclasses import dataclass,asdict
from hashlib import sha256
import gzip
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import packet_access as earlier, return_speed as regain
from .desk_evidence import sources

ROOT = Path('artifacts/cl1833_descent_recheck')


@dataclass(frozen=True)
class Observation:
    stamp: float
    read: float
    x: float | None
    gap: float | None
    size: float | None
    paired: bool


def features(a,b):
    if not a or a.gap is None or b.gap is None:
        return
    dt = b.stamp-a.stamp
    if .015<=dt<=.085:
        distance = a.gap-b.gap
        return np.array([distance/(30*dt),b.gap/5.,(dt-1./30)/.025,distance/2.])


def real(data,i):
    def number(x):
        return float(x) if x else None
    return [Observation(float(q['frame_ms'])*.001,float(q['read_ms'])*.001,
            number(q['dx_r']),number(q['gap_r']),number(q['ball_radius_ratio']),
            all(q[k]=='1' for k in ('wrist','point','face')))
            for q in data if int(q['id'])==i]


def simulated(r):
    early = earlier.trace(r)
    if early['start'] is None:
        return []
    out = []
    for q,d in zip(early['rows'],r['detections'],strict=True):
        x = gap = None
        b,f = d['ball'],d['face']
        if b and f and q['ratio']:
            radius = b[2]/q['ratio']
            x,gap = (b[0]-f[0])/radius,(f[1]-b[1])/radius
        paired = earlier.paired_position.paired(q['t'],b,f,d['wrist'],q['read'])
        out.append(Observation(q['t'],q['read']-early['start'],x,gap,q['ratio'],paired))
    return out


class Exposure:
    """Sensor simulation only. The delivered width is never an input to its prediction."""
    def __init__(self,bank):
        x,y = [],[]
        for group in bank:
            for a,b in zip(group,group[1:]):
                z = features(a,b)
                if 0.<=b.read<.15 and z is not None and b.size:
                    x.append(z)
                    y.append(b.size>=1.45)
        if len(y)<3:
            raise ValueError('Need more camera observations')
        self.x,self.y = np.array(x),np.array(y)

    def reject(self,x):
        if x is None:
            return False
        order = np.argsort(((self.x-x)**2).sum(axis=1),kind='stable')[:3]
        return bool(self.y[order].sum()>=2)


def sequence(bank,test,mode):
    model = Exposure(bank)
    out = []
    for history in test:
        group = []
        last = None
        for b in history:
            z = features(last,b)
            last = b
            if b.read<0. or b.read>=.300:
                continue
            if mode=='fixed':
                value = z is not None and z[0]>=1.5
            elif mode=='history':
                value = model.reject(z)
            elif mode=='majority':
                value = model.y.mean()>=.5
            elif mode=='given':
                value = b.size and b.size>=1.45
            else:
                raise ValueError(mode)
            group.append(dict(**asdict(b),bad=bool(b.size and b.size>=1.45),
                              predicted=bool(b.size and value)))
        out.append(group)
    return out


def report(rows,second=False):
    valid = [[v for v in r if (v['read']>=.15)==second] for r in rows]
    flat = [v for r in valid for v in r]
    pairs = [(a,b) for r in valid for a,b in zip(r,r[1:])]
    positions,velocities = [],[]
    for r in valid:
        start = next((j for j,q in enumerate(r) if q['predicted']),None)
        if start is None:
            continue
        gap = None
        for q in r[start+1:]:
            if q['predicted'] or q['gap'] is None or not q['size'] or q['size']<=.65:
                gap = None
            elif gap is not None:
                velocities.append(q['gap'])
                break
            else:
                gap = q['gap']
                positions.append(gap)
    def middle(x):
        return float(np.median(x)) if x else None
    return dict(n=len(flat),visible=sum(q['size'] is not None for q in flat),
        positives=sum(q['bad'] for q in flat),affected=sum(any(q['predicted'] for q in r) for r in valid),
        predicted=sum(q['predicted'] for q in flat),matched=sum(q['predicted'] and q['bad'] for q in flat),
        extra=sum(q['predicted'] and not q['bad'] for q in flat),
        pairs=sum(a['predicted'] and b['predicted'] for a,b in pairs),
        covered=sum(a['predicted'] and b['predicted'] and a['bad'] and b['bad'] for a,b in pairs),
        gaps=len(positions),velocities=len(velocities),position=middle(positions),velocity=middle(velocities))


def chances(history):
    eye = regain.Descent(regain.Estimator(),'secant')
    for q in history:
        if q.read>=.30:
            break
        mark = (q.x*.02,q.gap*.02) if q.x is not None and q.gap is not None and q.size else None
        rejected = bool(q.size and not .65<q.size<1.45)
        eye.read(q.stamp,mark,rejected,q.paired and 0<=q.read-q.stamp<=.068,q.read>=0,q.read,False)
    return eye.events


def main():
    raw,pins = sources()
    groups = [real(raw['optical'],i) for i in range(51,59)]
    files = [Path(__file__),ROOT/'PROTOCOL.md',Path(earlier.__file__),Path(regain.__file__),
             earlier.ROOT/'results.json.gz',Path(earlier.desk_evidence.__file__)]
    out = dict(records=groups,opportunities=[chances(t) for t in groups],stats={})
    for name,bank,test in [('later',groups[:4],groups[4:]),('earlier',groups[4:],groups[:4])]:
        out['stats'][name] = {}
        for mode in ('given','history','fixed','majority'):
            rows = sequence(bank,test,mode)
            out['stats'][name][mode] = dict(early=report(rows),late=report(rows,True),rows=rows)
    for key,paths in earlier.paths().items():
        files.extend(paths)
        test = [simulated(json.loads(gzip.decompress(p.read_bytes()))[0]) for p in paths]
        out['stats'][key] = {}
        for mode in ('given','history','fixed'):
            rows = sequence(groups,test,mode)
            out['stats'][key][mode] = dict(early=report(rows),late=report(rows,True),rows=rows)
    all_groups = {k:report(out['stats']['earlier'][k]['rows']+out['stats']['later'][k]['rows'])
                  for k in ('given','history','fixed','majority')}
    test = all_groups['history']
    pins.update({str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    out.update(combined=all_groups,cpu=process_time(),pins=pins,
               passed=test['matched']>=8 and test['extra']<=4 and test['covered']>=3)
    raw = json.dumps(out,allow_nan=False,default=asdict,separators=(',',':')).encode()
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(raw,mtime=0))


if __name__=='__main__':
    main()
