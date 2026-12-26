"""CL1144. Read-only time consistency on an existing decision prefix."""
from dataclasses import dataclass
from hashlib import sha256
import gzip
import json
from math import sqrt
from pathlib import Path
from time import process_time

from .release_identity import Locks

ROOT = Path('artifacts/cl1144_fall_interval')
BRIDGE = ROOT.parent/'cl1103_gap_bridge/results.json'
WALLS = ROOT.parent/'cl1141_wall_challenge'


@dataclass
class Window:
    y: float
    radius: float
    accel: float
    last: float | None = None
    first: float | None = None
    final: float | None = None
    n: int = 0

    def observe(self,t,ball):
        if self.last is not None and t<self.last:
            raise ValueError('Out of order')
        if not ball or t==self.last:
            return
        self.last = t
        self.n += 1
        down = (ball[1]-self.y)/self.radius
        # Remaining level is compatible with a later release, without an upper bound.
        earliest = t-sqrt(2*max(down+.15,0.)/self.accel)
        self.first = max(self.first,earliest) if self.first is not None else earliest
        if down>.15:
            latest = t-sqrt(2*(down-.15)/self.accel)
            self.final = min(self.final,latest) if self.final is not None else latest

    def margin(self):
        return None if self.final is None else 1000*(self.final-self.first)


def assess(frames,gravity):
    lock = Locks()
    side = wrist = None
    for f in frames:
        g = f['gate']
        t,now = g['stamp'],g['read']
        h,b = f['wrist'],f['ball']
        ref = lock.observe(now,t,b,f['face'],h)
        if ref:
            side = Window(ref[1],ref[2],gravity)
            wrist = Window(h['ball'][1],h['ball'][2],gravity)
        if side:
            side.observe(t,b)
            if h:
                wrist.observe(h['stamp'],h['ball'])
        if g['verified']:
            values = [v.margin() for v in (side,wrist)]
            return dict(at=now,counts=[side.n,wrist.n],margins=values,
                        missing=None in values,veto=any(x is not None and x<0 for x in values))
    return None


def report(rows):
    results = {}
    for kind in ('genuine','timely','negative','twin'):
        v = {key:r for key,r in rows.items() if r[kind]}
        results[kind] = dict(n=len(v),lost=[k for k,r in v.items() if r['test']['veto']],
                             missing=sum(r['test']['missing'] for r in v.values()))
    return results


def main():
    start = process_time()
    source = WALLS/'results.json'
    challenge = json.loads(source.read_text())['data']
    files = {source,BRIDGE,ROOT/'PROTOCOL.md',Path(__file__),Path(__file__).with_name('release_identity.py')}
    def read(path):
        files.add(path)
        return json.loads(gzip.decompress(path.read_bytes()))
    panels = {}
    for name,x in challenge.items():
        if name=='original':
            images = read(ROOT.parent/'cl872_local_contrast/panel.json.gz')['fresh']
        else:
            images = [r for i in range(8) for r in read(WALLS/f'{name}-{i}.json.gz')]
        rows = panels[name] = []
        for r in images:
            k = str(r['seed'])+'-'+r['kind']
            d = x['trials'][k]
            if d['combined']:
                twin = r['kind']=='swap0'
                good = r['kind'] in ('drop','nudge','retreat','occluded')
                rows.append((k,r['frames'],good,d['timely'],twin))
    for folder in ('cl1140_desk_visibility','cl1142_clear_desk'):
        for i in range(4):
            for r in read(ROOT.parent/folder/f'part-{i}.json.gz'):
                if any(t['gate']['verified'] for t in r['detections']):
                    assert r['level'] is not None
                    key = folder[:6]+'-'+r['role']
                    panels.setdefault(key,[]).append((str(r['seed']),r['detections'],True,False,False))
    records,scores = {},{}
    for mode,gravity in dict(earth=9.81/.020,table=-json.loads(BRIDGE.read_text())['prior']).items():
        records[mode],scores[mode] = {},{}
        for k,v in panels.items():
            rows = records[mode][k] = {key:dict(test=assess(f,gravity),genuine=a,timely=b,twin=c,
                                                  negative=not (a or c)) for key,f,a,b,c in v}
            q = scores[mode][k] = report(rows)
            print(mode,k,[(f,len(w['lost']),w['n']) for f,w in q.items() if w['n']])
    d = dict(scores=scores,records=records,pins={str(p.resolve().relative_to(Path.cwd())):
             sha256(p.read_bytes()).hexdigest() for p in files},cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()
