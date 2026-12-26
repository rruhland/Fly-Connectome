"""CL1129. Estimate cross-axis drift from the observable arc of a flight."""
from dataclasses import dataclass,replace
from hashlib import sha256
from io import StringIO
import gzip
import json
from pathlib import Path
from statistics import mean
import subprocess
from time import process_time

from . import return_track as track, desk_landmarks as lens

ROOT = Path('artifacts/cl1129_image_shear')
MODES = ('online','first','project','updated')


@dataclass
class Axis:
    n: int = 0
    first: float = 0.
    xx: float = 0.
    xy: float = 0.

    @property
    def slope(self):
        return self.xy/self.xx if self.n else 0.

    def update(self,marks):
        a,b = marks[0],marks[-1]
        xx = xy = 0.
        for m in marks[1:-1]:
            u = (m.frame-a.frame)/(b.frame-a.frame)
            x = m.gap-a.gap-u*(b.gap-a.gap)
            y = m.dx-a.dx-u*(b.dx-a.dx)
            xx += x*x
            xy += x*y
        if xx<1.e-8:
            return
        if not self.n:
            self.first = xy/xx
        self.xx += xx
        self.xy += xy
        self.n += 1


def replay(history,prior,tilt=0.):
    axis = Axis()
    baseline = track.Calibration()
    rows = {}
    for key,stream in history:
        row = rows[key] = dict(n=axis.n,slope=axis.slope)
        drop = track.spot.Drop(track.spot.History())
        visible = []
        low = None
        for raw in stream:
            # A uniform shift of the horizontal origin cancels in all errors.
            m = raw if None in (raw.dx,raw.gap) else replace(raw,dx=raw.dx+tilt*raw.gap)
            drop.observe(m.read,m.frame,m.gap,m.dx)
            if m.read<0 or None in (m.dx,m.gap):
                continue
            visible.append(m)
            r = drop.result
            if 'target' in r:
                row.update(target=r['target'],confirmed=m.read)
                if (p:=row.get('pred')) is not None:
                    baseline.update(p['x'],r['target']-p['latest'])
                axis.update(visible[low:-1])
                break
            if 'first_ms' in r and low is None:
                low = len(visible)-2
            if low is None or len(visible)!=low+3:
                continue
            a,b,c = visible[low:]
            p = track.forecast([a,b,c],prior,baseline,r['forecast']['online'])
            if p:
                span = (c.gap-a.gap)*(p['at']-a.frame)/(c.frame-a.frame)
                row['pred'] = dict(p,online=p['project']-axis.slope*span,first=p['project']-axis.first*span)
    return rows


def report(records):
    valid = [r for r in records if 'pred' in r and 'target' in r]
    def summarize(seq):
        if not seq:
            return dict(n=0)
        errors = {k:[abs(r['pred'][k]-r['target']) for r in seq] for k in MODES}
        return dict(n=len(seq),**{k:mean(v) for k,v in errors.items()})
    later = [r for r in valid if r['n']]
    tests = {}
    for k in MODES[1:]:
        gains = [abs(r['pred'][k]-r['target'])-abs(r['pred']['online']-r['target']) for r in later]
        tests[k] = bool(gains and sum(gains)>max(0.,max(gains))+1e-10)
    return dict(n=len(records),available=len(valid),first=summarize([r for r in valid if not r['n']]),
                later=summarize(later),checks=tests,passed=all(tests.values()))


def marks(r):
    detections = r['detections']
    v = lens.sim_marks(detections)
    if v:
        i = next(i for i,d in enumerate(detections) if d['gate']['verified'])
        v = v[-(len(detections)-i):]
    return r['seed'],v


def main():
    start = process_time()
    source = track.ROOT/'results.json'
    model = json.loads(source.read_text())
    raw = subprocess.check_output(['git','show',lens.DESK])
    assert sha256(raw).hexdigest()==model['digest']
    files = {Path(__file__),ROOT/'PROTOCOL.md',source,*map(Path,model['pins'])}
    panels = {'desk':[list(track.read(StringIO(raw.decode())))]}
    for n in (1094,1096,1124,1128):
        folder = next(ROOT.parent.glob(f'cl{n}_*'))
        if n==1124:
            folder /= 'old'
        sessions = panels[str(n)] = []
        for i in range(4):
            path = folder/f'part-{i}.json.gz'
            files.add(path)
            rows = json.loads(gzip.decompress(path.read_bytes()))
            role = 'recall' if n==1128 else 'carry'
            sessions.append([marks(r) for r in rows if r['role']==role and r['level'] is not None])
            assert len(sessions[-1])==8
    records,scores = {},{}
    for angle in (0.,-.15,.15):
        results = records[str(angle)] = {}
        panel = scores[str(angle)] = {}
        for key,series in panels.items():
            view = results[key] = {}
            for history in series:
                view.update(replay(history,model['prior'],angle))
            if not angle and key in model['records']:
                for seed,row in view.items():
                    prev = model['records'][key][str(seed)]
                    assert row.get('target')==prev.get('target')
                    if 'pred' in row:
                        assert all(row['pred'][k]==prev['pred'][k] for k in ('project','updated','read'))
            panel[key] = report(list(view.values()))
            print(angle,key,panel[key]['later'])
    d = dict(records=records,scores=scores,passed=all(s['passed'] for v in scores.values() for s in v.values()),
             pins={str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files},
             cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['passed'],d['cpu'])


if __name__=='__main__':
    main()
