"""CL1131. Use today's visible fall and earlier observed departures."""
from dataclasses import dataclass,replace
import gzip
from hashlib import sha256
from io import StringIO
import json
from math import atan,cos,sin,tan,radians
from pathlib import Path
from statistics import mean
import subprocess
from time import process_time

from . import arc_axis as camera
from .arc_axis import fit,track

ROOT = Path('artifacts/cl1131_fall_axis')
MODES = ('combined','fall','past','project')


@dataclass
class Offset:
    weight: float = 0.
    total: float = 0.

    def predict(self,fall):
        return tan(fall+(self.total/self.weight if self.weight else 0.))

    def observe(self,fall,chord):
        if chord.n:
            self.total += chord.xx*(atan(chord.slope)-fall)
            self.weight += chord.xx


class Reading:
    def __init__(self,axis,offset,curve):
        self.arc = camera.Flight(axis,curve)
        self.offset = offset
        self.fall = self.prediction = None
        self.complete = False

    def observe(self,m):
        if self.complete:
            return
        arc = self.arc
        arc.observe(m)
        if arc.low is None:
            return
        first,a = arc.visible[0],arc.visible[arc.low]
        if first.gap<=a.gap:
            return
        if self.fall is None:
            self.fall = atan((first.dx-a.dx)/(first.gap-a.gap))
        if arc.target is not None:
            chord = fit.Axis()
            chord.update(arc.visible[arc.low:-1])
            self.offset.observe(self.fall,chord)
            self.complete = True
        elif self.prediction is None and arc.prediction:
            c = arc.visible[-1]
            scale = (arc.prediction['at']-a.frame)/(c.frame-a.frame)
            def estimate(slope):
                return a.dx+scale*((c.dx-a.dx)-slope*(c.gap-a.gap))
            self.prediction = dict(combined=estimate(self.offset.predict(self.fall)),fall=estimate(tan(self.fall)),
                                   past=arc.prediction['dx'],project=estimate(0.))


def rotate(m,degrees):
    if not degrees or None in (m.gap,m.dx):
        return m
    c,s = cos(radians(degrees)),sin(radians(degrees))
    return replace(m,dx=c*m.dx+s*m.gap,gap=c*m.gap-s*m.dx)


def session(series,angle,curve):
    axis,offset = fit.Axis(),Offset()
    result = {}
    for i,(key,stream) in enumerate(series):
        phase = 'initial' if i<2 else 'changed' if i<6 else 'back'
        d = angle if phase=='changed' else 0
        trial = Reading(axis,offset,curve)
        original = camera.Flight(fit.Axis(),curve)
        row = result[key] = dict(phase=phase,n=axis.n)
        for raw in stream:
            original.observe(raw)
            trial.observe(rotate(raw,d))
        arc = trial.arc
        row['native'] = original.target is not None
        row['observed'] = arc.target is not None
        row['aligned'] = row['native'] and row['observed'] and all(
            original.drop.result[k]==arc.drop.result[k] for k in ('first_ms','second_ms'))
        if trial.prediction and row['aligned']:
            row.update(pred=trial.prediction,target=arc.target,read=arc.prediction['read'],
                       lead=arc.drop.result['second_ms']-arc.prediction['read'])
    return result


def summary(rows):
    valid = [r for r in rows if 'pred' in r]
    def stats(v):
        return dict(n=len(v),**{k:mean(abs(r['target']-r['pred'][k]) for r in v) for k in MODES if v})
    return dict(n=len(rows),native=sum(r['native'] for r in rows),observed=sum(r['observed'] for r in rows),
                aligned=sum(r['aligned'] for r in rows),scored=len(valid),
                first=stats([r for r in valid if not r['n']]),later=stats([r for r in valid if r['n']]),
                **{k:stats([r for r in valid if r['phase']==k]) for k in ('changed','back')})


def main():
    start = process_time()
    old = fit.ROOT/'results.json'
    source = json.loads(old.read_text())
    files = {old,Path(__file__),Path(camera.__file__),ROOT/'PROTOCOL.md',*map(Path,source['pins'])}
    raw = subprocess.check_output(['git','show',track.DESK])
    assert sha256(raw).hexdigest()==json.loads((track.ROOT/'results.json').read_text())['digest']
    curve = camera.prior()
    histories = {'desk':[list(track.read(StringIO(raw.decode())))]}
    for n in (1094,1096,1124,1128):
        folder = next(ROOT.parent.glob(f'cl{n}_*'))
        if n==1124:
            folder /= 'old'
        histories[str(n)] = []
        for i in range(4):
            path = folder/f'part-{i}.json.gz'
            assert path in files
            role = 'recall' if n==1128 else 'carry'
            history = json.loads(gzip.decompress(path.read_bytes()))
            histories[str(n)].append([fit.marks(r) for r in history if r['role']==role and r['level'] is not None])
    records,scores = {},{}
    for angle in (0,-8,8):
        sessions = records[str(angle)] = {}
        panels = scores[str(angle)] = {}
        for name,hist in histories.items():
            rows = sessions[name] = {}
            for series in hist:
                rows.update(session(series,angle,curve))
            if not angle:
                for k,r in rows.items():
                    ref = source['records']['0.0'][name][str(k)]
                    if 'pred' in r:
                        assert abs(r['pred']['past']-ref['pred']['online'])<1e-10
                        assert abs(r['pred']['project']-ref['pred']['project'])<1e-10
                        assert r['read']==ref['pred']['read']
            s = panels[name] = summary(list(rows.values()))
            print(angle,name,s['scored'],s['changed'] if angle else [s['first'],s['later']])
    checks = dict(first=all(v['first']['fall']<v['first']['project'] for v in scores['0'].values()),
                  later=all(v['later']['combined']<min(v['later'][k] for k in ('fall','past'))
                            for panel in scores.values() for v in panel.values()))
    d = dict(records=records,scores=scores,checks=checks,passed=all(checks.values()),
             pins={str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files},
             cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(checks,d['cpu'])


if __name__=='__main__':
    main()
