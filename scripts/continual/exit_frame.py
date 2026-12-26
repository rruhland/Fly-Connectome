"""CL1138. Compare camera reference frames for the identical observed flight."""
from dataclasses import replace
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import process_time

from . import exit_forecast_score as earlier
from .exit_forecast_score import run,lesson

ROOT = Path('artifacts/cl1138_exit_frame')
MODES = ('relative','fixed_x','fixed','later','later_relative')


def estimate(row):
    ds = row['detections']
    _,marks = lesson.camera.marks(row)
    receipt = lesson.measure(marks)
    if not receipt:
        return None
    i = next(i for i,d in enumerate(ds) if d['gate']['verified'])
    # Hold the paddle at the first activation location. Preserve every dropout.
    origin = ds[i]['face']
    assert origin
    frozen = [dict(d,face=origin) if d['face'] else d for d in ds]
    fixed = lesson.camera.marks(dict(seed=0,detections=frozen))[1]
    assert len(fixed)==len(marks)==len(ds)-i
    drop = run.track.spot.Drop(run.track.spot.History())
    rel,ball = [],[]
    for m,b in zip(marks,fixed,strict=True):
        drop.observe(m.read,m.frame,m.gap,m.dx)
        if m.dx is None or m.read<0:
            continue
        if 'first_ms' in drop.result and not rel:
            rel.append(left)
            ball.append(before)
        if rel:
            rel.append(m)
            ball.append(b)
            if m.frame==receipt['low']:
                j = len(ball)-1
            if m.frame-receipt['low']>=85:
                break
        left,before = m,b
    axis = run.Axis()
    axis.update(ball[:j+1])
    assert axis.n
    mixed = [replace(m,dx=b.dx) for m,b in zip(rel,ball,strict=True)]
    def rate(seq,axis_slope,shift=0):
        return 200*run.speed(seq[j+shift],seq[-1],axis_slope)
    slope = receipt['slope']
    assert abs(rate(rel,slope)-1000*receipt['speed'])<1.e-8
    pred = dict(relative=rate(rel,slope),fixed_x=rate(mixed,slope),fixed=rate(ball,axis.slope))
    if j+1<len(ball)-1:
        pred.update(later=rate(ball,axis.slope,1),later_relative=rate(rel,slope,1))
    return dict(seed=row['seed'],pred=pred)


def score(rows):
    def stats(mode):
        v = [r for r in rows if mode in r['pred']]
        errors = [r['pred'][mode]-r['truth'] for r in v]
        gain = [abs(r['pred']['relative']-r['truth'])-abs(e) for r,e in zip(v,errors)]
        return dict(n=len(v),bias=mean(errors),mae=mean(map(abs,errors)),
                    wrong=sum(r['pred'][mode]*r['truth']<=0 for r in v),omit=sum(gain)-max(gain))
    return {k:stats(k) for k in MODES}


def main():
    start = process_time()
    source = earlier.ROOT/'results.json'
    archive = json.loads(source.read_text())
    files = {Path(__file__),ROOT/'PROTOCOL.md',source,*map(Path,archive['pins'])}
    records,scores = {},{}
    for n in (1094,1096,1124,1128,1136):
        folder = next(ROOT.parent.glob(f'cl{n}_*'))
        if n==1124:
            folder /= 'old'
        role = {1128:'shared',1136:'zero'}.get(n,'carry')
        panel = records[str(n)] = []
        for g in range(4):
            path = folder/f'part-{g}.json.gz'
            assert path in files
            for row in json.loads(gzip.decompress(path.read_bytes())):
                if row['role']!=role or row['level'] is None:
                    continue
                r = estimate(row)
                if r and len(row['contacts'])>=2:
                    r.update(truth=1000*row['contacts'][1]['outgoing'][1])
                    panel.append(r)
        scores[str(n)] = score(panel)
        print(n,[(v['n'],round(v['bias']),round(v['mae']),v['wrong']) for v in scores[str(n)].values()])
    d = dict(records=records,scores=scores,
             pins={str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files},
             cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()
