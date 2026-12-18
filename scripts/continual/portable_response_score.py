"""Grade hidden motion without exposing skipped encoders to the observer."""
from hashlib import sha256
from pathlib import Path
from time import process_time
import json
import numpy as np
from . import portable_response as mem,drop_bus
from .ball_effect_score import load

ROOT = Path('artifacts/cl437_portable_response')
TABLE = Path('artifacts/cl413_achieved_motion/online/live-0.json.gz')


def training():
    games = load(TABLE)['games']
    assert len(games)==16
    for g in games:
        for p in g['points']:
            q,r = np.array([row[2:] for row in p['obs']]).transpose(1,0,2)
            a = np.array(p['actions'])[:-1,:5]
            expected = np.clip(r[:-1]+a*(5.2/60),r.min(0),r.max(0))
            np.testing.assert_allclose(r[1:],expected,atol=1.e-7)
            yield q,r


def grade(d,weights):
    sensor = mem.Observer(*weights)
    intervals = d['intervals']
    next_read = index = 0
    hidden,seen = [],[]
    r = d['record']
    for t,(row,u) in enumerate(zip(r['history'],r['tape']['actions'],strict=True)):
        q = mem.UNIT*np.rint(np.array(row[1])/mem.UNIT)
        if t:
            guesses = np.stack(list(sensor.predict().values()))
            (seen if t==next_read else hidden).append(np.rad2deg(abs(q-guesses)))
        if t==next_read:
            sensor.observe(q)
            next_read += intervals[index%len(intervals)]
            index += 1
        else:
            assert not any(u)
        sensor.advance(np.array(u[:5])*(5.2/60))
    return dict(n=len(hidden),sampled=len(seen),
                hidden=np.mean(hidden,axis=0).tolist(),early=np.mean(hidden[:5],axis=0).tolist(),
                measured=np.mean(seen,axis=0).tolist(),final_cost=sensor.cost.tolist())


def main():
    start = process_time()
    paths = [drop_bus.ROOT/f'online-{i}.json.gz' for i in range(4)]
    files = [ROOT/'PROTOCOL.md',TABLE,Path(__file__),Path(mem.__file__),Path(drop_bus.__file__),
             Path('scripts/continual/ball_effect_score.py'),*paths]
    pins = {str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files}
    w = mem.fit(training())
    cases = [grade(load(p),w) for p in paths]
    print(mem.KEYS)
    for field in ('hidden','early','measured'):
        a = np.array([d[field] for d in cases]).mean(2)
        print(field,np.round(a,4),np.round(a.mean(0),4))
    (ROOT/'results.json').write_text(json.dumps(dict(cases=cases,pins=pins,keys=mem.KEYS,
        weights=[v.tolist() for v in w],cpu=process_time()-start),indent=2)+'\n')


if __name__=='__main__':
    main()
