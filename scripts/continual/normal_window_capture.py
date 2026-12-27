"""CL1672. Recover the two CL1671 nominal histories and legal pitch constraints."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from . import drop_timing as timing, delayed_reach as common
from .delayed_reach import cpu_time, pins

ROOT = Path('artifacts/cl1672_normal_window')
LOCK = '81ea6f944e828b88e5bf73b4c71b7f07f3bcac70078ce51fa933ebe878cc10e5'
INPUT = ROOT/'prefix.json.gz'


def main():
    plan = ROOT/'PROTOCOL.md'
    previous = timing.ROOT/'results.json.gz'
    assert sha256(plan.read_bytes()).hexdigest() == LOCK
    files = [plan, previous, Path(__file__), Path(common.__file__)]
    earlier = json.loads(gzip.decompress(previous.read_bytes()))
    assert pins(map(Path, earlier['pins'])) == earlier['pins']
    original = {(r['mode'], r['seed']): r for r in earlier['rows']}
    rows = []
    with timing.fork.runtime() as sim:
        for mode in ('flex', 'carrier'):
            for g in range(4):
                video = timing.play.path(g, mode)
                raw = json.loads(gzip.decompress(video.read_bytes()))
                assert len(raw) == 7 and not any(t['started'] for t in raw[-1]['trace'])
                for r, record in zip(timing.capture(g, mode), raw[:-1], strict=True):
                    assert r['seed'] == record['seed']
                    saved = original[mode, r['seed']]
                    trace = record['trace'][16:]
                    tape = np.asarray(r['tape'])
                    r['accel'] = [4 if t.get('renewed') or (t['choice'] and t['choice']['period'] is not None)
                                  else 7 for t in trace]
                    r['caps'] = [4 if t.get('visionBound') and t['visionBound']['age'] > .120-1/30
                                 else 8 for t in trace]
                    r['deadline'] = saved['deadline']
                    if r['start'] is not None:
                        common.check(dict(r, tape=tape), r['start'], tape)
                    h = sim(r['params'], tape[None])[0]
                    np.testing.assert_allclose(h[h[:, 3]>0], np.array(r['expected']).reshape(-1, 5),
                                               atol=1.e-7, rtol=0)
                    np.testing.assert_allclose(h[:4], saved['detail'][18], atol=1.e-8, rtol=0)
                    r['score'] = saved['n'][18]
                    assert timing.grade(h, r['deadline'])[0] == r['score']
                    rows.append(r)
                print(g, mode, round(cpu_time(), 2), flush=True)
    with INPUT.open('xb') as f:
        f.write(gzip.compress(json.dumps(dict(rows=rows, pins=pins(files), cpu=cpu_time()),
                             allow_nan=False).encode(), mtime=0))


if __name__ == '__main__':
    main()
