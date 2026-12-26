"""CL1118. Score public optical returns at the first activated frame."""
from hashlib import sha256
import gzip
import io
import json
from pathlib import Path
import subprocess
from time import process_time

from . import return_spot as spot, desk_landmarks as lens

ROOT = Path('artifacts/cl1118_return_spot')


def simulate(rows):
    memory,results = spot.History(),{}
    for r in rows:
        drop = spot.Drop(memory)
        detections = r['detections']
        marks = lens.sim_marks(detections)
        if marks:
            # CL795 includes all frames delivered on the activation read.
            # The streaming path starts with the actual verified frame.
            start = next(i for i,d in enumerate(detections) if d['gate']['verified'])
            marks = marks[-(len(detections)-start):]
        for m in marks:
            drop.observe(m.read,m.frame,m.gap,m.dx)
        result = drop.result
        if 'target' in result:
            target = lens.landmarks(marks)
            assert target['second_ms']==result['second_ms']
        results[r['seed']] = result
    return results


def main():
    start = process_time()
    raw = subprocess.check_output(['git','show',lens.DESK])
    rows = {'desk':spot.replay(io.StringIO(raw.decode()))}
    files = {Path(__file__),Path(spot.__file__),Path(lens.__file__),ROOT/'PROTOCOL.md'}
    for n in (1094,1096):
        panel = rows[str(n)] = {}
        for path in sorted(next(ROOT.parent.glob(f'cl{n}_*')).glob('part-*.json.gz')):
            files.add(path)
            with gzip.open(path) as f:
                panel.update(simulate(r for r in json.load(f) if r['role']=='carry' and r['level'] is not None))
        assert len(panel)==32
    scores = {k:spot.summary(v.values()) for k,v in rows.items()}
    passed = all(v['later']['online']<min(v['later']['first'],v['later']['fixed']) for v in scores.values())
    d = dict(rows=rows,scores=scores,passed=passed,source=lens.DESK,digest=sha256(raw).hexdigest(),
             pins={str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files},
             cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'],passed,scores)


if __name__=='__main__':
    main()
