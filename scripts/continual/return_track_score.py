"""CL1127. Score visible returns separately from physical time remaining."""
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from statistics import median
import subprocess
from time import process_time

from . import return_track as track,desk_landmarks as lens
from .return_track import ROOT,clock,spot


def simulate(rows,prior):
    def history():
        for r in rows:
            detections = r['detections']
            marks = lens.sim_marks(detections)
            if marks:
                j = next(i for i,d in enumerate(detections) if d['gate']['verified'])
                marks = marks[-(len(detections)-j):]
            yield r['seed'],marks
    results = track.replay(history(),prior)
    for row in rows:
        r = results[row['seed']]
        if r.get('pred') and len(row['contacts'])>1:
            begin = next(d['gate']['read'] for d in row['detections'] if d['gate']['verified'])
            r['physical_lead'] = 1000*(row['contacts'][1]['time']-begin)-r['pred']['read']
    return results


def main():
    t = process_time()
    path = clock.bridge.ROOT/'results.json'
    model = json.loads(path.read_text())
    prior = model['prior']
    files = {path,ROOT/'PROTOCOL.md',Path(__file__),*[Path(m.__file__) for m in (clock,track,lens,spot,clock.bridge)]}
    raw = subprocess.check_output(['git','show',lens.DESK])
    assert sha256(raw).hexdigest()==model['digest']
    records = {'desk':track.replay(track.read(StringIO(raw.decode())),prior)}
    for n in (1094,1096,1124):
        history = records[str(n)] = {}
        folder = next(ROOT.parent.glob(f'cl{n}_*'))
        if n==1124:
            folder /= 'old'
        for i in range(4):
            path = folder/f'part-{i}.json.gz'
            files.add(path)
            rows = json.loads(gzip.decompress(path.read_bytes()))
            history.update(simulate([r for r in rows if r['role']=='carry' and r['level'] is not None],prior))
        assert len(history)==32
    scores = {}
    for name,panel in records.items():
        s = scores[name] = track.summary(list(panel.values()))
        leads = [r['physical_lead'] for r in panel.values() if 'physical_lead' in r]
        if leads:
            s['physical'] = dict(n=len(leads),minimum=min(leads),median=median(leads),
                                  early=sum(t>=100 for t in leads))
        later = s['later']
        s['passed'] = bool(later['n'] and all(later['updated']<later[k] for k in track.MODES[1:])
                           and all(t>0 for t in leads))
        print(name,s)
    d = dict(records=records,scores=scores,passed=all(s['passed'] for s in scores.values()),
             source=lens.DESK,digest=model['digest'],prior=prior,cpu=process_time()-t,
             pins={str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
