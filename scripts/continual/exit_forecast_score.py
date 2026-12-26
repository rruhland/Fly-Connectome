"""CL1137. Compare advance forecasts with visible exits and actual simulated motion."""
from hashlib import sha256
import gzip
from io import StringIO
import json
from pathlib import Path
from statistics import mean,median
import subprocess
from time import process_time

from . import exit_forecast as run, exit_memory as lesson

ROOT = Path('artifacts/cl1137_exit_forecast')


def series(stream,samples=None):
    streams = dict(stream)
    records = dict(run.replay(streams.items()))
    for key,r in records.items():
        target = lesson.measure(streams[key])
        assert (target is not None)==('lesson' in r)
        if target:
            assert abs(r['lesson']*.2-target['speed'])<1.e-10
            if 'pred' in r:
                r['lead'] = r['low']-r['read']
        if samples and 'pred' in r:
            s = samples[key]
            contacts = s['contacts']
            if len(contacts)>=2:
                begin = next(d['gate']['read'] for d in s['detections'] if d['gate']['verified'])
                r.update(truth=contacts[1]['outgoing'][1]/.2,
                         physical_lead=1000*(contacts[1]['time']-begin)-r['read'])
    return records


def grade(rows,field):
    lead = 'lead' if field=='lesson' else 'physical_lead'
    scored = [r for r in rows if r.get(lead,0)>0]
    def stats(v):
        if not v:
            return dict(n=0)
        err = {k:[abs(r[field]-r['pred'][k]) for r in v] for k in run.MODES}
        gains = {k:[a-b for a,b in zip(err[k],err['online'])] for k in ('once','mean','initial')}
        return dict(n=len(v),lead=median(r[lead] for r in v),mae={k:mean(x) for k,x in err.items()},
                    omit={k:sum(x)-max(x) for k,x in gains.items()})
    return dict(first=stats([r for r in scored if not r['n']]),later=stats([r for r in scored if r['n']]),
                missing=stats([r for r in scored if 'lesson' not in r]))


def main():
    start = process_time()
    source = run.track.ROOT/'results.json'
    model = json.loads(source.read_text())
    raw = subprocess.check_output(['git','show',run.track.DESK])
    assert sha256(raw).hexdigest()==model['digest']
    files = {Path(__file__),Path(run.__file__),Path(lesson.__file__),Path(lesson.camera.__file__),
             ROOT/'PROTOCOL.md',source,*map(Path,model['pins'])}
    records = dict(desk=series(run.track.read(StringIO(raw.decode()))))
    for n in (1094,1096,1124,1128,1136):
        folder = next(ROOT.parent.glob(f'cl{n}_*'))
        if n==1124:
            folder /= 'old'
        panel = records[str(n)] = {}
        for g in range(4):
            path = folder/f'part-{g}.json.gz'
            files.add(path)
            rows = json.loads(gzip.decompress(path.read_bytes()))
            role = {1128:'shared',1136:'zero'}.get(n,'carry')
            samples = {r['seed']:r for r in rows if r['role']==role and r['level'] is not None}
            assert len(samples)==8
            panel.update(series(map(lesson.camera.marks,samples.values()),samples))
    scores = {}
    passed = True
    for k,v in records.items():
        panel = scores[k] = dict(n=len(v),forecasts=sum('pred' in r for r in v.values()))
        for f in (['lesson'] if k=='desk' else ['lesson','truth']):
            panel[f] = grade(list(v.values()),f)
            row = panel[f]['later']
            passed &= bool(row['n'] and min(row['omit'].values())>0)
            print(k,f,row['n'],round(row.get('lead',0)),[round(x,3) for x in row.get('mae',{}).values()])
    d = dict(records=records,scores=scores,passed=passed,digest=model['digest'],
             pins={str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files},
             cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['passed'],d['cpu'])


if __name__=='__main__':
    main()
