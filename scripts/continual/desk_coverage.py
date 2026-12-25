"""CL1081. Is the first visible rebound on the desk represented in current play?"""
import csv
from hashlib import sha256
from io import StringIO
import gzip
import json
from pathlib import Path
from statistics import median
import subprocess
from time import process_time
from . import desk_landmarks as lens

ROOT = Path('artifacts/cl1081_desk_coverage')
FEATURES = dict(interval_ms=32.,drift_r=1.,rise_r=1.)


def physical(raw):
    marks = {i:[] for i in range(51,59)}
    for row in csv.DictReader(StringIO(raw.decode())):
        if float(row['read_ms'])>=0:
            cells = [float(row[k]) if row[k] else None for k in ('gap_r','dx_r')]
            marks[int(row['id'])].append(lens.Mark(float(row['frame_ms']),float(row['read_ms']),*cells))
    return marks


def distance(a,b):
    return max(abs(a[k]-b[k])/scale for k,scale in FEATURES.items())


def match(reference,simulated,strict=False):
    def pair(rows):
        p = lens.landmarks(rows)
        return p if not strict or lens.landmarks(rows,adjacent=True)==p else None
    desk = {k:pair(v) for k,v in reference.items()}
    sim = {k:pair(v) for k,v in simulated.items()}
    links = {}
    for k,r in desk.items():
        if not r:
            continue
        candidates = sorted((distance(r,v),s) for s,v in sim.items() if v)
        if not candidates:
            continue
        links[k] = dict(closest=candidates[0][1],distance=candidates[0][0],
                        matches=[s for d,s in candidates if d<=1+1.e-8],
                        broad=[s for d,s in candidates if d<=2+1.e-8])
    coverage = {f:sum(bool(d[f]) for d in links.values()) for f in ('matches','broad')}
    return dict(desk=lens.summary(desk.values()),simulated=lens.summary(sim.values()),links=links,
                coverage=coverage,actual=desk,episodes=sim)


def camera(traces):
    view = [v for v in traces.values() if v]
    early = [[p for p in v if 0<=p.read<450] for v in view]
    usable = [sum(p.dx is not None and p.gap is not None for p in v)/len(v) for v in early if v]
    return dict(lens.cadence(view),available=len(view),usable=median(usable),least=min(usable))


def examine(real,rows):
    sim = {r['seed']:lens.sim_marks(r['detections']) for r in rows}
    assert len(sim)==len(rows)==32
    standard = match(real,sim)
    linked = {seed for d in standard['links'].values() for seed in d['matches']}
    outcomes = {}
    for r in rows:
        if r['seed'] in linked:
            active = [t['speed']>.05 and t['rise']>=.045 for t in r['contacts']]
            outcomes[r['seed']] = dict(pair=active[1:3]==[True,True],hits=sum(active))
    first = {r['seed']:sim[r['seed']] for r in rows if not r['offer']}
    return dict(camera=camera(sim),matched=outcomes,standard=standard,strict=match(real,sim,True),
                first=match(real,first),started=sum(any(t['obs']['allowed'] for t in r['trace']) for r in rows))


def main():
    begin = process_time()
    raw = subprocess.check_output(['git','show',lens.DESK])
    real = physical(raw)
    files = {Path(lens.__file__),Path(__file__),ROOT/'PROTOCOL.md'}
    results = {}
    for study,roles in ((1072,['carry']),(1080,['prior','local'])):
        folder = next(Path('artifacts').glob(f'cl{study}_*'))
        rows = []
        for g in range(4):
            path = folder/f'part-{g}.json.gz'
            files.add(path)
            with gzip.open(path) as f:
                rows.extend(json.load(f))
        for k in roles:
            results[k] = examine(real,[r for r in rows if r['role']==k and r['level'] is not None])
    data = dict(results=results,camera=camera(real),source=lens.DESK,desk_hash=sha256(raw).hexdigest(),
                pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files},
                cpu=process_time()-begin)
    (ROOT/'results.json').write_text(json.dumps(data,allow_nan=False)+'\n')
    print(data['cpu'],data['camera'],results['prior']['standard']['desk'])
    for k,v in results.items():
        print(k,v['started'],v['camera'],v['standard']['simulated'],
              [v[f]['coverage'] for f in ('standard','strict','first')])


if __name__=='__main__':
    main()
