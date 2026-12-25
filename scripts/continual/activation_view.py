"""CL1095. Quantify the mismatch at the release boundary using public optical marks."""
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import process_time
import gzip
import json
import subprocess
from . import desk_coverage as prior
from .desk_coverage import lens

ROOT = Path('artifacts/cl1095_activation_view')
SOURCES = ((1082,'local'),(1086,'early'),(1094,'carry'))


def summarize(v):
    x = [a for a in v if a is not None]
    return dict(n=len(x),median=median(x),low=min(x),high=max(x)) if x else dict(n=0)


def measure(marks,adjacent=False):
    # Frame stamps refer to the host, and a read may receive more than one.
    if not marks:
        return {}
    info = {}
    if abs(marks[0].read)<1.e-7:
        info.update(gap=marks[0].gap,offset=marks[0].dx,frame=marks[0].frame)
    pair = lens.landmarks(marks,adjacent=adjacent)
    if not pair:
        return info
    first = next(p for p in marks if p.frame==pair['first_ms'])
    info.update(pair,first_gap=first.gap,first_dx=first.dx,first_read=first.read)
    if info.get('offset') is not None:
        info['approach'] = first.dx-info['offset']
    return info


def report(traces):
    out = {}
    for k,flag in [('standard',False),('adjacent',True)]:
        rows = {seed:measure(v,flag) for seed,v in traces.items()}
        keys = sorted(set().union(*(r.keys() for r in rows.values())))
        out[k] = dict(rows=rows,stats={f:summarize(r.get(f) for r in rows.values()) for f in keys})
    out['activated'] = sum(bool(v) for v in traces.values())
    return out


def main():
    t = process_time()
    raw = subprocess.check_output(['git','show',lens.DESK])
    real = prior.physical(raw)
    d = dict(real=report(real),source=lens.DESK,digest=sha256(raw).hexdigest(),sim={})
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(prior.__file__),Path(lens.__file__)}
    for n,k in SOURCES:
        paths = sorted(next(ROOT.parent.glob(f'cl{n}_*')).glob('part-*.json.gz'))
        files.update(paths)
        rows = []
        for p in paths:
            with gzip.open(p) as f:
                rows.extend(r for r in json.load(f) if r['role']==k and r['level'] is not None)
        assert len(rows)==len(set(r['seed'] for r in rows))==32
        traces = {r['seed']:lens.sim_marks(r['detections']) for r in rows}
        v = report(traces)
        actual = {}
        for r in rows:
            a = next((s for s in r['trace'] if s['obs']['allowed']),None)
            assert bool(a)==bool(traces[r['seed']])
            if a and r['contacts']:
                actual[r['seed']] = 1000*(r['contacts'][0]['time']-a['i']/30)
        m = prior.match(real,traces)
        v.update(lead=summarize(actual.values()),actual=actual,coverage=m['coverage'])
        d['sim'][k] = v
    d.update(cpu=process_time()-t,pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest()
                                      for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])
    for k,v in [('desk',d['real']),*d['sim'].items()]:
        print(k,v['activated'],v.get('coverage'),v.get('lead'))
        for mode in ('standard','adjacent'):
            print(mode,[(f,s['n'],round(s['median'],2)) for f,s in v[mode]['stats'].items()
                        if f in ('gap','first_ms','first_read','approach','drift_r','interval_ms','rise_r') and s['n']])


if __name__=='__main__':
    main()
