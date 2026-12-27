"""CL1664. Bound timing sensitivity of the earlier-trace median at activation."""
import argparse
import csv
import gzip
from hashlib import sha256
from itertools import combinations, pairwise
import json
from pathlib import Path
from statistics import median
import subprocess

from . import grant_clock_motion as motion
from .grant_clock_motion import study, ROOT

RESULT = ROOT/'bands.json'


def bounds(history, lo, hi, key):
    """Exact range of an interpolated median, including changes of ordering."""
    if not history or hi < lo:
        return None
    offsets = (0.,) if key == 'lift' else (-33.,33.)
    knots = {lo,hi}
    for t,_ in history:
        if lo+min(offsets) < t[0] or hi+max(offsets) > t[-1]:
            return None
        knots.update(x-o for x in t for o in offsets if lo < x-o < hi)
    values = [[motion.measure(trace,t)[key] for trace in history] for t in sorted(knots)]
    candidates = list(map(median,values))
    # Between knots all traces are linear. A median is linear until a crossing.
    for a,b in pairwise(values):
        for j,k in combinations(range(len(history)),2):
            u,v = a[j]-a[k], b[j]-b[k]
            if u*v < 0:
                frac = u/(u-v)
                candidates.append(median(x+(y-x)*frac for x,y in zip(a,b,strict=True)))
    return [min(candidates),max(candidates)]


def classify(interval, key):
    if interval is None:
        return None
    lo,hi = interval
    def passed(x):
        return x>=1 if key=='lift' else x>50
    return passed(lo) if passed(lo)==passed(hi) else None


def assess(rows, key):
    scores = {}
    for option in ('center','joint'):
        forecasts = [classify(r[option][key]['forecast'],key) for r in rows]
        reference = [classify(r[option][key]['actual'],key) for r in rows]
        known = [(a,b) for a,b in zip(forecasts,reference,strict=True) if None not in (a,b)]
        scores[option] = dict(issued=sum(v is not None for v in forecasts),
            robust=sum(a==b for a,b in known), contradicted=sum(a!=b for a,b in known),
            ungraded=sum(a is not None and b is None for a,b in zip(forecasts,reference,strict=True)))
    for lag in (10,40,70):
        forecast = [classify([r['nominal'][key]]*2,key) for r in rows]
        target = [r['grading'][str(lag)][key] for r in rows]
        known = [(a,classify([b,b],key)) for a,b in zip(forecast,target,strict=True) if b is not None]
        scores[str(lag)] = dict(n=len(known),correct=sum(a==b for a,b in known),
            false=sum(a and not b for a,b in known), missed=sum(b and not a for a,b in known))
    return scores


def compute():
    saved = json.loads(gzip.decompress(motion.RESULT.read_bytes()))
    assert all(sha256(Path(p).read_bytes()).hexdigest()==v for p,v in saved['pins'].items())
    data = json.loads(gzip.decompress(study.ARCHIVE.read_bytes()))
    raw = subprocess.check_output(['git','show',motion.SOURCE])
    assert sha256(raw).hexdigest()==saved['public'][motion.SOURCE]
    traces = {}
    for r in csv.DictReader(raw.decode().splitlines()):
        t,x = traces.setdefault(int(r['id']),([],[]))
        t.append(float(r['read_ms']))
        x.append(float(r['lift_mm']))
    rows,history = [],[]
    for k,d in enumerate(data['rows']['desk'],51):
        assert d['seed']==k
        if history:
            a,b = motion.shifts(d,0)
            s = d['raw'][0]
            nominal = motion.history(history,d['forecasts'][0]['frozen']-40)
            grade = {str(lag):motion.measure(traces[k],s-lag) for lag in (10,40,70)}
            row = dict(seed=k,nominal=nominal,grading=grade)
            for name,low,high in [('center',40,40),('joint',10,70)]:
                row[name] = {key:dict(forecast=bounds(history,a-high,b-low,key),
                                      actual=bounds([traces[k]],s-high,s-low,key))
                             for key in ('lift','speed')}
            rows.append(row)
        history.append(traces[k])
    files = [Path(__file__),ROOT/'BANDS.md',motion.RESULT]
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files}
    return dict(rows=rows,stats={k:assess(rows,k) for k in ('lift','speed')},pins=pins)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', action='store_true')
    args = parser.parse_args()
    data = compute()
    cpu = study.view.cpu.cpu()
    if args.record:
        with RESULT.open('x') as f:
            json.dump(dict(data,cpu=cpu),f,allow_nan=False)
            f.write('\n')
    else:
        saved = json.loads(RESULT.read_bytes())
        del saved['cpu']
        assert data == saved
    print(data['stats'],cpu)


if __name__=='__main__':
    main()
