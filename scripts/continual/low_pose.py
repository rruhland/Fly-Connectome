"""Estimate pitch motion around a visible low from paired saved Desk 65 logs."""
import argparse
from bisect import bisect_right,bisect_left
import csv
from io import StringIO
from itertools import groupby
import json
from pathlib import Path
import subprocess

from . import hold_forecast as joints,return_spot as spot,desk_landmarks as eye

NOTICE = ('Offline encoder change in degrees from activation. Visible lows cannot '
          'confirm contact, blade angle or readiness. No robot connection.')
LAGS = (20,40,60)


def sample(trace,t):
    """Interpolate sensor readings. A target selected at this read comes later."""
    times = [p[0] for p in trace]
    if not times[0]<=t<=times[-1]:
        return None
    j = bisect_left(times,t)
    q = sum(trace[j][2])
    if t<times[j]:
        a = (times[j]-t)/(times[j]-times[j-1])
        q += a*(sum(trace[j-1][2])-q)
    baseline = sum(trace[0][2])
    return dict(q=q-baseline,target=sum(trace[j-1][1])-baseline if j else None)


def review(marks,trace):
    if not trace or trace[0][0]!=0:
        raise ValueError('Expected an activation read at zero')
    drop = spot.Drop(spot.History())
    valid = []
    for m in marks:
        drop.observe(m.read,m.frame,m.gap,m.dx)
        if m.read>=0 and None not in (m.gap,m.dx):
            valid.append(m.frame)
    def estimate(t):
        i = bisect_right(valid,t)
        lo,hi = (valid[i-2]+t)/2-max(LAGS),(valid[i]+t)/2-min(LAGS)
        interval = None
        if lo>=0 and hi<=trace[-1][0]:
            values = [sample(trace,s)['q'] for s in [lo,hi,*[p[0] for p in trace if lo<p[0]<hi]]]
            interval = [min(values),max(values)]
        return dict(low=t,samples=[sample(trace,t-lag) for lag in LAGS],bounds=[lo,hi],interval=interval)
    return {name:estimate(drop.result[name+'_ms']) if name+'_ms' in drop.result else None
            for name in ('first','second')}


def paired(images,motor):
    records = dict(joints.read(StringIO(motor)))
    order = {k:i for i,k in enumerate(records)}
    rows = {}
    last = -1
    reader = csv.DictReader(StringIO(images))
    for key,group in groupby(reader,key=lambda r:r['id']):
        if key not in records or order[key]<=last:
            raise ValueError('Use unique camera activations in motor order')
        last = order[key]
        marks = [eye.Mark(float(r['frame_ms']),float(r['read_ms']),
                          *[float(r[k]) if r[k] else None for k in ('gap_r','dx_r')]) for r in group]
        times = {p[0] for p in records[key]}
        if any(m.read>=0 and m.read not in times for m in marks):
            raise ValueError(f'Camera read missing from motor log on {key}')
        rows[key] = review(marks,records[key])
    if not rows:
        raise ValueError('No camera activations')
    return rows


def published():
    return subprocess.check_output(['git','show',eye.DESK],text=True,
                                   cwd=Path(__file__).resolve().parents[2]),joints.recorded()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',nargs='?',type=Path,help='Folder with optical.csv and readings.csv')
    parser.add_argument('--json',action='store_true')
    args = parser.parse_args()
    try:
        data = published() if args.folder is None else [(args.folder/f).read_text(encoding='utf-8-sig')
                                                        for f in ('optical.csv','readings.csv')]
        rows = paired(*data)
    except (ValueError,KeyError,TypeError,OSError,csv.Error,subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(dict(notice=NOTICE,lag_ms=LAGS,rows=rows),allow_nan=False))
        return
    print(NOTICE)
    print('ID   Low       At 20 / 40 / 60 ms lag    Target at 40     Timing range')
    for key,row in rows.items():
        for name,r in row.items():
            if r is None:
                print(f'{key:4} {name:8} unavailable')
                continue
            def show(s,k):
                return f'{s[k]:+.2f}' if s and s[k] is not None else '?'
            values = ' / '.join(show(s,'q') for s in r['samples'])
            band = ' to '.join(f'{x:+.2f}' for x in r['interval']) if r['interval'] else 'incomplete'
            print(f"{key:4} {name:8} {values:23}  {show(r['samples'][1],'target'):14}   {band}")


if __name__=='__main__':
    main()
