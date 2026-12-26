"""CL1127. Read-only online prediction of a visible ball return in a side camera."""
import argparse
import csv
from dataclasses import dataclass
from io import StringIO
from itertools import groupby
import json
from math import isfinite
from pathlib import Path
from statistics import mean,median
import subprocess

from . import return_spot as spot,turn_clock as clock
from .desk_landmarks import Mark,DESK

ROOT = Path('artifacts/cl1127_return_track')
MODES = ('updated','cold','project','latest','activation')


@dataclass
class Calibration:
    """Normal equations for remaining image displacement from the extrapolation."""
    n: int = 0
    x: float = 0.
    xx: float = 0.
    y: float = 0.
    xy: float = 0.

    def predict(self,x,gain=1.):
        a,b,c = 1+self.n,self.x,1+self.xx
        return ((c-b*x)*self.y+(a*x-b)*(self.xy+gain))/(a*c-b*b)

    def update(self,x,y):
        if not (isfinite(x) and isfinite(y)):
            raise ValueError('Invalid optical lesson')
        self.n += 1
        self.x += x
        self.xx += x*x
        self.y += y
        self.xy += x*y


def forecast(trio,prior,memory,activation):
    a,b,c = trio
    if max(b.frame-a.frame,c.frame-b.frame)>85:
        return None
    at = clock.arrival([(m.read,m.frame/1000,m.gap) for m in trio],prior)
    if at is None or at<=c.read:
        return None
    x = (c.dx-a.dx)*(at-c.frame)/(c.frame-a.frame)
    return dict(read=c.read,at=at,x=x,latest=c.dx,project=c.dx+x,activation=activation,
                updated=c.dx+memory.predict(x),cold=c.dx+memory.predict(x,0.))


def replay(history,prior):
    memory = Calibration()
    baseline = spot.History()
    records = {}
    for key,marks in history:
        if not key or key in records:
            raise ValueError('Expected distinct contiguous activation IDs')
        drop = spot.Drop(baseline)
        result = records[key] = dict(n=memory.n)
        trio = []
        for m in marks:
            drop.observe(m.read,m.frame,m.gap,m.dx)
            row = drop.result
            if 'target' in row:
                result.update(target=row['target'],second=row['second_ms'],confirmed=m.read)
                if (p:=result.get('pred')) is not None:
                    result.update(lead=row['second_ms']-p['read'])
                    memory.update(p['x'],row['target']-p['latest'])
                break
            if 'first_ms' not in row or m.gap is None or m.dx is None:
                continue
            if not trio:
                # The low is already visible and confirmed on this read.
                trio.append(Mark(row['first_ms'],m.read,drop.previous[0][1],row['first_dx']))
            trio.append(m)
            if len(trio)==3:
                result['pred'] = forecast(trio,prior,memory,row['forecast']['online'])
    return records


def read(stream):
    for key,rows in groupby(csv.DictReader(stream),key=lambda r:r['id']):
        yield key,[Mark(float(r['frame_ms']),float(r['read_ms']),
                        *[float(r[k]) if r[k] else None for k in ('gap_r','dx_r')]) for r in rows]


def summary(records):
    rows = [r for r in records if 'lead' in r]
    def errors(v):
        return dict(n=len(v),**{k:mean(abs(r['pred'][k]-r['target']) for r in v) for k in MODES if v})
    leads = [r['lead'] for r in rows]
    return dict(n=len(records),observed=sum('target' in r for r in records),scored=len(rows),
                lead=median(leads) if leads else None,early=sum(t>=100 for t in leads),
                first=errors([r for r in rows if not r['n']]),later=errors([r for r in rows if r['n']]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv',type=Path,nargs='?',help='Desk 65 optical.csv format')
    args = parser.parse_args()
    text = args.csv.read_text(encoding='utf-8-sig') if args.csv else subprocess.check_output(['git','show',DESK],text=True)
    prior = json.loads((clock.bridge.ROOT/'results.json').read_text())['prior']
    records = replay(read(StringIO(text)),prior)
    print('Image positions in ball radii, positive right. No robot connection or contact inference.')
    print('Drop    Prior lessons     Projected    Updated    Observed   Lead to visible low (ms)')
    for key,r in records.items():
        def fmt(x):
            return 'unknown' if x is None else f'{x:.2f}'
        p = r.get('pred') or {}
        print(f"{key:8} {r['n']:12} {fmt(p.get('project')):>13} {fmt(p.get('updated')):>10}"
              f" {fmt(r.get('target')):>11} {fmt(r.get('lead')):>12}")


if __name__=='__main__':
    main()
