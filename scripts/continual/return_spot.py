"""Read-only replay of table-camera logs. All distances are held ball radii."""
import argparse
import csv
from dataclasses import dataclass
from itertools import groupby
from math import isfinite
from statistics import mean
import sys


@dataclass
class History:
    count: int = 0
    shift: float = 0.
    first: float = 0.

    def predict(self, x):
        return dict(online=x+self.shift, first=x+self.first, fixed=x)

    def learn(self, change):
        if not isfinite(change):
            raise ValueError('Invalid horizontal shift')
        if not self.count:
            self.first = change
        self.count += 1
        self.shift += (change-self.shift)/self.count


class Drop:
    """One activated drop. Use an installation's history across successive drops."""
    def __init__(self, history):
        self.history = history
        self.previous = []
        self.frame = self.read = None
        self.result = dict(n=history.count)

    def observe(self, read, frame, gap, dx):
        if not all(isfinite(v) for v in (read,frame,gap,dx) if v is not None):
            raise ValueError('Nonfinite camera observation')
        if frame>read or (self.frame is not None and (frame<=self.frame or read<self.read)):
            raise ValueError('Unavailable or out-of-order frame')
        self.frame,self.read = frame,read
        if read<0 or 'target' in self.result or dx is None or gap is None:
            return
        if 'forecast' not in self.result:
            if read>1.e-5:
                return
            self.result.update(forecast=self.history.predict(dx),start=dx)
        self.previous.append((frame,gap,dx))
        if len(self.previous)<3:
            return
        left,low,right = self.previous
        self.previous.pop(0)
        if max(low[0]-left[0],right[0]-low[0])>85 or low[1]>=min(3.8,left[1],right[1]):
            return
        if 'first_ms' not in self.result:
            self.result.update(first_ms=low[0],first_dx=low[2])
            return
        self.result.update(target=low[2],second_ms=low[0],learned_ms=read)
        self.history.learn(low[2]-self.result['start'])


def replay(stream):
    reader = csv.DictReader(stream)
    if not {'id','read_ms','frame_ms','gap_r','dx_r'}.issubset(reader.fieldnames or []):
        raise ValueError('Expected Desk 65 optical.csv columns')
    history,rows = History(),{}
    for key,frames in groupby(reader,key=lambda row:row['id']):
        if not key or key in rows:
            raise ValueError('Expected contiguous rows for each activation')
        drop = Drop(history)
        for row in frames:
            gap,dx = (float(row[k]) if row[k] else None for k in ('gap_r','dx_r'))
            drop.observe(float(row['read_ms']),float(row['frame_ms']),gap,dx)
        rows[key] = drop.result
    return rows


def summary(rows):
    rows = list(rows)
    usable = [r for r in rows if 'target' in r]
    def errors(first):
        v = [r for r in usable if (r['n']==0)==first]
        return dict(n=len(v),**{k:mean(abs(r['forecast'][k]-r['target']) for r in v)
                               for k in ('online','first','fixed') if v})
    return dict(attempts=len(rows),usable=len(usable),cold=errors(True),later=errors(False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('optical',type=argparse.FileType('r'),nargs='?',default=sys.stdin)
    rows = replay(parser.parse_args().optical)
    print('Read-only camera replay. Horizontal positions in held ball radii.')
    print('Drop     Prior drops     Forecast     Observed second low')
    for k,r in rows.items():
        pred = 'missing' if 'forecast' not in r else f"{r['forecast']['online']:+.2f}"
        target = 'missing' if 'target' not in r else f"{r['target']:+.2f}"
        print(f"{k:8} {r['n']:11} {pred:>12} {target:>23}")
    s = summary(rows.values())
    print(f"Usable {s['usable']} of {s['attempts']} logged attempts.")
    if (v:=s['later'])['n']:
        print(f"Later mean absolute error with memory {v['online']:.2f}, first drop only "
              f"{v['first']:.2f}, unchanged position {v['fixed']:.2f}.")
    print('These are image positions. No contact or movement clearance is inferred.')


if __name__=='__main__':
    main()
