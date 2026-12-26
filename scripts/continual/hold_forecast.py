"""Read-only diagnostic for residual joint travel in saved Desk 65 readings."""
import argparse
import csv
from dataclasses import dataclass,field
from io import StringIO
from itertools import groupby
import json
from math import ceil,dist,isfinite,sqrt
from pathlib import Path
from statistics import mean
import subprocess

SOURCE = 'aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91:artifacts/real_bouncing/desk65/readings.csv'
AXES = ('shoulder','elbow','wrist')
THRESHOLD = 3*360/4096
NOTICE = 'Retrospective encoder estimates only. No stopping, release or safety decision.'


def recorded():
    return subprocess.check_output(['git','show',SOURCE],cwd=Path(__file__).resolve().parents[2],text=True)


def read(stream):
    reader = csv.DictReader(stream)
    def triple(row,name):
        return tuple(float(row[f'{name}_{j}_deg']) for j in AXES)
    seen = set()
    for key,records in groupby(reader,key=lambda r:r['id']):
        if not key or key in seen:
            raise ValueError('Each activation must be contiguous and identified')
        seen.add(key)
        trace = []
        for row in records:
            t = float(row['read_ms'])
            u,q = triple(row,'cmd'),triple(row,'enc')
            if not all(map(isfinite,(t,*u,*q))) or (trace and t<=trace[-1][0]):
                raise ValueError('Expected finite angles and increasing read times')
            trace.append((t,u,q))
        yield key,trace
    if not seen:
        raise ValueError('No recorded samples')


def features(previous,current):
    # previous ends at the prior write. Only the latest measured pose is new.
    def displacement(u,v):
        return tuple(abs(a-b) for a,b in zip(u,v,strict=True))
    _,target,q = previous[-1]
    _,old,past = previous[max(0,len(previous)-4)]
    return (displacement(target,current)+displacement(current,q)
            +displacement(current,past)+displacement(target,old))


@dataclass
class History:
    examples: list = field(default_factory=list)

    def predict(self,x,pool=False):
        if not self.examples:
            return dict(probability=.5,travel=0.)
        data = self.examples
        if not pool:
            data = sorted(data,key=lambda v:dist(x,v[0]))[:ceil(sqrt(len(data)))]
        values = [v for _,v in data]
        return dict(probability=mean(v>=THRESHOLD for v in values),travel=mean(values))


def replay(trials,warm=0):
    online,frozen,cold = History(),History(),History()
    rows,coverage = [],[]
    for index,(key,trace) in enumerate(trials):
        pending = {}
        observed = 0
        for i,(stamp,_,q) in enumerate(trace):
            # The new encoder receipt completes a pending window before the
            # next forecast. An intervening target change invalidates its label.
            if i-3 in pending:
                t = i-3
                x,answers = pending.pop(t)
                if all(trace[j][1]==trace[t-1][1] for j in range(t,i)):
                    travel = max(abs(a-b) for j in range(t+1,i+1) for a,b in zip(trace[t][2],trace[j][2]))
                    observed += 1
                    online.examples.append((x,travel))
                    if index<warm:
                        frozen.examples.append((x,travel))
                    else:
                        cold.examples.append((x,travel))
                        rows.append(dict(id=key,at=trace[t][0],known=stamp,travel=travel,
                                         actual=travel>=THRESHOLD,forecast=answers))
            if not i:
                continue
            x = features(trace[max(0,i-4):i],q)
            answers = dict(online=online.predict(x),frozen=frozen.predict(x),cold=cold.predict(x),
                           pool=online.predict(x,True),still=dict(probability=0.,travel=0.))
            pending[i] = x,answers
        coverage.append(dict(id=key,training=index<warm,eligible=max(0,len(trace)-4),held=observed))
    if warm<0 or warm>=len(coverage):
        raise ValueError('Select a nonnegative history length leaving at least one test activation')
    return dict(rows=rows,coverage=coverage)


def summary(rows):
    def score(k):
        errors = [(r['forecast'][k]['probability']-int(r['actual']))**2 for r in rows]
        triggers = [r['forecast'][k]['probability']>=.5 for r in rows]
        return dict(brier=mean(errors),mae=mean(abs(r['forecast'][k]['travel']-r['travel']) for r in rows),
                    missed=sum(r['actual'] and not a for r,a in zip(rows,triggers)),
                    false=sum(not r['actual'] and a for r,a in zip(rows,triggers)))
    return dict(n=len(rows),material=sum(r['actual'] for r in rows),
                scores={k:score(k) for k in rows[0]['forecast']} if rows else {})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv',nargs='?',type=Path,help='Optional local readings.csv')
    parser.add_argument('--history',type=int,help='Number of initial activations used only for learning')
    parser.add_argument('--json',action='store_true')
    args = parser.parse_args()
    try:
        data = args.csv.read_text(encoding='utf-8-sig') if args.csv else recorded()
        warm = (0 if args.csv else 10) if args.history is None else args.history
        report = replay(read(StringIO(data)),warm)
    except (KeyError,OSError,ValueError,subprocess.CalledProcessError,csv.Error) as e:
        parser.error(str(e))
    report.update(notice=NOTICE,summary=summary(report['rows']))
    if args.json:
        print(json.dumps(report,allow_nan=False))
        return
    print(NOTICE)
    print(f'History of {warm} activation(s), threshold {THRESHOLD:.3f}° over three reads')
    for c in report['coverage']:
        if c['training']:
            continue
        held = [r for r in report['rows'] if r['id']==c['id']]
        msg = f"Activation {c['id']}, {c['held']}/{c['eligible']} windows with unchanged targets"
        if held:
            largest = max(held,key=lambda r:r['travel'])
            msg += (f", largest excursion {largest['travel']:.2f}° from {largest['at']:.0f}"
                    f" to {largest['known']:.0f} ms, predicted {largest['forecast']['online']['travel']:.2f}°")
        print(msg)
    for k,r in report['summary']['scores'].items():
        print(f"{k:8} error {r['mae']:.3f}°, missed {r['missed']}, false warnings {r['false']}")


if __name__=='__main__':
    main()
