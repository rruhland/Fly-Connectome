"""Compare the first movements in a saved SO-101 log to simulated practice."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from . import hold_forecast as logs

PRIOR = Path(__file__).resolve().parents[2]/'artifacts/cl1268_varied_response/results.json'
NOTICE = ('Offline only. Differences refer to encoder increments in degrees at 30 Hz. '
          'They cannot establish a hardware fault, safety or contact.')


def compare(tape,fit,n):
    if n not in (2,5):
        raise ValueError('Expected two or five intervals')
    if len(tape)<=n:
        return None
    times = np.array([t for t,_,_ in tape[:n+1]])
    if np.max(abs(np.diff(times)-1000/30))>5:
        return dict(state='check cadence',ms=times.tolist())
    u = np.array([u for _,u,q in tape[:n]])
    if np.max(abs(u))<360/4096:
        return dict(state='no drive')
    q = np.array([q for _,_,q in tape[:n+1]])
    du = np.diff(u,axis=0,prepend=np.zeros((1,3)))
    def errors(w):
        predicted = np.column_stack([np.convolve(x,b)[:n] for x,b in zip(du.T,w,strict=True)])
        return np.diff(q,axis=0)-predicted
    best = min(map(errors,fit['bank']),key=lambda x:abs(x).mean())
    limit = fit[str(n)]['threshold']
    mean = float(abs(best).mean())
    axes = dict(zip(logs.AXES,abs(best).mean(axis=0).tolist(),strict=True))
    return dict(state='different' if mean>limit else 'within sample',mae=mean,by_axis=axes,
                largest=max(axes,key=axes.get),threshold=limit,elapsed=float(times[-1]))


def review(stream):
    fit = json.loads(PRIOR.read_text())['results']['narrow']
    records = []
    for key,tape in logs.read(stream):
        if tape[0][0]!=0 or any(tape[0][2]):
            raise ValueError('Expected relative times and zero starting encoder offsets')
        records.append(dict(id=key,early=compare(tape,fit,2),later=compare(tape,fit,5)))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file',type=Path,help='Desk 65 readings.csv or export folder')
    parser.add_argument('--json',action='store_true')
    args = parser.parse_args()
    try:
        path = args.file/'readings.csv' if args.file.is_dir() else args.file
        with path.open(encoding='utf-8-sig',newline='') as f:
            records = review(f)
    except (OSError,ValueError,KeyError,TypeError,csv.Error) as e:
        parser.error(str(e))
    if args.json:
        print(json.dumps(dict(notice=NOTICE,records=records),allow_nan=False))
        return
    print(NOTICE)
    print('Attempt      After two intervals              After five intervals')
    def cell(r):
        if not r:
            return 'incomplete'
        if 'mae' not in r:
            return r['state']
        return f"{r['state']} {r['mae']:.3f}° {r['largest']}"
    for r in records:
        print(f"{r['id']:<12} {cell(r['early']):<32} {cell(r['later'])}")


if __name__=='__main__':
    main()
