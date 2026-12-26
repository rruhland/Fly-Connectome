"""CL1413. Offline optical forecasts from saved Ready v3 or Desk 65 sessions."""
import argparse
import json
from pathlib import Path
from statistics import mean
import numpy as np
from . import ready_report as reader, flight_persistence as memory

METHODS = ('still','latest','mean','equal','learned')


def equal(entries,at):
    x,y = np.array(entries[-memory.WINDOW:]).T
    values = []
    for fixed,local,noise in memory.SOURCES:
        def kernel(d):
            return fixed**2+local**2*np.exp(-d**2/8)
        cov = kernel(np.subtract.outer(x,x))+np.eye(len(x))*noise**2
        values.append(kernel(at-x)@np.linalg.solve(cov,y-x))
    return at+float(mean(values))


def predict(entries,x):
    if x is None:
        return None
    if not entries:
        return dict.fromkeys(METHODS,x)
    shifts = [(b-a)/2 for a,b in entries]
    y,_ = memory.infer(entries,2*x)
    return dict(still=x,latest=x+shifts[-1],mean=x+mean(shifts),
                equal=equal(entries,2*x)/2,learned=y/2)


def session(trials):
    entries = []
    for key,marks in trials:
        if any(m.frame>m.read or m.read<0 for m in marks) or any(
                b.frame<=a.frame or b.read<a.read for a,b in zip(marks,marks[1:])):
            raise ValueError('Expected chronological frames starting at or after activation')
        x = marks[0].dx if marks else None
        prior = len(entries)
        forecasts = predict(entries,x)
        # Only now use subsequent observations, before the next trial.
        pair = reader.optics.landmarks(marks)
        y = None
        if pair and forecasts:
            y = next(m.dx for m in marks if m.frame==pair['second_ms'])
            entries.append((2*x,2*y))
            entries = entries[-memory.WINDOW:]
        yield dict(id=key,ms=marks[0].read if marks else None,prior=prior,
                   predicted=forecasts,observed=y)


def summarize(rows):
    valid = [r for r in rows if r['observed'] is not None]
    later = [r for r in valid if r['prior']]
    result = dict(attempts=len(rows),usable=len(valid),later=len(later))
    if later:
        errors = np.array([[r['predicted'][k]-r['observed'] for k in METHODS] for r in later])
        result.update(mae=dict(zip(METHODS,abs(errors).mean(0).tolist())),
                      mse=dict(zip(METHODS,(errors**2).mean(0).tolist())))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    args = parser.parse_args()
    rows = list(session((i,[s[0] for s in samples]) for i,(_,samples) in enumerate(reader.records(args.folder),1)))
    if not rows:
        parser.error('No recordings found')
    print(json.dumps(dict(units='held ball radii',notice='Offline image positions only. No contact or safety estimate.',
                          summary=summarize(rows),attempts=rows),allow_nan=False,indent=2))


if __name__=='__main__':
    main()
