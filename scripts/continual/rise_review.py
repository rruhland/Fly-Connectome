"""Review visible rebounds in a saved Desk 65 optical.csv without actuating the arm."""
import argparse
import csv
import json
from math import sqrt
from statistics import mean
from pathlib import Path
import numpy as np

from . import image_interval as model,return_track

PRIOR = Path(__file__).resolve().parents[2]/'artifacts/cl1212_image_interval/results.json'
NOTICE = ('Offline review only. Forecasts concern visible lows in the side image. '
          'They cannot establish contact, safety or readiness to move.')


def expected(marks,anchored=True):
    last = None
    for m in marks:
        if m.read<0 or m.gap is None or m.dx is None:
            continue
        if anchored and (last or m).read>0:
            break
        if last and 0<m.frame-last.frame<=85 and last.gap>m.gap>=0:
            dt = m.frame-last.frame
            gravity = 9.81/20000  # radii per millisecond squared
            v = (last.gap-m.gap)/dt+gravity*dt/2
            return dict(at=m.read,zero=m.frame+(sqrt(v*v+2*gravity*m.gap)-v)/gravity)
        last = m


def inspect(marks,anchored=True):
    info = model.observe(marks)
    available = (m for m in marks if m.read<=info.get('at',float('inf')))
    fall = expected(available,anchored)
    if not fall:
        state = 'no descent'
    elif not info:
        state = 'missing low'
    elif info['first']>fall['zero']+85:
        state = 'late low'
    else:
        state = 'in window'
    return dict(info,fall=fall,state=state)


def weights():
    return np.array(json.loads(PRIOR.read_text())['panels']['desk']['weights'])


def review(stream):
    w = weights()
    seen = set()
    def records():
        for key,marks in return_track.read(stream):
            if not key or key in seen:
                raise ValueError('Expected distinct contiguous activation IDs')
            seen.add(key)
            audit = model.Drop(model.History())
            for m in marks:
                audit.observe(m.read,m.frame,m.gap,m.dx)
            row = inspect(marks)
            if row['state']!='in window':
                row.pop('interval',None)
                row.pop('x',None)
            yield dict(row,id=key)
    results = list(model.replay(records(),w))
    if not results:
        raise ValueError('Need at least one saved activation')
    return results


def summarize(rows):
    later = [r for r in rows if r['n'] and 'interval' in r]
    errors = {k:mean(abs(r['pred'][k]-r['interval']) for r in later)
              for k in ('frozen','offset') if later}
    advice = []
    states = {r['state'] for r in rows}
    if 'no descent' in states:
        advice.append('Check that activation includes the ball and paddle and a following falling mark within 85 ms.')
    if 'late low' in states or 'missing low' in states:
        advice.append('Inspect the side view for a hidden ball or paddle near the first rebound.')
    if any(r['state']=='in window' and 'interval' not in r for r in rows):
        advice.append('No confirmed second low on some attempts. Check the recording length and lateral visibility.')
    return dict(later=len(later),errors=errors,advice=advice)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file',type=Path)
    parser.add_argument('--json',action='store_true')
    args = parser.parse_args()
    try:
        path = args.file/'optical.csv' if args.file.is_dir() else args.file
        with path.open(encoding='utf-8-sig') as stream:
            rows = review(stream)
        summary = summarize(rows)
        data = json.dumps(dict(notice=NOTICE,rows=rows,summary=summary),allow_nan=False)
    except (ValueError,KeyError,TypeError,OSError,OverflowError,csv.Error) as e:
        parser.error(str(e))
    if args.json:
        print(data)
        return
    print(NOTICE)
    print('Attempt   First low       Prior lessons   Frozen   Adjusted   Observed (ms)')
    for r in rows:
        def cell(v):
            return '—' if v is None else f'{v:.0f}'
        p = r.get('pred',{})
        print(f"{r['id']:<10}{r['state']:<16}{r['n']:>7}{cell(p.get('frozen')):>12}"
              f"{cell(p.get('offset')):>11}{cell(r.get('interval')):>11}")

    if summary['later']:
        errors = summary['errors']
        print(f"Mean absolute error on {summary['later']} later intervals was {errors['frozen']:.1f} ms "
              f"frozen and {errors['offset']:.1f} ms adjusted.")
    for advice in summary['advice']:
        print(advice)


if __name__=='__main__':
    main()
