"""Review camera timing against observed opening motion in two saved Desk 65 logs."""
import argparse
import csv
from io import StringIO
from itertools import groupby
import json
from math import isfinite
from pathlib import Path
from statistics import median
import subprocess

from . import hold_forecast as joints,return_track as optical

NOTICE = ('Timing review only. Each margin uses the opening time to 5 mm of modeled lift. '
          'A later movement may differ. No physical contact or readiness decision.')


def lifts(data):
    records = {}
    for key,rows in groupby(csv.DictReader(StringIO(data)),key=lambda r:r['id']):
        if not key or key in records:
            raise ValueError('Use distinct contiguous motor activation IDs')
        trace = [(float(r['read_ms']),float(r['lift_mm'])) for r in rows]
        if (trace[0][0]!=0 or not all(isfinite(t) and isfinite(h) for t,h in trace)
                or any(a[0]>=b[0] for a,b in zip(trace,trace[1:]))):
            raise ValueError('Expected finite lift data and increasing motor times starting at zero')
        records[key] = trace
    if not records:
        raise ValueError('No motor samples')
    return records


def margin(history,age,lag):
    if not history:
        return {}
    intervals,openings = zip(*history)
    return {name:interval-opening-age-lag for name,interval,opening in (
        ('first',*history[0]),('latest',*history[-1]),('median',median(intervals),median(openings)))}


def review(images,motor,lag=40.):
    if not isfinite(lag) or lag<0:
        raise ValueError('Expected nonnegative finite optical lag')
    records = lifts(motor)
    result,history = {},[]
    previous = -1
    order = {k:i for i,k in enumerate(records)}
    for key,marks in optical.read(StringIO(images)):
        if key not in records or order[key]<=previous:
            raise ValueError('Camera activation IDs must occur once and in joint log order')
        previous = order[key]
        trace = records[key]
        times = {t for t,_ in trace}
        opening = next((t for t,h in trace if h-trace[0][1]>=5.),None)
        row = result[key] = dict(opening=opening,n=len(history),observations=[])
        drop = optical.spot.Drop(optical.spot.History())
        for m in marks:
            if m.read>=0 and m.read not in times:
                raise ValueError(f'Unmatched read on activation {key} at {m.read} ms')
            drop.observe(m.read,m.frame,m.gap,m.dx)
            obs = row['observations']
            info = drop.result
            if 'first_ms' in info and len(obs)<3 and None not in (m.gap,m.dx):
                age = m.read-info['first_ms']
                obs.append(dict(read=m.read,forecast=margin(history,age,lag)))
        if 'first_ms' in info:
            row['first'] = info['first_ms']
        if 'second_ms' in info:
            row['second'] = info['second_ms']
            if opening is not None:
                for x in row['observations']:
                    x['observed'] = row['second']-lag-x['read']-opening
                history.append((row['second']-row['first'],opening))
    if not result:
        raise ValueError('No camera samples')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',nargs='?',type=Path,help='Directory containing optical.csv and readings.csv')
    parser.add_argument('--lag-ms',type=float,default=40.)
    parser.add_argument('--json',action='store_true')
    args = parser.parse_args()
    try:
        if args.folder is None:
            images = subprocess.check_output(['git','show',optical.DESK],text=True,
                                            cwd=Path(__file__).resolve().parents[2])
            motor = joints.recorded()
        else:
            images,motor = [(args.folder/f).read_text(encoding='utf-8-sig')
                            for f in ('optical.csv','readings.csv')]
        rows = review(images,motor,args.lag_ms)
    except (KeyError,TypeError,ValueError,subprocess.CalledProcessError,OSError,csv.Error) as e:
        parser.error(str(e))
    if args.json:
        print(json.dumps(dict(lag_ms=args.lag_ms,notice=NOTICE,rows=rows),allow_nan=False))
        return
    print(NOTICE)
    print(f'Assumed lag {args.lag_ms:g} ms. Margins in ms after one, two and three new marks.')
    for key,r in rows.items():
        v = [f"{x['observed']:+.0f}" if 'observed' in x else '?' for x in r['observations']]
        print(f"{key}   opening {r['opening'] if r['opening'] is not None else '?'} ms   ",
              '   '.join((v+['?']*3)[:3]))


if __name__=='__main__':
    main()
