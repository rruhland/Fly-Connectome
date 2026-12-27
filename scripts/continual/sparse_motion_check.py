"""Review the first apparent drift in saved Ready v3 drops under simulated image shifts."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

if __package__:
    from . import sparse_drop_review as reader
else:
    import sparse_drop_review as reader


def held_radius(data, method):
    frames, survey = reader.fit.base.parse(data)
    if method == 'reversal':
        held = reader.fit.lock(frames,survey)
        if held:
            return held[2]
    elif method == 'chord':
        held = reader.fit.base.anchor(frames,survey,True)
        if held:
            return held[3]
    raise ValueError('No matching held reference')


def translate(data, speed, delay, size=None):
    if size is None:
        size = held_radius(data,reader.review(data)['method'])
    d = deepcopy(data)
    for sample,marks in zip(d['samples'],d['marks'],strict=True):
        dx = min(.6,max(0.,sample['stamp']-d['active']-delay))*speed*size/20.
        for mark in marks[:2]:
            if mark:
                mark[0] += dx
    return d


def screen(record):
    row = reader.review(record)
    flag = row['flag']
    result = dict(drift_mm_s=row['drift'],method=row['method'],flag=flag,note=row['note'])
    if not flag:
        return result
    size = held_radius(record,row["method"])
    for start in (0.,.1):
        for speed in (-40.,40.):
            moved = reader.review(translate(record,speed,start,size))
            if (moved['drift'] is None or moved['drift']*flag <= 0
                    or 'disagree' in moved['note']):
                result.update(flag=0,note='Direction uncertain under a whole-image shift')
                return result
    return result


def check(path):
    try:
        if path.is_file() and not path.is_symlink():
            return screen(json.loads(path.read_bytes()))
    except (OSError, ArithmeticError, TypeError, ValueError, KeyError, IndexError,
            RecursionError, AttributeError):
        pass
    return dict(error='Missing, invalid, inactive or unsupported numeric drop')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path,help='one completed Ready v3 drop or a drops folder')
    parser.add_argument('--json',action='store_true')
    args = parser.parse_args()
    p = args.input
    try:
        paths = sorted(p.glob('*.json')) if p.is_dir() else [p]
    except OSError:
        parser.error('Cannot read folder')
    if not paths:
        parser.error('No JSON files found')
    results = [check(path) for path in paths]
    if args.json:
        print(json.dumps(dict(notice=reader.NOTICE,drops=results),allow_nan=False,indent=2))
    else:
        print(reader.NOTICE)
        print('Drop    Nominal mm/s    Method        Review')
        for i,r in enumerate(results,1):
            if 'error' in r:
                print(f"{i:4d}    Skipped. {r['error']}")
                continue
            v = '-' if r['drift_mm_s'] is None else f"{r['drift_mm_s']:.1f}"
            sign = {-1:'left',1:'right',0:'no flag'}[r['flag']]
            print(f"{i:4d}    {v:>12s}    {r['method']:12s}  {sign}")
            if r['note']:
                print("      "+r['note'])
    return int(any('error' in r for r in results))


if __name__=='__main__':
    raise SystemExit(main())
