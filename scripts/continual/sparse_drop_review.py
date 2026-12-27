"""Review the direction of the first apparent rebound in a saved Ready v3 numeric recording."""
import argparse
import json
from pathlib import Path

if __package__:
    from . import sparse_reversal as fit
else:
    import sparse_reversal as fit

NOTICE = ("Offline image review only. Assumes a fixed camera, unmirrored table view and a 40 mm ball. "
          "A moving camera can create or reverse a flag. No contact or motor inference.")


def combine(reversal, chord):
    estimate = reversal.get('drift')
    chord_flag = fit.flag(chord, [chord, chord], 40.) if chord is not None else 0
    if estimate is None:
        if chord is None:
            return dict(drift=None, method='none', flag=0, note=reversal['reason'])
        return dict(drift=chord, method='chord', flag=chord_flag,
                    note='Only the equal-height comparison was available')
    flag = reversal['drift_flag']
    conflict = flag * chord_flag < 0
    return dict(drift=estimate, method='reversal', flag=0 if conflict else flag,
                note='Methods disagree on direction' if conflict else '')


def review(record):
    return combine(fit.inspect(record),fit.base.inspect(record)['drift_mm_s'])


def check(path):
    try:
        if path.is_file() and not path.is_symlink():
            return review(json.loads(path.read_bytes()))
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
        print(json.dumps(dict(notice=NOTICE,drops=results),allow_nan=False,indent=2))
    else:
        print(NOTICE)
        print('Drop    Nominal mm/s    Method        Review')
        for i,r in enumerate(results,1):
            if 'error' in r:
                print(f"{i:4d}    Skipped. {r['error']}")
                continue
            v = '-' if r['drift'] is None else f"{r['drift']:.1f}"
            sign = {-1:'left',1:'right',0:'no flag'}[r['flag']]
            print(f"{i:4d} {v:15s}    {r['method']:12s}  {sign}")
            if r['note']:
                print("      "+r['note'])
    return int(any('error' in r for r in results))


if __name__=='__main__':
    raise SystemExit(main())
