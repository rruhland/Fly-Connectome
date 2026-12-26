"""Describe side-camera drift on either side of the first visible bounce in a saved log."""
import argparse
from io import StringIO
import json
from pathlib import Path
import subprocess
import numpy as np

from . import return_track as optical

NOTICE = ('Saved image motion only, in held ball radii per second. '
          'A visible low does not verify contact or identify the cause of drift.')


def fit(before,after,correct):
    groups = (before,after)
    # Remove means within each leg. Allow a jump in position across the unseen low.
    design,values = [],[]
    for j,marks in enumerate(groups):
        t,h,x = np.asarray([(m.frame*.001,m.gap,m.dx) for m in marks]).T
        a = np.zeros((len(t),2+int(correct)))
        a[:,j] = t-t.mean()
        if correct:
            a[:,2] = h-h.mean()
        design.extend(a)
        values.extend(x-x.mean())
    w,_,rank,_ = np.linalg.lstsq(design,values,rcond=None)
    if rank!=len(w):
        return None
    incoming,outgoing = map(float,w[:2])
    return dict(incoming=incoming,outgoing=outgoing,change=outgoing-incoming,
                shear=float(w[2]) if correct else 0.)


def describe(marks):
    drop = optical.spot.Drop(optical.spot.History())
    valid = []
    for m in marks:
        drop.observe(m.read,m.frame,m.gap,m.dx)
        if m.read>=-100 and None not in (m.gap,m.dx):
            valid.append(m)
    if 'first_ms' not in drop.result:
        return dict(issue='no confirmed first low')
    low = drop.result['first_ms']
    near = [m for m in valid if low-200<=m.frame<=low+120]
    before = [m for m in near if m.frame<low]
    after = [m for m in near if m.frame>low]
    row = dict(low_ms=low,n_before=len(before),n_after=len(after))
    if min(len(before),len(after))<3:
        return dict(row,issue='need three visible marks either side')
    if any(b.frame-a.frame>85 for a,b in zip(near,near[1:])):
        return dict(row,issue='interrupted view')
    adjusted = fit(before,after,True)
    if not adjusted:
        return dict(row,issue='cannot separate vertical motion')
    return dict(row,adjusted=adjusted,simple=fit(before,after,False))


def read(data):
    rows = {}
    for key,marks in optical.read(StringIO(data)):
        if not key or key in rows:
            raise ValueError('Expected contiguous activation IDs')
        rows[key] = describe(marks)
    if not rows:
        raise ValueError('No recorded samples')
    return rows


def recorded():
    return subprocess.check_output(['git','show',optical.DESK],cwd=Path(__file__).resolve().parents[2],
                                   text=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv',nargs='?',type=Path,help='Saved Desk 65 optical.csv format')
    parser.add_argument('--json',action='store_true')
    args = parser.parse_args()
    try:
        rows = read(args.csv.read_text(encoding='utf-8-sig') if args.csv else recorded())
    except (OSError,subprocess.CalledProcessError,ValueError,KeyError,TypeError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(dict(rows=rows,notice=NOTICE),allow_nan=False))
        return
    print(NOTICE)
    for key,r in rows.items():
        if 'issue' in r:
            print(key,r['issue'])
            continue
        a,b = r['adjusted'],r['simple']
        print(f"{key}  low {r['low_ms']:.0f} ms   before {a['incoming']:+.2f}   "
              f"after {a['outgoing']:+.2f}   change {a['change']:+.2f}   "
              f"uncorrected change {b['change']:+.2f}")


if __name__=='__main__':
    main()
