"""Fill short gaps in the recorded ball-to-paddle track without using later frames."""
import argparse
import csv
from collections import deque
import json
from pathlib import Path
import numpy as np

from . import return_track

PRIOR = Path(__file__).resolve().parents[2]/'artifacts/cl1286_ball_gap/prior.json'
DIM = 12
NOTICE = ('Offline only. Offsets use held ball radii. The score hides two consecutive '
          'observations. No score is available for naturally missing marks.')


class Fit:
    def __init__(self, prior):
        self.a = np.eye(DIM)*8
        self.b = 8*np.array(prior, dtype=float)
        if self.b.shape != (DIM,2) or not np.isfinite(self.b).all():
            raise ValueError('Invalid tracking weights')

    def update(self, x, diff):
        self.a += np.outer(x,x)
        self.b += np.outer(x,diff)


def features(previous, latest, stamp):
    dt = latest.frame-previous.frame
    age = stamp-latest.frame
    if not 8 <= dt <= 120 or not 8 <= age <= 120:
        return None
    at = np.array([latest.dx,latest.gap])
    v = (at-[previous.dx,previous.gap])*(33./dt)
    h = age/33.
    linear = at+v*h
    # The extrapolation crossing the paddle is information even when
    # the camera cannot yet see a rebound.
    x = np.array([h, h*h/3, h*at[0]/3, h*(at[1]-4)/4, h*v[0], h*v[1]/2,
                  h*abs(v[1])/2, h*max(0.,3.-at[1]), max(0.,1.-linear[1]),
                  max(0.,3.-linear[1]), h*max(0.,-v[1]-at[1]/3), h*(dt-33)/33])
    return x, at, linear


class Tracker:
    def __init__(self, prior):
        self.prior = np.asarray(prior)
        self.online = Fit(prior)
        self.cold = Fit(np.zeros_like(self.prior))

    def drop(self, marks, hide=None):
        models = dict(reset=Fit(self.prior), online=self.online, cold=self.cold)
        history = deque()
        results = []
        j = 0
        last = stamp = -np.inf
        for m in marks:
            if not np.isfinite([m.frame,m.read]).all() or m.frame>m.read or m.read<last or m.frame<=stamp:
                raise ValueError('Invalid mark timing')
            last, stamp = m.read, m.frame
            if m.read < 0:
                continue
            while len(history)>1 and stamp-history[1].frame>120:
                history.popleft()
            hidden = hide is not None and j>=hide and (j-hide)%7 < 2
            j += 1
            observed = None
            if m.dx is not None and m.gap is not None:
                if not np.isfinite([m.dx,m.gap]).all():
                    raise ValueError('Invalid mark coordinates')
                observed = [m.dx,m.gap]
            if hidden or observed is None:
                forecast = {}
                age = stamp-history[-1].frame if history else None
                if len(history)>=2 and (f:=features(history[-2], history[-1], stamp)) is not None:
                    x, current, line = f
                    forecast = dict(hold=current.tolist(), linear=line.tolist(), frozen=(line+x@self.prior).tolist())
                    for k, model in models.items():
                        forecast[k] = (line+x@np.linalg.solve(model.a,model.b)).tolist()
                results.append(dict(stamp=stamp, read=last, age=age, hidden=hidden,
                                    estimate=forecast, target=observed))
                continue
            # Each visible frame can teach multiple horizons. No invented
            # positions enter either the training labels or the history.
            for a,b in zip(history, list(history)[1:]):
                f = features(a,b,stamp)
                if f is not None:
                    x,_,line = f
                    for model in models.values():
                        model.update(x,observed-line)
            history.append(m)
        return results


def mask(j):
    return 3+j%3


def grade(rows):
    valid = [r for r in rows if r['target'] is not None and r['estimate']]
    mae = {}
    if valid:
        for k in valid[0]['estimate']:
            diff = [np.subtract(r['target'],r['estimate'][k]) for r in valid]
            mae[k] = np.mean(np.abs(diff),axis=0).tolist()
    return dict(offered=len(rows), visible=sum(r['target'] is not None for r in rows),
                estimated=sum(bool(r['estimate']) for r in rows), scored=len(valid), mae=mae)


def review(stream):
    prior = json.loads(PRIOR.read_text())
    actual, stress = Tracker(prior), Tracker(prior)
    seen = set()
    for j,(key,marks) in enumerate(return_track.read(stream)):
        if not key or key in seen:
            raise ValueError('Expected contiguous activation IDs')
        seen.add(key)
        trial = stress.drop(marks, mask(j))
        yield dict(id=key, missing=actual.drop(marks), score=grade([r for r in trial if r['hidden']]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv',type=Path,help='Desk 65 optical.csv in chronological order')
    parser.add_argument('--json',action='store_true',help='Include estimates at missing marks')
    args = parser.parse_args()
    try:
        with args.csv.open(encoding='utf-8-sig') as stream:
            records = list(review(stream))
        if not records:
            raise ValueError('No records')
    except (OSError,KeyError,ValueError,csv.Error,TypeError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(dict(notice=NOTICE, drops=records), allow_nan=False))
        return
    print(NOTICE)
    print('ID      Graded/hidden   Filled/missing   Mean absolute lateral / vertical error')
    print('                                         Hold         Frozen       Reset        Online')
    for r in records:
        g,m = r['score'],grade(r['missing'])
        scored = f"{g['scored']}/{g['offered']}"
        filled = f"{m['estimated']}/{m['offered']}"
        print(f"{r['id']:<8}{scored:>8}{filled:>16}         ",
              '  '.join('/'.join(f'{v:5.2f}' for v in g['mae'][k])
                        for k in ('hold','frozen','reset','online')) if g['mae'] else 'unscored')


if __name__=='__main__':
    main()
