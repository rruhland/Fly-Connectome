"""Learn a persistent joint response from saved Desk 65 readings, offline."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re

import numpy as np

from . import hold_forecast as logs
from .cross_axis import Response

PRIOR = Path(__file__).resolve().parents[2]/'artifacts/cl952_body_recheck/priors.json'
VERSION = 'so101-pitch-displacements-v1'
NOTICE = ('Offline motion prediction only. No motor connection, stop decision or release permission. '
          'Use a separate profile for each arm and recording cadence.')


def fingerprint(tape):
    # Activation names and formatting may change between exports.
    numbers = [[float(v) if v else 0. for v in (at,*u,*q)] for at,u,q in tape]
    return sha256(json.dumps(numbers,allow_nan=False,separators=(',',':')).encode()).hexdigest()


class Profile:
    def __init__(self,saved=None):
        state = json.loads(PRIOR.read_text())['broad'] if saved is None else saved
        if not isinstance(state,dict):
            raise ValueError('Expected a profile object')
        self.past = list(state['activations']) if saved is not None else []
        self.updates = state['updates'] if saved is not None else 0
        if saved is not None:
            if (saved['version']!=VERSION or not isinstance(saved['activations'],list)
                    or any(not isinstance(x,str) or not re.fullmatch('[0-9a-f]{64}',x) for x in self.past)
                    or len(set(self.past))!=len(self.past) or type(self.updates)!=int or self.updates<0):
                raise ValueError('Invalid profile history')
            w,p = np.asarray(state['mean'],float),np.asarray(state['P'],float)
            if (w.shape!=(24,) or p.shape!=(24,24) or not np.isfinite(w).all()
                    or not np.isfinite(p).all() or not np.allclose(p,p.T,atol=1.e-10,rtol=0.)
                    or np.linalg.eigvalsh(p).min()<=0):
                raise ValueError('Invalid response coefficients or covariance')

        self.model = Response(state,'ordinary')

    def save(self):
        return dict(version=VERSION,activations=self.past.copy(),updates=self.updates,
                    mean=self.model.w.tolist(),P=self.model.p.tolist())

    def follow(self,tape,learn=True):
        token = fingerprint(tape)
        if token in self.past:
            raise ValueError('Repeated activation in this profile')
        if len(tape)<2 or tape[0][0]!=0 or any(tape[0][2]):
            raise ValueError('Expected at least two reads with relative time and encoder origin zero')
        taps = np.zeros((3,8))
        previous = np.zeros(3)
        rows = []
        for i,(stamp,u,q) in enumerate(tape):
            if i:
                # The preceding command produced the prediction before this read.
                y = np.subtract(q,last)
                rows.append(dict(at=stamp,dt=stamp-tape[i-1][0],prediction=prediction.tolist(),
                                 change=y.tolist(),moving=bool(taps.any()),held=held))
                if learn and taps.any():
                    self.model.update(taps,y)
                    self.updates += 1
            last = q
            taps[:,1:] = taps[:,:-1].copy()
            taps[:,0] = np.subtract(u,previous)
            previous = u
            held = not taps[:,0].any()
            prediction = self.model.predict(taps)
        if learn:
            self.past.append(token)
        return rows


def grade(rows):
    if not rows:
        return dict(n=0)
    e = np.array([np.subtract(r['prediction'],r['change']) for r in rows])
    return dict(n=len(rows),mae=float(abs(e).mean()),axes=abs(e).mean(axis=0).tolist(),
                median_ms=float(np.median([r['dt'] for r in rows])))


def review(profile,stream):
    entries = []
    for key,tape in logs.read(stream):
        rows = profile.follow(tape)
        entries.append(dict(id=key,all=grade(rows),opening=grade(rows[:5]),
                            held=grade([r for r in rows if r['held']])))
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('readings',type=Path)
    parser.add_argument('--resume',type=Path,help='Saved profile from earlier recordings')
    parser.add_argument('--save',type=Path,help='New JSON file. Existing files are never replaced.')
    parser.add_argument('--json',action='store_true')
    args = parser.parse_args()
    try:
        saved = json.loads(args.resume.read_text()) if args.resume else None
        if args.resume and saved is None:
            raise ValueError('Empty profile')
        profile = Profile(saved)
        rows = review(profile,StringIO(args.readings.read_text(encoding='utf-8-sig')))
        if args.save:
            data = json.dumps(profile.save(),allow_nan=False)
            with args.save.open('x',encoding='utf-8') as f:
                f.write(data+'\n')
    except (OSError,ValueError,TypeError,KeyError,csv.Error,OverflowError,np.linalg.LinAlgError) as e:
        parser.error(str(e))
    if args.json:
        print(json.dumps(dict(notice=NOTICE,rows=rows,activations=len(profile.past),updates=profile.updates),
                         allow_nan=False))
        return
    print(NOTICE)
    print('ID    Reads after first    Median interval    Next-read error    First five')
    for row in rows:
        v = row['all']
        print(f"{row['id']:4}  {v['n']:17}    {v['median_ms']:11.1f} ms    {v['mae']:12.3f}°    {row['opening']['mae']:9.3f}°")
    print(f'{len(profile.past)} activations, {profile.updates} response updates.')
    if args.save:
        print(f'Saved {args.save}')


if __name__=='__main__':
    main()
