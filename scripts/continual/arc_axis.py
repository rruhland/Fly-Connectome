"""CL1130. Calibrate a side view one confirmed visual flight at a time."""
import argparse
from io import StringIO
import json
from math import isfinite
from pathlib import Path
import subprocess

from . import image_shear as fit
from .image_shear import track


class Flight:
    """Consume time-stamped image detections. Never send motion commands."""
    def __init__(self,axis,prior):
        self.axis = axis
        self.prior = prior
        self.start = axis.slope if axis.n else None
        self.drop = track.spot.Drop(track.spot.History())
        self.visible = []
        self.low = None
        self.prediction = None
        self.target = None

    def observe(self,m):
        if self.target is not None:
            return
        if not (isfinite(m.frame) and isfinite(m.read)):
            raise ValueError('Invalid camera timestamps')
        self.drop.observe(m.read,m.frame,m.gap,m.dx)
        if m.read<0 or None in (m.dx,m.gap):
            return
        self.visible.append(m)
        info = self.drop.result
        if 'target' in info:
            self.target = info['target']
            self.axis.update(self.visible[self.low:-1])
            return
        if self.low is None and 'first_ms' in info:
            self.low = len(self.visible)-2
        if self.low is None or len(self.visible)!=self.low+3:
            return
        a,b,c = self.visible[self.low:]
        cue = track.forecast((a,b,c),self.prior,track.Calibration(),0.)
        if cue:
            shift = (c.dx-a.dx)-(self.start or 0.)*(c.gap-a.gap)
            at = cue['at']
            self.prediction = dict(read=m.read,at=at,dx=a.dx+shift*(at-a.frame)/(c.frame-a.frame))


def prior():
    return json.loads((track.clock.bridge.ROOT/'results.json').read_text())['prior']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('optical',type=Path,nargs='?',help='Desk 65 optical.csv format')
    arg = parser.parse_args()
    text = (arg.optical.read_text(encoding='utf-8-sig') if arg.optical else
            subprocess.check_output(['git','show',track.DESK],text=True))
    axis,curve = fit.Axis(),prior()
    print('Read-only side camera replay. Rightward image offsets in held ball radii.')
    print('Drop     Learned slope   Forecast     Seen     Read ms    Predicted low ms')
    def fmt(v):
        return 'unknown' if v is None else f'{v:.3f}'
    for key,marks in track.read(StringIO(text)):
        trial = Flight(axis,curve)
        for m in marks:
            trial.observe(m)
        p = trial.prediction or {}
        print(f"{key:8} {fmt(trial.start):>13} {fmt(p.get('dx')):>10} {fmt(trial.target):>9} "
              f"{fmt(p.get('read')):>11} {fmt(p.get('at')):>19}")
    print('Times are relative to activation. The low is a camera observation. No impact or safety verdict.')


if __name__=='__main__':
    main()
