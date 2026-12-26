"""Read-only streaming replay of sideways drift from a single side camera."""
import argparse
from io import StringIO
import subprocess
from pathlib import Path

from .image_shear import Axis,track

MODES = ('zero','initial','first','mean','once','online','fit')


class History:
    def __init__(self):
        self.axis = Axis()
        self.regression = track.Calibration()
        self.first = self.once = self.mean = self.shift = 0.

    def forecast(self,x):
        return dict(zero=0.,initial=x,first=self.first if self.regression.n else x,
                    mean=self.mean if self.regression.n else x,once=x+self.once,
                    online=x+self.shift,fit=self.regression.predict(x))

    def learn(self,x,y):
        if not self.regression.n:
            self.first,self.once = y,y-x
        self.regression.update(x,y)
        self.mean += (y-self.mean)/self.regression.n
        self.shift += (y-x-self.shift)/self.regression.n


def speed(a,b,slope):
    # One unit is one held radius per 100 ms.
    return 100*((b.dx-a.dx)-slope*(b.gap-a.gap))/(b.frame-a.frame)


class Trial:
    def __init__(self,history):
        self.history = history
        self.result = dict(n=history.regression.n)
        self.drop = track.spot.Drop(track.spot.History())
        self.visible = []
        self.low = self.second = None
        self.done = False

    def observe(self,m):
        if self.done:
            return
        self.drop.observe(m.read,m.frame,m.gap,m.dx)
        if m.read<0 or None in (m.gap,m.dx):
            return
        if self.low is not None and m.frame-self.visible[-1].frame>85:
            self.done = True
            return
        self.visible.append(m)
        info = self.drop.result
        if self.low is None and 'first_ms' in info:
            self.low = len(self.visible)-2
        if self.low is None:
            return
        r = self.result
        if len(self.visible)==self.low+3:
            a = self.visible[self.low]
            if m.gap>self.visible[-2].gap and m.gap>a.gap:
                x = speed(a,m,self.history.axis.slope)
                r.update(read=m.read,pred=self.history.forecast(x))
        if 'target' not in info:
            return
        if self.second is None:
            self.second = len(self.visible)-2
            arc = self.visible[self.low:-1]
            axis = Axis()
            axis.update(arc)
            self.history.axis.update(arc)
            if not axis.n:
                self.done = True
                return
            r.update(slope=axis.slope,low=info['second_ms'])
        a = self.visible[self.second]
        span = m.frame-a.frame
        if span>=85:
            self.done = True
            if span<=170:
                y = speed(a,m,r['slope'])
                r.update(lesson=y,learned=m.read)
                if 'pred' in r and r['read']<r['low']:
                    self.history.learn(r['pred']['initial'],y)


def replay(series):
    history = History()
    seen = set()
    for key,frames in series:
        if not key or key in seen:
            raise ValueError('Expected contiguous trials')
        seen.add(key)
        trial = Trial(history)
        for m in frames:
            trial.observe(m)
        yield key,trial.result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv',type=Path,nargs='?',help='Desk 65 optical.csv format')
    args = parser.parse_args()
    text = args.csv.read_text(encoding='utf-8-sig') if args.csv else subprocess.check_output(['git','show',track.DESK],text=True)
    print('Read-only. Positive is rightward in the image. Units are held ball radii per 100 ms.')
    print('Drop     Earlier   Read ms    Initial    Forecast    Seen later    Learned ms')
    def fmt(v):
        return '--' if v is None else f'{v:.2f}'
    for key,row in replay(track.read(StringIO(text))):
        p = row.get('pred',{})
        print(f"{key:8} {row['n']:7} {fmt(row.get('read')):>9} {fmt(p.get('initial')):>10} "
              f"{fmt(p.get('online')):>11} {fmt(row.get('lesson')):>13} {fmt(row.get('learned')):>13}")
    print('Apparent drift relative to the paddle. No motor output or contact verdict.')


if __name__=='__main__':
    main()
