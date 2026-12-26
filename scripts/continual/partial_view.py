"""Offline review of one or more saved clips of a stationary paddle."""
import argparse
import json
from math import sqrt
from pathlib import Path
from statistics import mean

import cv2
import numpy as np

from . import passive_view as held


def partial(rows):
    # Each row is a timestamp, a detected ball and a paddle ellipse.
    # Recover a virtual release height in the same projected units as
    # the visible rebound. The common time scale cancels from the vertex.
    def reject(reason):
        return dict(issue=reason)
    refs = [face for t,b,face in rows[:12] if face is not None]
    if len(refs)<4:
        return reject('Need a clearer stationary paddle at the start')
    u,v,blade = np.median(refs,axis=0)
    r = blade*20/76
    if r<10:
        return reject('Paddle too small in the side view')
    contact = v-1.3*r
    falling = []
    low = peak = None
    missing = 0
    for i,(t,b,face) in enumerate(rows):
        if face is not None and (np.hypot(face[0]-u,face[1]-v)>.4*r or abs(face[2]-blade)>.12*blade):
            return reject('Paddle or camera appears to move')
        if b is None:
            missing += 1
            if falling and missing>1:
                return reject('Lost track during flight')
            continue
        missing = 0
        x,y,size = b
        gap = float((contact-y)/r)
        if gap<-.9 or abs(x-u)>blade or not .5*r<size<2*r:
            return reject('Check ball position, paddle alignment and apparent size')
        if low is None or gap<low[1]:
            if peak:
                return reject('Lost first rebound peak')
            low = (i,gap)
            falling.append((t,gap))
            continue
        if low[1]>2.3 or (not peak and gap<low[1]+.45):
            continue
        if not peak or gap>peak[1]:
            peak = (i,gap)
            continue
        if peak[1]-gap<.15:
            continue
        if peak[0]-low[0]<2 or peak[1]-low[1]<1:
            return reject('Need a clearer rebound')
        # Exclude the low, which may average across the collision.
        arc = falling[:-1][-7:]
        if len(arc)<4 or arc[0][1]-arc[-1][1]<3:
            return reject('Need more of the descent. Move the camera back or raise its aim')
        t,h = np.array(arc).T
        s = (t-t[-1])/(t[-1]-t[0])
        a,b,c = np.polyfit(s,h,2)
        residual = np.max(np.abs(a*s*s+b*s+c-h))
        if a>=-.35 or residual>.2 or b>=0 or -b/(2*a)>-.75:
            return reject('Unclear fall. Check timing, dropped frames and tracking')
        height = float(c-b*b/(4*a))
        ratio = sqrt(peak[1]/height) if height>0 and peak[1]>0 else 0.
        if not .15<ratio<1 or not 4<height<30:
            return reject('Height inconsistent with a passive drop')
        return dict(method='fall',drop=height,low_frame=low[0],peak_frame=peak[0],
                    observed=peak[1],ratio=ratio,points=len(arc))
    return reject('Need a visible descent, low and rebound peak')


class History(held.History):
    def observe_clip(self,marks,times=None):
        marks = list(marks)
        if times is None:
            times = range(len(marks))
        if len(times)!=len(marks) or not np.isfinite(times).all() or (np.diff(times)<=0).any():
            raise ValueError('Need one increasing timestamp per frame')
        result = super().observe(marks)
        if 'issue' not in result:
            return dict(result,method='hold')
        if result['issue']!='No steady five-frame hold above the paddle':
            return result
        result = partial([(t,*row) for t,row in zip(times,marks,strict=True)])
        result['prior'] = len(self.squares)
        if 'issue' in result:
            return result
        height = result['drop']
        ref = mean(self.squares) if self.squares else held.PRIOR**2
        result.update(frozen=height*held.PRIOR**2,predicted=height*ref,
                      latest=height*(self.squares[-1] if self.squares else ref))
        self.squares.append(result['ratio']**2)
        return dict(result,pooled=sqrt(mean(self.squares)))


def review(paths):
    history = History()
    results = []
    for path in paths:
        stamps = path.with_name(path.name+'.times.txt')
        times = list(map(float,stamps.read_text().split())) if stamps.is_file() else None
        frames = held.images(path)
        try:
            result = history.observe_clip(held.track(frames),times)
        finally:
            frames.close()
        results.append(dict(clip=path.name,timing='file' if times is not None else 'uniform',**result))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('clips',type=Path,nargs='+',help='Chronological local clips from one fixed setup')
    parser.add_argument('--json',action='store_true')
    args = parser.parse_args()
    try:
        rows = review(args.clips)
    except (ValueError,OSError,cv2.error) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(dict(notice=held.NOTICE,rows=rows),allow_nan=False))
        return
    print(held.NOTICE)
    print('Uniform frame spacing assumed unless a .times.txt file accompanies the clip.')
    for r in rows:
        print(r['clip'],r['timing'])
        if 'issue' in r:
            print('  No estimate. '+r['issue'])
            continue
        print(f"  From {r['method']}. Low and peak frames {r['low_frame']} and {r['peak_frame']} (zero-based).")
        print(f"  Peak in ball radii, initial {r['frozen']:.2f}, recent {r['latest']:.2f}, "
              f"pooled {r['predicted']:.2f}, observed {r['observed']:.2f}.")
        print(f"  Apparent rebound {r['ratio']:.3f}, pooled {r['pooled']:.3f} over {r['prior']+1} clips.")


if __name__=='__main__':
    main()
