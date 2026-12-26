"""Estimate an apparent passive rebound from each saved fixed-camera clip."""
import argparse
import json
from math import sqrt
from pathlib import Path
from statistics import mean

import cv2
import numpy as np

from . import held_view as view

PRIOR = .6591383105664117
NOTICE = ('Offline image estimate for a stationary paddle only. Perspective, spin, tracking errors '
          'and paddle motion affect this ratio. No motor connection or readiness decision.')


def images(path):
    if path.is_dir():
        yield from view.images(path)
        return
    if not path.is_file() or path.suffix.lower() not in ('.mp4','.mov','.avi','.mkv'):
        raise ValueError('Expected a local video or folder of ordered side pictures')
    stream = cv2.VideoCapture(str(path.resolve()))
    try:
        if not stream.isOpened():
            raise ValueError('Cannot decode local video')
        while True:
            ok,frame = stream.read()
            if not ok:
                break
            yield frame
    finally:
        stream.release()


def track(frames):
    marks = view.marks
    tracker = marks.PersistentStreak()
    for i,image in enumerate(frames):
        if image.shape!=(480,640,3) or image.dtype!=np.uint8:
            raise ValueError('Expected original 640 x 480 side pictures')
        # Use frame order as the tracker clock. No timing enters the height ratio.
        ball = tracker.locate(i/30,image)
        if ball is None:
            ball = marks.small_recovery(tracker,i/30,image)
        face,shape = marks.black_face(image)
        if face is not None:
            face = [*face,np.sqrt(np.linalg.eigvalsh(shape)[-1])]
        yield ball,face


class History:
    def __init__(self):
        self.squares = []

    def observe(self,marks):
        rows = iter(marks)
        result = dict(prior=len(self.squares))
        def reject(reason):
            return dict(result,issue=reason)
        hold = []
        for i,(ball,face) in enumerate(rows):
            if ball is None or face is None:
                hold.clear()
                continue
            hold = (hold+[[*ball,*face]])[-5:]
            if len(hold)<5:
                continue
            x,y,r,u,v,blade = np.median(hold,axis=0)
            if (r>=10 and abs(x-u)<.75*blade and y>r and v-y>5*r and
                np.ptp(hold,axis=0)[[0,1,3,4]].max()<.18*r):
                break
        else:
            return reject('No steady five-frame hold above the paddle')
        # Face centre to ball centre at contact, in held ball radii.
        contact = v-1.3*r
        height = float((contact-y)/r)
        ref = mean(self.squares) if self.squares else PRIOR**2
        result.update(held_frame=i,drop=height,frozen=height*PRIOR**2,
                      predicted=height*ref,latest=height*(self.squares[-1] if self.squares else ref))
        low = crest = None
        missing = refs = 0
        descending = False
        for j,(ball,face) in enumerate(rows,i+1):
            if face is not None:
                if np.hypot(face[0]-u,face[1]-v)>.4*r or abs(face[2]-blade)>.12*blade:
                    return reject('Paddle or camera appears to move')
                refs += 1
            if ball is None:
                missing += 1
                if missing>1:
                    return reject('Lost ball track')
                continue
            missing = 0
            if abs(ball[0]-u)>blade or not .55*r<ball[2]<2*r:
                return reject('Ball left the visible paddle area or changed size')
            gap = float((contact-ball[1])/r)
            if gap<-.9:
                return reject('Ball continued below the paddle')
            if not descending:
                descending = height-gap>.4
                if not descending:
                    continue
            if low is None or gap<low[1]:
                low = j,gap
                crest = None
                continue
            if low[1]>2.3 or gap<low[1]+.45 and not crest:
                continue
            if crest is None or gap>crest[1]:
                crest = j,gap
                continue
            if crest[1]-gap<.15:
                continue
            if low[0]-i<3 or crest[0]-low[0]<2 or refs<3:
                return reject('Insufficient evidence around the rebound')
            observed = crest[1]
            ratio = sqrt(observed/height) if observed>0 else 0.
            if not .15<ratio<1:
                return reject('Peak inconsistent with a passive bounce')
            self.squares.append(ratio**2)
            return dict(result,low_frame=low[0],peak_frame=crest[0],observed=observed,
                        ratio=ratio,pooled=sqrt(mean(self.squares)))
        return reject('No complete descent, rebound and visible peak')


def review(paths):
    history = History()
    results = []
    for path in paths:
        frames = images(path)
        try:
            results.append(dict(clip=path.name,**history.observe(track(frames))))
        finally:
            frames.close()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('clips',type=Path,nargs='+',help='Local clips from one setup in chronological order')
    parser.add_argument('--json',action='store_true')
    args = parser.parse_args()
    try:
        rows = review(args.clips)
    except (ValueError,OSError,cv2.error) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(dict(notice=NOTICE,rows=rows),allow_nan=False))
        return
    print(NOTICE)
    print('Heights use held ball radii. Frame numbers start at zero.')
    for r in rows:
        print(r['clip'])
        if 'issue' in r:
            print('  No estimate. '+r['issue'])
        else:
            print(f"  Low and peak frames {r['low_frame']} and {r['peak_frame']}. Observed peak {r['observed']:.2f}.")
            if r['prior']:
                print(f"  Peak predictions from initial model {r['frozen']:.2f}, "
                      f"last clip {r['latest']:.2f}, pooled history {r['predicted']:.2f}.")
            else:
                print(f"  Initial peak prediction {r['frozen']:.2f}.")
            print(f"  Apparent rebound {r['ratio']:.3f}, pooled {r['pooled']:.3f} over {r['prior']+1} clips.")


if __name__=='__main__':
    main()
