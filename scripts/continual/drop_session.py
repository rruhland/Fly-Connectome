"""Find repeated passive drops in a saved stationary-camera recording."""
import argparse
from collections import deque
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import cv2
import numpy as np

from . import passive_view as view

NOTICE = ('Offline review only. Use an independently stationary paddle and camera. '
          'A plausible estimate cannot prove stillness or authorize a movement.')


def reference(window):
    if len(window)!=5 or any(ball is None or face is None for ball,face in window):
        return
    points = np.array([[*b,*f] for b,f in window])
    x,y,r,u,v,blade = np.median(points,axis=0)
    if (r>=10 and abs(x-u)<.75*blade and y>r and v-y>5*r
            and np.ptp(points[:,[0,1,3,4]],axis=0).max()<.18*r):
        return float(y),float(r),float(v-1.3*r)


def session(marks):
    history = view.History()
    window = deque(maxlen=5)
    held = flight = None
    total = balls = faces = ready = 0
    rows = []
    for i,(ball,face) in enumerate(marks):
        total += 1
        balls += int(ball is not None)
        faces += int(face is not None)
        if flight is not None:
            flight.append((ball,face))
            result = history.observe(flight)
            if result.get('issue')=='No complete descent, rebound and visible peak' and len(flight)<65:
                continue
            if 'ratio' in result:
                for key in ('low_frame','peak_frame'):
                    row[key] = start+result[key]
                row.update(ratio=result['ratio'],observed=result['observed'],pooled=result['pooled'])
            else:
                row['issue'] = result['issue']
            row['end'] = i
            flight = held = None
            window.clear()
            continue
        if held:
            y,r,contact = held
            if ball is None or face is None or ball[1]<y-.4*r:
                held = None
            elif ball[1]>y+.4*r:
                # The prediction was fixed on the preceding hold.
                rows.append(row)
                flight = [*snapshot,(ball,face)]
                assert len(flight)==i-start+1
                held = None
                continue
        window.append((ball,face))
        candidate = reference(window)
        if candidate:
            if held is None:
                ready += 1
            held = candidate
            snapshot = list(window)
            start = i-4
            y,r,contact = held
            drop = (contact-y)/r
            past = history.squares
            row = dict(start=start,forecast=i,prior=len(past),drop=drop,radius=r,contact=contact,
                       frozen=drop*view.PRIOR**2,latest=drop*(past[-1] if past else view.PRIOR**2),
                       predicted=drop*(mean(past) if past else view.PRIOR**2))
        elif held is not None:
            snapshot.append((ball,face))
            if i-start>6:
                held = None
    if flight is not None:
        row.update(issue='Recording ended before a complete rebound',end=total-1)
    if not total:
        raise ValueError('No decoded side frames')
    return dict(frames=total,ball_frames=balls,face_frames=faces,holds=ready,
                learned=len(history.squares),rows=rows)


def review(path,wrist=None):
    frames = view.images(path)
    duplicates = 0
    duplicate = False
    def decoded():
        nonlocal duplicates,duplicate
        previous = None
        for frame in frames:
            fingerprint = sha256(frame.tobytes()).digest()
            duplicate = fingerprint==previous
            duplicates += int(duplicate)
            previous = fingerprint
            yield frame

    def tracked():
        for marks in view.track(decoded()):
            yield (None,None) if duplicate else marks
    try:
        report = session(tracked())
    finally:
        frames.close()
    report.update(notice=NOTICE,duplicates=duplicates)
    if wrist is not None:
        images = view.images(wrist)
        try:
            report['wrist'] = view.view.inspect(images,True)
        finally:
            images.close()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('side',type=Path,help='Saved 640 x 480 side video or folder of numbered pictures')
    parser.add_argument('--wrist',type=Path,help='Optional wrist footage in original camera orientation')
    parser.add_argument('--json',action='store_true')
    args = parser.parse_args()
    try:
        report = review(args.side,args.wrist)
    except (OSError,ValueError,cv2.error) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(report,allow_nan=False))
        return
    print(NOTICE)
    print(f"Side view, {report['ball_frames']} ball and {report['face_frames']} paddle marks "
          f"in {report['frames']} frames. Repeated frames ignored {report['duplicates']}.")
    if 'wrist' in report:
        c = report['wrist']['counts']
        print(f"Wrist view checked separately, ball visible in {c['ball']}/{c['total']} frames. No synchronization assumed.")
    print(f"Tracked {len(report['rows'])} descents from a hold. Learned from {report['learned']} rebounds.")
    if not report['rows']:
        print('Check the side view for a centered orange ball held above the whole paddle for five clear frames.')
    for row in report['rows']:
        print(f"Frames {row['start']} to {row['end']} (zero-based), {row['prior']} earlier observations.")
        if 'issue' in row:
            print('  Skipped. '+row['issue'])
        else:
            print(f"  Peak height in ball radii, initial {row['frozen']:.2f}, recent {row['latest']:.2f}, "
                  f"pooled {row['predicted']:.2f}, observed {row['observed']:.2f}.")
            print(f"  Low at {row['low_frame']}, peak at {row['peak_frame']}, apparent rebound {row['ratio']:.3f}.")


if __name__=='__main__':
    main()
