"""Offline camera framing check for saved 640 x 480 images of a held orange ball."""
import argparse
from collections import deque
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from . import desk_marks as marks
from .separation import Flank

SUFFIXES = {'.jpeg','.png','.jpg','.bmp'}


def images(path):
    files = sorted(p for p in path.iterdir() if p.suffix.lower() in SUFFIXES) if path.is_dir() else [path]
    if not files:
        raise ValueError(f'No saved pictures in {path}')
    for p in files:
        if not p.is_file() or p.suffix.lower() not in SUFFIXES:
            raise ValueError(f'Expected a local JPEG, PNG or BMP file at {p}')
        image = cv2.imdecode(np.frombuffer(p.read_bytes(),dtype=np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
        if image is None:
            raise ValueError(f'Cannot decode {p.name}')
        yield image


def inspect(frames,wrist=False):
    seen = set()
    window = deque(maxlen=5)
    counts = dict(total=0,duplicates=0,ball=0,paddle=0,aligned=0,left=0,right=0,both=0,stable=0)
    latest = {}
    for image in frames:
        if image.shape!=(480,640,3) or image.dtype!=np.uint8:
            raise ValueError('Use raw 640 x 480 color images from the camera without scaling or rotation')
        counts['total'] += 1
        digest = sha256(image.tobytes()).digest()
        if digest in seen:
            counts['duplicates'] += 1
            window.clear()
            latest = dict(issue='duplicate')
            continue
        seen.add(digest)
        latest = {}
        if wrist:
            image = cv2.rotate(image,cv2.ROTATE_90_COUNTERCLOCKWISE)
            ball = marks.LightTrack().locate(0.,image)
        else:
            ball = marks.orange_ball(image)
        counts['ball'] += int(ball is not None)
        if ball:
            latest['ball_px'] = [round(float(v),2) for v in ball]
        if wrist:
            continue
        face,shape = marks.black_face(image)
        if face is not None:
            counts['paddle'] += 1
            latest['face_px'] = [round(float(v),2) for v in face]
        if not ball or face is None:
            window.clear()
            continue
        scale = float(np.sqrt(np.linalg.eigvalsh(shape)[-1]))
        aligned = abs(ball[0]-face[0])<.75*scale and ball[1]<face[1]
        if not aligned:
            window.clear()
            continue
        counts['aligned'] += 1
        window.append(ball)
        x,y,r = np.median(window,axis=0)
        stable = len(window)==5 and r>=10 and np.ptp(np.asarray(window)[:,:2],axis=0).max()<.18*r
        if not stable:
            x,y,r = ball
        edges = [bool(Flank(image,x,y,r,s).valid) for s in (-1,1)]
        counts['left'] += int(edges[0])
        counts['right'] += int(edges[1])
        counts['both'] += int(all(edges))
        counts['stable'] += int(stable)
        latest.update(edges=edges,steady=bool(stable))
    if not counts['total']:
        raise ValueError('No images')
    hints = []
    if counts['duplicates']:
        hints.append('Repeated frames found. Check capture freshness.')
    if 'ball_px' not in latest:
        hints.append('No current orange ball mark. Check ball color, exposure and framing.')
    if not wrist:
        if 'face_px' not in latest:
            hints.append('Paddle mark missing. Check that the dark face and red rim are fully visible.')
        elif 'ball_px' in latest and 'edges' not in latest:
            hints.append('The ball does not appear above the central part of the paddle in this view.')
        if 'edges' in latest and not all(latest['edges']):
            missing = ' and '.join(k for k,v in zip(('left','right'),latest['edges']) if not v)
            hints.append(f'Poor edge visibility on image {missing}. Check occlusion or use a plain contrasting background.')
        if not latest.get('steady'):
            hints.append('No stable five-frame side reference. Use a sequence of distinct stationary images.')
    return dict(counts=counts,latest=latest,hints=hints)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('side',type=Path,help='Saved side still or folder of ordered stills')
    parser.add_argument('--wrist',type=Path,help='Optional saved raw gripper stills before left rotation')
    parser.add_argument('--json',action='store_true')
    args = parser.parse_args()
    try:
        reports = dict(side=inspect(images(args.side)))
        if args.wrist:
            reports['wrist'] = inspect(images(args.wrist),True)
    except (OSError,ValueError,cv2.error) as e:
        parser.error(str(e))
    notice = 'Framing only. No motor access, release detection, timing validation or safety clearance.'
    if args.json:
        print(json.dumps(dict(notice=notice,views=reports),allow_nan=False))
        return
    print(notice)
    for k,v in reports.items():
        c = v['counts']
        print(f"{k.title()} camera, {c['total']} images, {c['ball']} ball detections")
        if k=='side':
            print(f"  Paddle in {c['paddle']}, both side edges visible in {c['both']}, stable windows {c['stable']}")
        for line in v['hints']:
            print('  '+line)


if __name__=='__main__':
    main()
