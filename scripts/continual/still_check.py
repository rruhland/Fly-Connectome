"""Inspect five saved empty-paddle stills per camera without accessing a device."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import cv2
import numpy as np
from . import desk_marks as marks

ROOT = Path(__file__).resolve().parents[2]/'artifacts/cl1425_still_check'
NOTICE = ('Offline visual estimate from simulation. No physical calibration, adjustment, '
          'release decision or motor connection.')
SUFFIXES = {'.jpg','.jpeg','.png','.bmp'}


def packets(path):
    if not path.is_dir():
        raise ValueError('Expected a folder of saved images')
    files = sorted(p for p in path.iterdir() if p.suffix.lower() in SUFFIXES)
    if len(files)<5:
        raise ValueError('At least five separate pictures are needed per camera')
    return [p.read_bytes() for p in files[:5]]


def feature(image,wrist):
    if image.shape!=(480,640,3) or image.dtype!=np.uint8:
        raise ValueError('Use original 640 x 480 color frames, without resizing or rotating')
    if wrist:
        image = cv2.rotate(image,cv2.ROTATE_90_COUNTERCLOCKWISE)
    center,shape = marks.black_face(image)
    if shape is None:
        return None
    vals,v = np.linalg.eigh(shape)
    if vals[0]<=0 or abs(v[0,1])<1.e-8:
        return None
    if not wrist:
        return [*center,math.degrees(math.atan(v[1,1]/v[0,1])),*np.sqrt(vals)]
    axis = v[:,0] if v[1,0]>=0 else -v[:,0]
    height = (center-np.array(image.shape[1::-1])/2)@axis
    return [np.sqrt(vals[0]/vals[1]),height,*center,np.sqrt(vals[1]),math.degrees(math.atan2(*axis))]


def read(batch,wrist):
    if len(batch)!=5:
        raise ValueError('Expected five images')
    seen,values = set(),[]
    for raw in batch:
        img = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
        if img is None:
            raise ValueError('Cannot decode an image')
        seen.add(sha256(img.tobytes()).digest())
        obs = feature(img,wrist)
        if obs:
            values.append(obs)
    flags = []
    if len(seen)!=len(batch):
        flags.append('duplicate image')
    if len(values)<5:
        flags.append('dark face or red rim missing')
    else:
        s = slice(2,4) if wrist else slice(0,2)
        if np.ptp(np.array(values)[:,s],axis=0).max()>3:
            flags.append('paddle center moved more than three pixels')
    x = None if flags else np.median(values,axis=0).tolist()
    return dict(count=len(values),distinct=len(seen),flags=flags),x


def score(model,x):
    z = (np.array(x)-model['center'])/model['scale']
    return float(model['offset']+z@model['w'])


def compare(x,policy):
    m = policy['models']['both']
    z = (np.array(x)-m['center'])/m['scale']
    train = (np.array(policy['examples'])-m['center'])/m['scale']
    distances = np.linalg.norm(train[:,None]-train,axis=-1)
    np.fill_diagonal(distances,np.inf)
    cutoff = float(np.quantile(distances.min(axis=1),.95))
    nearest = float(np.linalg.norm(train-z,axis=1).min())
    return dict(distance=nearest,cutoff=cutoff,unfamiliar=nearest>cutoff)


def review(side,wrist,policy):
    a,s = read(side,False)
    b,w = read(wrist,True)
    out = dict(notice=NOTICE,side=a,wrist=b,estimate=None)
    if w and s:
        m = policy['models']
        out['estimate'] = dict(apparent_degrees=score(m['both'],w+s),
                               disagreement_degrees=abs(score(m['external'],s)-score(m['wrist'],w)),
                               **compare(w+s,policy))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('side',type=Path)
    parser.add_argument('wrist',type=Path)
    parser.add_argument('--json',action='store_true')
    args = parser.parse_args()
    try:
        if args.side.resolve()==args.wrist.resolve():
            raise ValueError('Use separate external and wrist folders')
        report = review(packets(args.side),packets(args.wrist),json.loads((ROOT/'model.json').read_text()))
    except (ValueError,OSError,cv2.error) as e:
        parser.error(str(e))
    if args.json:
        print(json.dumps(report,allow_nan=False))
        return
    print(NOTICE)
    for k in ('side','wrist'):
        print(f"{k.title()} camera found the paddle in {report[k]['count']}/5 images.")
        for flag in report[k]['flags']:
            print(f"Check the {k} view for this issue → {flag}.")
    m = report['estimate']
    if m is None:
        print('Insufficient stable pictures. No estimate.')
    else:
        print(f"Apparent tilt {m['apparent_degrees']:+.2f}°. Single views differ by {m['disagreement_degrees']:.2f}°.")
        if m['unfamiliar']:
            print('Unusual appearance compared with simulated training views.')
        print('Do not use these numbers to move the arm or decide that a drop is safe.')


if __name__=='__main__':
    main()
