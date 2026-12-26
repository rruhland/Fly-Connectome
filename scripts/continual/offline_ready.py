"""Review a saved SO-101 session and carry separate arm and camera experience."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from math import isfinite
from pathlib import Path
import re
from statistics import mean
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from . import setup_review as setup,rise_review as eye,descent_clock as fall

VERSION = 'so101-offline-replay-v1'
PRIOR = eye.PRIOR.parent.parent/'cl1215_descent_clock/results.json'
NOTICE = ('Offline replay only. No camera or motor connection. Visible lows cannot establish contact, '
          'safe movement or readiness. Keep the saved examples local.')


def blank():
    return dict(history=[],responses=0,ratio_sum=0.,rises=0,offset_sum=0.)


def validate(camera):
    if not isinstance(camera,dict) or set(camera)!=set(blank()):
        raise ValueError('Invalid camera history')
    seen = camera['history']
    if (not isinstance(seen,list) or any(not isinstance(k,str) or not re.fullmatch('[0-9a-f]{64}',k)
                                         for k in seen) or len(seen)!=len(set(seen))):
        raise ValueError('Invalid camera fingerprints')
    for count,field in [('responses','ratio_sum'),('rises','offset_sum')]:
        n,s = camera[count],camera[field]
        if (type(n) is not int or not 0<=n<=len(seen) or type(s) not in (float,int)
                or not isfinite(s) or (not n and s) or (field=='ratio_sum' and s<0)):
            raise ValueError('Invalid camera statistics')


def timing(raw,camera,records=None):
    prior = json.loads(PRIOR.read_text())
    g,ratio = prior['g'],prior['ratio']
    weights = eye.weights()
    timings = []
    order = {k:j for j,k in enumerate(records or {})}
    last = -1
    checked = eye.review(StringIO(raw))
    for (key,marks),r in zip(eye.return_track.read(StringIO(raw)),checked,strict=True):
        if records is not None:
            if key not in order or order[key]<=last:
                raise ValueError('Check camera IDs against the order in readings.csv')
            last = order[key]
            if any(m.read>=0 and m.read not in records[key] for m in marks):
                raise ValueError(f'Camera and arm reads do not match on {key}')
        seq = [[0. if v==0 else v for v in (m.frame,m.read,m.gap,m.dx)] for m in marks]
        digest = sha256(json.dumps(seq,allow_nan=False).encode()).hexdigest()
        if digest in camera['history']:
            raise ValueError('Repeated camera activation in this profile')
        camera['history'].append(digest)
        pair = fall.prefix(marks,0)
        current = fall.equivalent(pair,g) if pair else None
        row = dict(id=key,state=r['state'],prior=camera['responses'],rise_prior=camera['rises'])
        timings.append(row)
        if current:
            first,duration = current
            learned = (ratio+camera['ratio_sum'])/(1+camera['responses'])
            row.update(frozen=first+2*duration*ratio,early=first+2*duration*learned)
        if r['state']!='in window':
            continue
        base = 250.+float(np.dot(r['x'],weights))
        row.update(read=r['at'],revised=r['first']+base+camera['offset_sum']/(1+camera['rises']))
        if 'interval' in r:
            row.update(observed=r['first']+r['interval'],confirmed=r['learned'])
            if current:
                camera['responses'] += 1
                camera['ratio_sum'] += r['interval']/(2*duration)
            camera['rises'] += 1
            camera['offset_sum'] += r['interval']-base
    validate(camera)
    later = [r for r in timings if 'observed' in r and 'early' in r and r['prior']]
    errors = {k:mean(abs(r[k]-r['observed']) for r in later) for k in ('frozen','early','revised') if later}
    return dict(rows=timings,lessons=camera['responses'],revisions=camera['rises'],
                later=len(later),errors=errors,advice=eye.summarize(checked)['advice'])


def review(root,resume=None,save=None,new_view=False):
    arm,camera = None,blank()
    if resume:
        memory = json.loads(resume.read_text())
        if not isinstance(memory,dict) or memory.get('version')!=VERSION:
            raise ValueError('Use a profile saved with offline_ready')
        arm = memory['arm']
        if arm is not None:
            setup.Memory(arm)
        if not new_view:
            camera = memory['camera']
            validate(camera)
    report = dict(notice=NOTICE)
    optical,motor = root/'optical.csv',root/'readings.csv'
    if optical.is_file():
        records = None
        if motor.is_file():
            records = {k:{t for t,_,_ in tape} for k,tape in
                       setup.tool.logs.read(StringIO(motor.read_text(encoding='utf-8-sig')))}
        report['camera'] = timing(optical.read_text(encoding='utf-8-sig'),camera,records)
    if any((root/name).exists() for name in ('empty.png','side','wrist','readings.csv')):
        with TemporaryDirectory() as work:
            previously,next_profile = None,None
            if motor.is_file():
                if arm is not None:
                    previously = Path(work)/'before.json'
                    previously.write_text(json.dumps(arm,allow_nan=False))
                next_profile = Path(work)/'after.json'
            data = setup.review(root,previously,next_profile)
            data.pop('notice')
            report.update(data)
            if next_profile:
                arm = json.loads(next_profile.read_text())
    if len(report)==1:
        raise ValueError('No saved pictures or CSVs found in the export folder')
    json.dumps(report,allow_nan=False)
    if save:
        if not ('camera' in report or 'motion' in report):
            raise ValueError('Saving a profile requires a recording')
        payload = json.dumps(dict(version=VERSION,camera=camera,arm=arm),allow_nan=False)
        with save.open('x',encoding='utf-8') as out:
            out.write(payload+'\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--resume',type=Path,help='Local offline_ready profile for this arm')
    parser.add_argument('--save',type=Path,help='New local profile file, includes recent joint examples')
    parser.add_argument('--new-view',action='store_true',help='Clear camera lessons, keep arm memory')
    parser.add_argument('--json',action='store_true')
    args = parser.parse_args()
    try:
        r = review(args.folder,args.resume,args.save,args.new_view)
    except (OSError,ValueError,KeyError,TypeError,OverflowError,csv.Error,cv2.error,np.linalg.LinAlgError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(r,allow_nan=False))
        return
    print(NOTICE)
    if 'placement' in r:
        print('Estimate assumes a 152 mm paddle and 540 px focal length.')
        print(r['placement']['advice'])
    if 'held' in r:
        for k in ('side','wrist'):
            v = r['held'][k]['counts']
            print(f"{k.title()} saw the ball in {v['ball']} of {v['total']} pictures.")
        for line in r['held']['advice']:
            print(line)
    if 'motion' in r:
        m = r['motion']
        v = m['corrected']['all']
        print(f"{m['activations']} arm attempts in memory. This replay averaged {v['mae']:.4f}° "
              f"next-read error and predicted {v['correct']} of {v['reversals']} abrupt turns, {v['false']} false.")
    if 'camera' in r:
        c = r['camera']
        print('Second visible low in ms from activation. A dash means unavailable.')
        fields = ('frozen','early','revised','observed')
        print('Attempt      Frozen    Adapted     At rise   Observed    First low')
        for row in c['rows']:
            v = ''.join(f'{row[k]:10.0f}' if k in row else '         —' for k in fields)
            print(f"{row['id']:<9}{v}    {row['state']}")
        if c['later']:
            print(f"Mean absolute errors over {c['later']} later attempts in the same order (ms) "
                  +', '.join(f"{c['errors'][k]:.1f}" for k in fields[:3]))
        print(f"{c['lessons']} descent and {c['revisions']} rise lessons in camera memory.")
        for line in c['advice']:
            print(line)
    if args.save:
        print(f'Saved {args.save}')


if __name__=='__main__':
    main()
