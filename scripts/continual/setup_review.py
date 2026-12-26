"""Review saved SO-101 camera images and joint readings in a local export folder."""
import argparse
import csv
from io import StringIO
import json
from pathlib import Path

import cv2
import numpy as np

from . import arm_profile as tool,frame_fit,held_frame,profile_turns as turns
from .cross_axis import STEP

VERSION = 'so101-motion-examples-v1'
LIMIT = 512
NOTICE = ('Offline review only. No camera or motor connection. This cannot authorize a release, '
          'movement or stop. Saved memory contains motion examples. Keep it local to one arm and cadence.')


class Memory:
    """Predict measured increments from the current target and completed receipts."""
    def __init__(self,saved=None):
        if saved is not None and not isinstance(saved,dict):
            raise ValueError('Expected a profile object')
        if saved is None or saved.get('version')==tool.VERSION:
            self.linear = tool.Profile(saved)
            self.history = np.empty((0,39))
        else:
            if saved.get('version')!=VERSION or not isinstance(saved.get('linear'),dict):
                raise ValueError('Unknown motion memory')
            self.linear = tool.Profile(saved['linear'])
            rows = saved['examples']
            self.history = np.asarray(rows,float)
            if not isinstance(rows,list) or len(rows)>LIMIT or self.history.shape!=(len(rows),39) or not np.isfinite(self.history).all():
                raise ValueError('Invalid motion examples')
        self.reset()

    def reset(self):
        self.last = None
        self.u = np.zeros(3)
        self.dq = np.zeros((3,4))
        self.taps = np.zeros((3,8))

    def save(self):
        if not len(self.history):
            return self.linear.save()
        return dict(version=VERSION,linear=self.linear.save(),examples=self.history.tolist())

    def tick(self,u,q):
        """Read q, incorporate the last outcome if present, then predict from u."""
        m = self.linear.model
        if self.last is not None:
            y = q-self.last
            record = np.concatenate((self.dq.ravel(),self.taps.ravel(),y))
            self.history = np.vstack((self.history[1-LIMIT:],record))
            if self.taps.any():
                m.update(self.taps,y)
                self.linear.updates += 1
            self.dq[:,1:] = self.dq[:,:-1].copy()
            self.dq[:,0] = y
        self.taps[:,1:] = self.taps[:,:-1].copy()
        self.taps[:,0] = u-self.u
        self.last,self.u = q.copy(),u.copy()
        linear = m.predict(self.taps)
        if not len(self.history):
            return linear,linear.copy()
        qdiff = self.history[:,:12]-self.dq.ravel()
        udiff = self.history[:,12:36].reshape(-1,3,8)[:,:,:4]-self.taps[:,:4]
        # Sum in the same order as the chronological reference, including ties.
        x = np.concatenate([qdiff.reshape(-1,3,4),udiff],axis=2).reshape(-1,24)
        d = np.einsum('ij,ij->i',x,x)
        nearest = np.argsort(d,kind='stable')[:3]
        selected = self.history[nearest]
        error = selected[:,-3:]-np.einsum('naj,aj->na',selected[:,12:36].reshape(-1,3,8),m.w.reshape(3,8))
        weight = 1/(STEP**2+d[nearest])
        return linear,linear+(weight/weight.sum())@error

    def follow(self,tape):
        token = tool.fingerprint(tape)
        if token in self.linear.past:
            raise ValueError('Repeated activation in this profile')
        if len(tape)<2 or tape[0][0]!=0 or any(tape[0][2]):
            raise ValueError('Expected two or more reads with relative time and encoder origin zero')
        self.reset()
        rows = []
        for i,(stamp,command,encoder) in enumerate(tape):
            u,q = np.asarray(command,float),np.asarray(encoder,float)
            if i:
                rows.append(dict(at=stamp,dt=stamp-tape[i-1][0],prediction=p.tolist(),linear=a.tolist(),
                                 change=(q-self.last).tolist(),held=not self.taps[:,0].any()))
            a,p = self.tick(u,q)
        self.linear.past.append(token)
        return rows


def readings(memory,stream):
    events,baseline,rows = [],[],[]
    for key,tape in tool.logs.read(stream):
        v = memory.follow(tape)
        events.extend(turns.events(key,v))
        old = [dict(t,prediction=t['linear']) for t in v]
        baseline.extend(turns.events(key,old))
        rows.append(dict(id=key,corrected=tool.grade(v),linear=tool.grade(old),opening=tool.grade(v[:5])))
    return dict(activations=len(memory.linear.past),updates=memory.linear.updates,examples=len(memory.history),
                rows=rows,corrected=turns.summary(events),linear=turns.summary(baseline))


def review(root,resume=None,save=None):
    report = dict(notice=NOTICE)
    empty,side,wrist,log = [root/k for k in ('empty.png','side','wrist','readings.csv')]
    if empty.is_file():
        report['placement'] = frame_fit.fit(next(held_frame.view.images(empty)))
        report['assumptions'] = dict(face_radius_mm=frame_fit.RADIUS_MM,focal_px=frame_fit.FOCAL)
    if side.exists() or wrist.exists():
        if not side.is_dir() or not wrist.is_dir():
            raise ValueError('Provide both side and wrist image folders for held-frame review')
        report['held'] = held_frame.review(held_frame.view.images(side),held_frame.view.images(wrist))
    if log.is_file():
        saved = json.loads(resume.read_text()) if resume else None
        if resume and saved is None:
            raise ValueError('Empty memory')
        memory = Memory(saved)
        report['motion'] = readings(memory,StringIO(log.read_text(encoding='utf-8-sig')))
        json.dumps(report,allow_nan=False)
        if save:
            payload = json.dumps(memory.save(),allow_nan=False)
            with save.open('x',encoding='utf-8') as output:
                output.write(payload+'\n')
    elif save or resume:
        raise ValueError('Need readings.csv to use motion memory')
    if len(report)==1:
        raise ValueError('Expected empty.png, side and wrist folders, or readings.csv')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--resume',type=Path,help='Earlier local motion memory or CL1194 profile')
    parser.add_argument('--save',type=Path,help='New local memory file. Includes recent joint examples.')
    parser.add_argument('--json',action='store_true')
    args = parser.parse_args()
    try:
        report = review(args.folder,args.resume,args.save)
    except (OSError,ValueError,TypeError,KeyError,csv.Error,OverflowError,cv2.error,np.linalg.LinAlgError) as e:
        parser.error(str(e))
    if args.json:
        print(json.dumps(report,allow_nan=False))
        return
    print(NOTICE)
    if 'placement' in report:
        print('Placement assumes a 152 mm paddle and 540 px focal length.')
        print(report['placement']['advice'])
    if 'held' in report:
        h = report['held']
        for k in ('side','wrist'):
            c = h[k]['counts']
            print(f"{k.title()} camera saw a ball in {c['ball']} of {c['total']} pictures.")
        for line in h['advice'] or ['No framing issue detected in this sample.']:
            print(line)
        print('The two folders do not establish synchronization.')
    if 'motion' in report:
        m = report['motion']
        print(f"{len(m['rows'])} new activations, {m['activations']} total, {m['examples']} stored examples.")
        for k in ('linear','corrected'):
            t = m[k]['all']
            print(f"{k.title()} error {t['mae']:.4f}°, {t['correct']} of {t['reversals']} abrupt turns predicted, "
                  f"{t['false']} false calls.")
        for e in m['corrected']['events']:
            if e['actual'] and not e['called']:
                print(f"Missed {e['axis']} turn at {e['at']:.1f} ms in activation {e['id']}"
                      +(' with unchanged targets.' if e['held'] else '.'))
        if args.save:
            print(f'Saved {args.save}')


if __name__=='__main__':
    main()
