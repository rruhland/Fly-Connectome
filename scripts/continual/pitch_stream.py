"""CL1390. Offline numeric Ready records, one observation and receipt at a time."""
import argparse
from collections import deque
import json
from pathlib import Path

import numpy as np

from .ready_return import Motor,arm,base
from .ready_feedback import STEP,Vision,clip,forecast,mark,number,pitch

NOTICE = ('Offline replay only. Commands are relative pitch proposals without the absolute '
          'hardware envelope. No arm connection, release detection or stop decision.')


def frame(sample,marks,wrist,blade):
    read,stamp = number(sample['sampled']),number(sample['stamp'])
    if stamp>read:
        raise ValueError('Camera stamp later than delivery')
    face,ball,hand = marks
    if face is not None and len(face)==2:
        if not blade or len(blade)!=3 or not 45<number(blade[2])<178:
            raise ValueError('Need the resting blade survey')
        face = [*face,blade[2]]
    valid = False
    if hand and wrist is not None:
        u,v,r = map(number,hand[:3])
        when,processed = map(number,wrist)
        valid = (0<=u<480 and 0<=v<640 and r>0 and when<=processed<=read
                 and 0<=read-when<=.068)
    return read,stamp,mark(face),mark(ball),valid


class Attempt:
    """No access to later exchanges. Times are host seconds, angles in radians."""
    def __init__(self,model,motor,body,delay):
        self.model,self.motor,self.body,self.delay = model,motor,body,delay
        self.vision = Vision()
        self.history = deque(maxlen=28)
        self.last = self.frame_time = self.delivery = self.start = self.ref = None
        self.pending = self.opening = self.approach = self.revised = None
        self.tape = []
        self.expired = self.skipped = False
        self.position = np.zeros(3)

    def _update(self,now):
        fit = forecast(self.vision.window,self.model['table'],self.delay)
        if fit is None or self.revised is not None or self.skipped:
            return
        at,speed = fit
        if self.approach:
            impact,incoming = self.approach
            if now>impact and at>impact+5/60:
                # The last approach and the rebound were both observed.
                # No interpolation across missing or future readings.
                k = min(range(len(self.history)),key=lambda j:abs(self.history[j][0]-impact))
                if 0<k<len(self.history)-1:
                    lo,a = self.history[k-1]
                    mid = self.history[k][0]
                    hi,b = self.history[k+1]
                    if lo<impact<hi and mid-lo<=.085 and hi-mid<=.085:
                        speed_tool = (b-a)@self.model['lever']/(hi-lo)/1000
                        if speed_tool+incoming>.25:
                            self.revised = at,float(clip((speed-speed_tool)/(speed_tool+incoming),.4,1.05))
                self.skipped = self.revised is None
        self.approach = fit

    def observe(self,now,q,ref,frames,*,activated):
        if self.pending is not None:
            raise ValueError('Previous receipt missing')
        now = number(now)
        if self.last is not None and now<=self.last:
            raise ValueError('Nonmonotone joint readings')
        q,ref = np.array(pitch(q)),np.array(pitch(ref))
        if self.ref is not None and np.max(abs(self.ref-ref))>1.e-5:
            raise ValueError('Discontinuous pitch reference')
        seen = False
        for read,stamp,f,b,valid in frames:
            if not stamp<=read<=now or (self.frame_time is not None and
                       (stamp<=self.frame_time or read<self.delivery)):
                raise ValueError('Invalid camera delivery order')
            seen |= self.vision.read(stamp,f,b,valid)
            self.frame_time,self.delivery = stamp,read
        gap = self.last is not None and now-self.last>.085
        self.last = now
        self.pending = now,q,ref
        if not activated:
            if self.start is not None:
                raise ValueError('Activation moved backwards')
            if gap:
                self.history.clear()
            self.history.append((now,q))
            return None
        if self.start is None:
            self.start,self.origin,self.q0 = now,ref,q
            if gap:
                self.history.clear()
            gap = False
        if self.expired or gap or not self.vision.last or now-self.vision.last[0]>.120:
            self.expired = True
            return None
        self.history.append((now,q))
        if seen:
            self._update(now)
        if self.opening is None and self.approach:
            at,speed = self.approach
            t = at+2*speed*.55/(-self.model['table'][0][1])
            if speed*.55>.25 and now<t<now+14/30:
                self.opening = t,speed
        u = np.floor((ref-self.origin)/STEP+.5)
        v = u-self.position
        self.position = u
        if self.opening is None:
            return None
        if max(abs(u))>34 or max(abs(v))>8:
            return dict(state='outside range')
        at,ratio = self.revised or (self.opening[0],.55)
        h = (at-now)*30
        delta,blend = self.motor.propose(h,ratio,self.opening[1],self.body,[0]*3,u,v,.62)
        return dict(state='proposal',delta=delta,blend=blend,h=h,ratio=ratio)

    def receipt(self,issued):
        if self.pending is None:
            raise ValueError('Receipt without an observation')
        now,q,ref = self.pending
        self.ref = np.array(pitch(issued))
        self.pending = None
        if self.start is None:
            return None
        self.tape.append((1000*(now-self.start),tuple(self.ref-self.origin),tuple(q-self.q0)))
        return np.rint((self.ref-ref)/STEP).astype(int).tolist()


class Session:
    def __init__(self,saved=None,learn=True):
        self.arm = arm.Profile(saved)
        self.learn = learn
        self.model = json.loads(base.MODEL.read_text())
        self.motor = Motor()
        self.end = None

    def replay(self,data):
        if data.get('version')!=3 or data['summary'].get('demo'):
            raise ValueError('Need a non-demo Ready v3 record')
        active = data['active']
        if active is None:
            return dict(state='inactive',proposals=[])
        start = number(active)
        if self.end is not None and start<=self.end:
            raise ValueError('Need ordered attempts from one clock session')
        body = self.arm.model.w.reshape(3,8)[:,:3].sum(1).tolist()
        trial = Attempt(self.model,self.motor,body,.040)
        times = data.get('onset',{}).get('wrist')
        if times is None:
            raise ValueError('Missing wrist availability times in onset.wrist')
        frames = iter(zip(data['samples'],data['marks'],times,strict=True))
        following = next(frames,None)
        blade = data.get('survey',{}).get('blade')
        proposals = []
        excluded = 0
        for exchange in data['exchanges']:
            now = number(exchange['sampled'])
            batch = []
            while following and number(following[0]['sampled'])<=now:
                batch.append(frame(*following,blade))
                following = next(frames,None)
            p = trial.observe(now,exchange['q'],exchange['ref'],batch,activated=now>=start)
            actual = trial.receipt(exchange['issued'])
            if p and p['state']=='proposal':
                proposals.append(dict(p,ms=(now-start)*1000,issued=actual))
            elif p:
                excluded += 1
        if trial.start!=start or len(trial.tape)<2:
            raise ValueError('Missing activation or pitch history')
        if any(not 20<=b[0]-a[0]<=50 for a,b in zip(trial.tape,trial.tape[1:])):
            raise ValueError('Motion profile expects 20–50 ms encoder intervals')
        if following:
            raise ValueError('Camera delivery after last exchange')
        # A malformed or interrupted log must leave long-term memory untouched.
        if self.learn:
            updated = arm.Profile(self.arm.save())
            updated.follow(trial.tape)
            self.arm = updated
        self.end = trial.last
        return dict(state='forecast' if trial.opening else 'no forecast',proposals=proposals,
                    excluded=excluded,body=body)


def main():
    parser = argparse.ArgumentParser(description=NOTICE)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--save',type=Path,help='Create a new arm profile. Never overwrite a file.')
    parser.add_argument('--json',action='store_true')
    args = parser.parse_args()
    try:
        saved = json.loads(args.resume.read_bytes()) if args.resume else None
        if args.resume and not isinstance(saved,dict):
            raise ValueError('Expected a saved arm profile')
        session = Session(saved)
        paths = sorted(args.folder.glob('*.json'))
        if not paths:
            raise ValueError('Need a directory of time-ordered Ready v3 drops')
        rows = [session.replay(json.loads(path.read_bytes())) for path in paths]
        if args.save:
            payload = json.dumps(session.arm.save(),allow_nan=False)
            with args.save.open('x') as f:
                f.write(payload+'\n')
    except (ValueError,KeyError,IndexError,TypeError,OSError,AttributeError,OverflowError,np.linalg.LinAlgError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(dict(notice=NOTICE,rows=rows),allow_nan=False))
        return
    print(NOTICE)
    for j,row in enumerate(rows,1):
        v = row['proposals']
        print(j,row['state'],'proposals',len(v),'same as recorded',sum(x['issued']==x['delta'] for x in v),
              'outside range',row.get('excluded',0))
    print('Recorded movements learned',len(session.arm.past))


if __name__=='__main__':
    main()
