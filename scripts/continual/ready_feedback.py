"""Offline short-rebound feedback for numeric Ready v3 files. No device APIs."""
import argparse
from collections import deque
from math import degrees,exp,floor,isfinite,sqrt,tanh
import json
from pathlib import Path
from statistics import median

MODEL = Path(__file__).resolve().with_name('model.json')
if not MODEL.is_file():
    MODEL = Path(__file__).resolve().parents[2]/'artifacts/cl1300_ready_feedback/model.json'
NOTICE = ('Offline short-flight replay. Proposals use the recorded command history. '
          'No release decision, motion, contact verification or safety assessment.')
STEP = 360/4096


def number(x):
    if type(x) not in (int,float) or not isfinite(x):
        raise ValueError('Expected finite numbers')
    return float(x)


def clip(v,lo,hi):
    return max(lo,min(v,hi))


def mean(a):
    return sum(a)/len(a)


def pitch(x):
    if len(x)<4:
        raise ValueError('Incomplete pitch readings')
    v = [number(q) for q in x[1:4]]
    if max(map(abs,v))>6.284:
        raise ValueError('Expected radians')
    return [degrees(q) for q in v]


def mark(x):
    if x is None:
        return None
    u,v,r = map(number,x[:3])
    if not 0<=u<640 or not 0<=v<480 or r<=0:
        raise ValueError('Expected 640 by 480 detections with positive radius')
    return u,v,r


def forecast(rows,table,delay):
    if len(rows)<3:
        return
    time,y,z = zip(*rows)
    t = [s-mean(time) for s in time]
    norm = sum(s*s for s in t)
    def slope(x):
        return sum(a*b for a,b in zip(t,x))/norm
    dy,dz = slope(y),slope(z)
    # Interpolate the acceleration learned on the moving ball in table tennis.
    k = min(4*sqrt(dy*dy+dz*dz),len(table)-1)
    i = min(int(k),len(table)-2)
    a,b = [p+(q-p)*(k-i) for p,q in zip(table[i],table[i+1])]
    g = b+a*dz
    half = [s*s/2 for s in t]
    w = dz-g*slope(half)
    v = w+g*t[-1]
    gap = mean(z)+w*t[-1]+g*(half[-1]-mean(half))-.026
    disc = v*v-2*g*gap
    if disc<=0 or g>=0:
        return
    speed = sqrt(disc)
    dt = 2*gap/(speed-v) if v<0 else (-speed-v)/g
    if 0<dt<14/30:
        return time[-1]-delay+dt,speed


class Vision:
    def __init__(self):
        self.lock = self.previous = self.last = None
        self.held,self.window = [],deque(maxlen=6)

    def read(self,stamp,face,ball,wrist):
        if self.lock is None:
            if face and ball and wrist and abs(ball[0]-face[0])<.75*face[2]:
                self.held.append((face[0],face[1],ball[2]))
                if len(self.held)==5:
                    self.lock = tuple(map(median,zip(*self.held)))
            else:
                self.held.clear()
            return False
        u,v,r = self.lock
        if not ball or not .5*r<ball[2]<1.85*r:
            self.previous = None
            return False
        y,z = .02*(ball[0]-u)/r,.02*(v-ball[1])/r
        prev,self.previous = self.previous,(stamp,z)
        if not prev or stamp-prev[0]>.085:
            return False
        speed = (z-prev[1])/(stamp-prev[0])
        if self.last and (stamp-self.last[0]>.085 or speed-self.last[1]>.65):
            self.window.clear()
        self.window.append((stamp,y,z))
        self.last = stamp,speed
        return True


def increment(w,h,ratio,u,v):
    x = [1,tanh((h-4)/2),(h-4)/4,(ratio-.52)/.06,mean(u)/20,mean(v)/8]
    out = []
    for p,delta,column in zip(u,v,zip(*w),strict=True):
        raw = sum(a*b for a,b in zip(x,column))
        speed = clip(floor(raw+.5),max(-8,delta-7),min(8,delta+7))
        out.append(clip(p+speed,-34,34)-p)
    return out


class Memory:
    def __init__(self,initial=.55):
        self.values = deque([initial],maxlen=128)

    def predict(self):
        weights = [exp(-((y-self.values[-1])/.04)**2) for y in self.values]
        return sum(y*w for y,w in zip(self.values,weights))/sum(weights)


class Replay:
    def __init__(self,model=None,delay_ms=40,initial=.55):
        self.model = model if model is not None else json.loads(MODEL.read_text())
        if not 20<=number(delay_ms)<=80 or not .4<=number(initial)<=1.05:
            raise ValueError('Check delay or starting ratio')
        self.delay = delay_ms/1000
        self.memory = Memory(initial)
        self.end = None

    def drop(self,data):
        if data.get('version')!=3 or data.get('summary',{}).get('demo'):
            raise ValueError('Expected a non-demo numeric Ready v3 drop')
        if data.get('active') is None:
            return dict(state='inactive',proposals=[])
        start = number(data['active'])
        if self.end is not None and start<=self.end:
            raise ValueError('Use successive records from one clock session')
        frames = data['samples']
        times = data.get('onset',{}).get('wrist')
        if times is None:
            raise ValueError('Need wrist availability stamps from Ready onset.wrist')
        pending = deque()
        for s,m,clock in zip(frames,data['marks'],times,strict=True):
            read,stamp = number(s['sampled'])-start,number(s['stamp'])-start
            if stamp>read or pending and (read<pending[-1][0] or stamp<=pending[-1][1]):
                raise ValueError('Invalid camera delivery order')
            face,ball,hand = m
            # Native Ready keeps the two center coordinates in each mark
            # and the resting major radius in the separate desk survey.
            if face is not None and len(face)==2:
                blade = data.get('survey',{}).get('blade')
                if not blade or len(blade)!=3 or not 45<number(blade[2])<178:
                    raise ValueError('Missing or invalid resting survey.blade radius')
                face = [*face,blade[2]]
            f,b = mark(face),mark(ball)
            if hand is not None:
                u,v,r = map(number,hand[:3])
                if not (0<=u<480 and 0<=v<640 and r>0):
                    hand = None
            valid = False
            if hand and clock is not None:
                when,processed = map(number,clock)
                valid = when<=processed<=s['sampled'] and 0<=s['sampled']-when<=.068
            pending.append((read,stamp,f,b,valid))
        # No use of a later drop to infer this drop's optical prior.
        law = self.memory.predict()
        result = dict(prior=law,proposals=[],lesson=None)
        vision,history = Vision(),[]
        last = opening = origin = approach = None
        gravity = -self.model['table'][0][1]
        previous = None
        expired = False
        for e in data['exchanges']:
            now = number(e['sampled'])-start
            if last is not None and now<=last:
                raise ValueError('Invalid encoder order')
            last = now
            seen = False
            while pending and pending[0][0]<=now:
                _,stamp,f,b,hand = pending.popleft()
                seen |= vision.read(stamp,f,b,hand)
            if now<0:
                continue
            ref,q = pitch(e['ref']),pitch(e['q'])
            if previous is not None and max(abs(x-y) for x,y in zip(previous,ref))>1.e-5:
                raise ValueError('Recorded joint reference was discontinuous')
            previous = pitch(e['issued'])
            if origin is None:
                if now>1.e-6:
                    raise ValueError('Missing activation exchange')
                origin = ref
                old = [0]*3
            # Stop proposing after expiry. Continue validating the log tail
            # before admitting this drop's lesson to the next drop.
            if expired or (history and now-history[-1][0]>.085) or not vision.last or now-vision.last[0]>.120:
                expired = True
                continue
            history.append((now,q))
            u = [floor((v-o)/STEP+.5) for v,o in zip(ref,origin)]
            v = [p-a for p,a in zip(u,old)]
            old = u
            fit = forecast(vision.window,self.model['table'],self.delay) if seen else None
            if fit and result['lesson'] is None:
                at,speed = fit
                if approach and now>approach[0] and at>approach[0]+5/60:
                    near = min(range(len(history)),key=lambda j:abs(history[j][0]-approach[0]))
                    if 0<near<len(history)-1:
                        lo,a = history[near-1]
                        hi,b = history[near+1]
                        tool = sum(c*(y-x) for c,x,y in zip(self.model['lever'],a,b))/(hi-lo)/1000
                        if tool+approach[1]>.25:
                            result.update(lesson=clip((speed-tool)/(tool+approach[1]),.4,1.05),learned_ms=now*1000)
                approach = fit
            if opening is None and approach:
                t = approach[0]+2*approach[1]*law/gravity
                if approach[1]*law>.25 and now<t<now+14/30:
                    opening = t
                    result.update(forecast_ms=1000*t,available_ms=1000*now)
            if opening is None:
                continue
            h = 30*(opening-now)
            if h>=-.5 and law<.64 and max(map(abs,u))<=34 and max(map(abs,v))<=8:
                result['proposals'].append(dict(ms=1000*now,share=clip((.64-law)/.06,0,1),
                                                delta=increment(self.model['w'],h,law,u,v)))
        if origin is None:
            raise ValueError('Missing active exchanges')
        self.end = number(data['exchanges'][-1]['sampled'])
        if result['lesson'] is not None:
            self.memory.values.append(result['lesson'])
        result['state'] = 'forecast' if opening is not None else 'no forecast'
        return result


def main():
    parser = argparse.ArgumentParser(description=NOTICE)
    parser.add_argument('drops',type=Path)
    parser.add_argument('--delay-ms',type=float,default=40)
    parser.add_argument('--json',action='store_true')
    args = parser.parse_args()
    try:
        session = Replay(delay_ms=args.delay_ms)
        paths = sorted(args.drops.glob('*.json'))
        if not paths:
            raise ValueError('Expected a folder of timestamp-ordered numeric Ready v3 drop JSON files')
        rows = [session.drop(json.loads(p.read_bytes())) for p in paths]
    except (ValueError,OSError,TypeError,IndexError,KeyError,AttributeError) as e:
        parser.error(str(e))
    if args.json:
        print(json.dumps(dict(notice=NOTICE,rows=rows),allow_nan=False))
    else:
        print(NOTICE)
        for i,r in enumerate(rows,1):
            print(i,r['state'],'prior',round(r.get('prior',0),3) if 'prior' in r else '-',
                  'arrival (ms)',round(r['forecast_ms']) if 'forecast_ms' in r else '-',
                  'short proposals',len(r['proposals']),'lesson',round(r['lesson'],3) if r.get('lesson') else '-')


if __name__=='__main__':
    main()
