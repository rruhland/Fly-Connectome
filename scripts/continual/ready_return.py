"""Read a saved Ready v3 session and replay early pitch decisions. No device access."""
import argparse
from collections import deque
import json
from math import floor
from pathlib import Path

import numpy as np
from . import arc_crossing as arc, arm_profile as arm, ready_feedback as base
from .ready_feedback import STEP,number,mark,pitch,Vision,forecast,clip

ROOT = Path(__file__).resolve().parents[2]/'artifacts/cl1386_return_play'
POLICY = ROOT/'policy.json'
NOTICE = ('Offline comparison only. Uses recorded activation and actual past commands. '
          'No release decision, motor connection, verification of impact or safety assessment.')


class Motor:
    """Three joint increments in encoder counts, relative to the held reference."""
    def __init__(self):
        policy = json.loads(POLICY.read_text())
        self.w = np.array(policy['motor']['one'])
        self.gains = np.array(policy['transition'])

    def propose(self,h,ratio,speed,body,origin,u,v,prior):
        vectors = np.asarray([body,origin,u,v],float)
        if vectors.shape!=(4,3) or not np.isfinite(vectors).all() or not np.isfinite([h,ratio,speed,prior]).all():
            raise ValueError('Invalid input to motor')
        a,o,u,v = vectors
        if np.max(abs(u))>34 or np.max(abs(v))>8 or np.max(abs(o))>34 or np.max(abs(o+u))>34:
            raise ValueError('Outside comparison range')
        if not np.array_equal(vectors[1:],np.rint(vectors[1:])):
            raise ValueError('Expected whole counts')
        s = clip((ratio-.61)/.09,-2.,2.)
        f = (speed-2.1)/.35
        b = np.exp(-.5*((np.arange(-9,10,2)-h)/1.75)**2)
        p = u.mean()
        m = self.w
        common = (m[:10]+m[10:20]*s+m[20:30]*clip(f,-2,2))@b
        joint = np.clip((a-.45)/.32,-1.5,1.5)*(m[30:40]@b)
        raw = common+joint+m[40]*p/18+m[41]*(u-p)/12+m[42]*v/8+m[43]*o/18
        def limit(x):
            return np.clip(np.floor(x+.5),np.maximum(-8,v-7),np.minimum(8,v+7))
        active = limit(raw) if h>=-10 else np.zeros(3)
        w = self.gains
        z = w[:5]@[1.,h,s,f,clip((prior-.62)/.11,-1,1)]
        blend = float(1/(1+np.exp(-clip(z,-35,35))))
        back = -w[5]*u+w[6]*v-w[7]*p
        d = limit(blend*active+(1-blend)*back)
        change = np.clip(np.clip(u+d,-34,34)+o,-34,34)-o-u
        return change.astype(int).tolist(),blend


class Replay(base.Replay):
    """Disconnected attempts, one clock session. Prior experience travels forward."""
    def __init__(self,delay_ms=40.,learn_body=True):
        super().__init__(delay_ms=delay_ms)
        self.motor = Motor()
        self.arm = arm.Profile()
        self.prior = .62
        self.learn_body = learn_body

    def drop(self,data,*,response=None):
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
        # CL1306 optical history. Only the previous slow response enters the new prior.
        law = .55
        body = self.arm.model.w.reshape(3,8)[:,:3].sum(1) if response is None else np.array(response)
        revised = incoming = None
        result = dict(prior=self.prior,body=body.tolist(),proposals=[],lesson=None,excluded=0)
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
            # Keep the samples immediately before activation. A crossing
            # may already be in the past when a delayed camera sees it.
            if now<0:
                if now>=-.25:
                    history.append((now,pitch(e['q'])))
                continue
            ref,q = pitch(e['ref']),pitch(e['q'])
            if previous is not None and max(abs(x-y) for x,y in zip(previous,ref))>1.e-5:
                raise ValueError('Recorded joint reference was discontinuous')
            previous = pitch(e['issued'])
            if origin is None:
                if now>1.e-6:
                    raise ValueError('Missing activation exchange')
                if history and now-history[-1][0]>.085:
                    history.clear()
                origin = ref
                # Native v3 home is the held position at attempt setup. An
                # unlogged earlier trim cannot be recovered from that field.
                home = pitch(data['home']) if 'home' in data else ref
                offset = [floor((x-y)/STEP+.5) for x,y in zip(ref,home)]
                if max(map(abs,offset))>34:
                    raise ValueError('Ready offset outside comparison range')
                result['offset'] = offset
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
            if fit and result['lesson'] is None and 'skipped' not in result:
                at,speed = fit
                if approach and now>approach[0] and at>approach[0]+5/60:
                    near = min(range(len(history)),key=lambda j:abs(history[j][0]-approach[0]))
                    if not (0<near<len(history)-1 and history[near-1][0]<approach[0]<history[near+1][0]
                            and history[near][0]-history[near-1][0]<=.085
                            and history[near+1][0]-history[near][0]<=.085):
                        result['skipped'] = 'Missing encoder history around the first crossing'
                    else:
                        lo,a = history[near-1]
                        hi,b = history[near+1]
                        tool = sum(c*(y-x) for c,x,y in zip(self.model['lever'],a,b))/(hi-lo)/1000
                        if tool+approach[1]<=.25:
                            result['skipped'] = 'Insufficient relative approach speed'
                        else:
                            result.update(lesson=clip((speed-tool)/(tool+approach[1]),.4,1.05),learned_ms=now*1000)
                            revised = at
                approach = fit
            if opening is None and approach:
                t = approach[0]+2*approach[1]*law/gravity
                if approach[1]*law>.25 and now<t<now+14/30:
                    opening = t
                    incoming = approach[1]
                    result.update(forecast_ms=1000*t,available_ms=1000*now)
            if opening is None:
                continue
            if now>=.6-1.e-8:
                continue
            if max(map(abs,u))>34 or max(map(abs,v))>8 or max(abs(x+y) for x,y in zip(u,offset))>34:
                result['excluded'] += 1
                continue
            h = 30*((revised if revised is not None else opening)-now)
            ratio = result['lesson'] if revised is not None else law
            delta,blend = self.motor.propose(h,ratio,incoming,body,offset,u,v,self.prior)
            result['proposals'].append(dict(ms=1000*now,delta=delta,blend=blend,h=h,ratio=ratio,
                                            issued=[round((x-y)/STEP) for x,y in zip(previous,ref)]))
        if origin is None:
            raise ValueError('Missing activation exchange')
        # Updates below can only affect the following activation.
        tape,_ = arc.report.native(data)
        if len(tape)<2:
            raise ValueError('Missing continuous active pitch history')
        seen = arc.native(data)
        view = seen and seen.get('absolute')
        next_prior = self.prior
        if view:
            lift = view['speed_mm_s']*.001
            if lift>view['approach']:
                next_prior = clip((view['departure']-lift)/(lift-view['approach']),.51,.73)
        self.arm.follow(tape,learn=self.learn_body)
        self.prior = next_prior
        self.end = number(data['exchanges'][-1]['sampled'])
        result['state'] = 'forecast' if opening is not None else 'no forecast'
        result['next_prior'] = next_prior
        return result


def main():
    parser = argparse.ArgumentParser(description=NOTICE)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--delay-ms',type=float,default=40.)
    parser.add_argument('--json',action='store_true')
    args = parser.parse_args()
    try:
        replay = Replay(args.delay_ms)
        files = sorted(args.folder.glob('*.json'))
        if not files:
            raise ValueError('Expected one folder of ordered Ready v3 drop files')
        rows = [replay.drop(json.loads(f.read_bytes())) for f in files]
    except (ValueError,TypeError,OSError,KeyError,AttributeError,IndexError) as e:
        parser.error(str(e))
    if args.json:
        print(json.dumps(dict(notice=NOTICE,rows=rows),allow_nan=False))
        return
    print(NOTICE)
    for i,r in enumerate(rows,1):
        v = r['proposals']
        print(i,r['state'],'proposals',len(v),'same as recorded',sum(x['issued']==x['delta'] for x in v),
              'outside range',r.get('excluded',0),'previous response',r.get('prior','-'))


if __name__=='__main__':
    main()
