"""Ready v3 offline reader with joint evidence from both sides of activation."""
import argparse
from collections import deque
import json
from math import floor
from pathlib import Path

if __package__:
    from . import ready_feedback as base
else:
    import ready_feedback as base

NOTICE,STEP = base.NOTICE,base.STEP
number,mark,pitch,Vision = base.number,base.mark,base.pitch,base.Vision
forecast,clip,increment = base.forecast,base.clip,base.increment


class Replay(base.Replay):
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
                  'short proposals',len(r['proposals']),'lesson',round(r['lesson'],3) if r.get('lesson') else '-',r.get('skipped',''))


if __name__=='__main__':
    main()
