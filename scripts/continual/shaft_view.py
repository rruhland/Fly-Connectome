"""CL748. Causal side-view crossing estimates and separate matched evaluation."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import optical_drift, long_offer as longer, long_offer_score as previous, exposure_play as play

ROOT=Path('artifacts/cl748_shaft_view')
FLIGHT=.36
AGE=.05


class Shaft:
    """Fixed side view. Estimate image-height mixing on the first fall."""
    def __init__(self):
        self.eye=optical_drift._View()
        self.slope=None
        self.still=[]
        self.window=[]

    def observe(self,mark,packet):
        gate=mark['gate']
        ball,face=mark['ball'],mark['face']
        t=gate['stamp']
        self.eye.add(t,ball,gate['read'],gate['verified'])
        if face and len(self.still)<5 and not gate['verified']:
            self.still.append(face)
        if self.slope is None and gate['verified'] and gate.get('continuity'):
            fit=self.eye.incoming(gate['continuity'][0])
            if fit:
                self.slope=fit[1]
        if packet is None:
            return
        assert ball and abs(packet['t']-.5-t)<1.e-9
        w=self.window
        if w and (t-w[-1][0]>.085 or packet['vz']-w[-1][-1]>.65):
            w.clear()
        self.window=w[-5:]+[(t,*ball[:2],packet['vz'])]

    def read(self,now):
        if (self.slope is None or len(self.still)<5 or len(self.window)<3
                or now-self.window[-1][0]>.085):
            return None
        t,u,v,_=np.asarray(self.window).T
        assert t.max()<=now
        center,height,r=np.median(self.still,axis=0)
        cols=np.stack([u-center,v-height],axis=1)*(.076/r)
        dt=t-t.mean()
        rate=dt@cols/(dt@dt)
        pos=cols.mean(axis=0)+rate*(now-t.mean()+AGE)
        return dict(y=pos[0]-self.slope*pos[1],vy=rate[0]-self.slope*rate[1],
                    raw_y=pos[0],raw_vy=rate[0],slope=self.slope,marks=len(t))


def estimates(row):
    observer=Shaft()
    marks=iter(row['detections'])
    for t in row['trace']:
        for p in t['obs']['samples']:
            observer.observe(next(marks),p)
        yield observer.read(t['i']/30)
    assert next(marks,None) is None


def grade(row,events):
    views=list(estimates(row))
    for j,hit in enumerate(row['contacts']):
        if not j:
            continue
        e=events[j]
        assert e['t']==hit['time'] and not e['miss']
        # Absolute tangent coordinate before the impulse at this contact.
        y=e['launch'][1]+e['push'][1]+events[j-1]['shift'][1]
        vy=row['contacts'][j-1]['outgoing'][1]
        assert abs(vy-e['before'][1])<1.e-10
        need=vy+y/FLIGHT
        for lead in (100,67):
            at=int(np.floor((hit['time']-lead/1000)*30+1.e-9))+15
            r=row['trace'][at]
            view=views[at]
            ask=r.get('readout')
            d=dict(seed=row['seed'],mode=row['mode'],flex=row['flex'],hit=j+1,lead=lead,
                   time=hit['time'],at=r['i']/30,y=y,vy=vy,need=need,
                   readout=ask is not None,view=view is not None)
            if view and ask:
                h=ask['h']/30
                position=view['y']+h*view['vy']
                raw=view['raw_y']+h*view['raw_vy']
                estimated=view['vy']+position/FLIGHT
                d.update(position=position,velocity=view['vy'],error=h+d['at']-d['time'],
                         estimates=dict(full=estimated,drift=view['vy'],none=0.,
                                        raw=view['raw_vy']+raw/FLIGHT),
                         slope=view['slope'])
            yield d


def evaluate(row,step):
    from .departure import Account
    world=Account(longer.study.old.rig_for(row['mode'],row['flex'])[0],row['seed'],'drop')
    world.flex.omega*=1.27 if row['swap'] else 1.
    init=dict(sign=row['sign'],swap=row['swap'])
    for j,t in enumerate(row['trace']):
        out=step(init if not j else None,t['issued'])
        world.advance(t['i'],out['steps'])
    assert world.hits==row['contacts'] and world.end==row['end']
    return list(grade(row,world.events))


def stats(rows):
    valid=[r for r in rows if 'estimates' in r]
    result=dict(total=len(rows),n=len(valid),view=sum(r['view'] for r in rows),
                request=sum(r['readout'] for r in rows))
    if not valid:
        return result
    def mean(f):
        return float(np.mean([f(r) for r in valid]))
    errors={k:mean(lambda r:1000*abs(r['estimates'][k]-r['need'])) for k in ('full','drift','none','raw')}
    def trim(k):
        gains=[sum(abs(r['estimates'][k]-r['need'])-abs(r['estimates']['full']-r['need'])
                   for r in valid if r['seed']==s) for s in sorted({r['seed'] for r in valid})]
        return sum(gains)-max(gains)
    result.update(mae=errors,trim={k:trim(k) for k in ('drift','none','raw')},
                  pos=mean(lambda r:1000*abs(r['position']-r['y'])),
                  bias=mean(lambda r:1000*(r['position']-r['y'])),
                  rate=mean(lambda r:1000*abs(r['velocity']-r['vy'])),
                  timing=mean(lambda r:1000*abs(r['error'])),
                  angle_bias=mean(lambda r:float(np.rad2deg(np.arctan(r['slope'])))-6),
                  big=int(sum(abs(r['position']-r['y'])>.020 for r in valid)))
    return result


def main():
    start=process_time()
    expected=json.loads((longer.ROOT/'results.json').read_text())['hashes']
    records=[]
    with play.engine('crossing_room') as step:
        for i in range(4):
            path=longer.ROOT/f'part-{i}.json.gz'
            assert sha256(path.read_bytes()).hexdigest()==expected[str(path)]
            for r,tail in zip(longer.source(i),play.read(path),strict=True):
                if r['role']=='online':
                    records+=evaluate(previous.join(r,tail),step)
    groups={}
    for lead in (67,100):
        for stage in ('second','later'):
            rows=[r for r in records if r['lead']==lead and (r['hit']==2)==(stage=='second')]
            for mode in ('all','roll','slow'):
                groups[f'{lead}_{stage}_{mode}']=stats([r for r in rows if mode=='all' or r['mode']==mode])
            print(lead,stage,groups[f'{lead}_{stage}_all'])
    p=groups['67_later_all']
    e=p.get('mae',{})
    passed=(p['n']>=.6*p['total'] and e['full']<=.8*min(e['raw'],e['none']) and
            e['full']<=.9*e['drift'] and min(p['trim'].values())>0)
    print('Gate',passed)
    (ROOT/'results.json').write_text(json.dumps(dict(passed=bool(passed),groups=groups,records=records,
                                                     hashes=expected),indent=2,allow_nan=False)+'\n')
    print('CPU',process_time()-start)


if __name__=='__main__':
    main()
