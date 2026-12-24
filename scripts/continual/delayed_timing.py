"""CL766. Delayed optical teaching signals, strictly after an early estimate."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
from time import process_time
import numpy as np
from . import early_rise as first

ROOT=Path('artifacts/cl766_delayed_timing')
ROLES=('cue','blend','bias','reset','frozen','mismatch','online')


def stream(r):
    for row in r['trace']:
        e=row['effect']
        yield row['i']/30,e['n'],e['cue'] if e['n'] else row['opening'],row['obs']['samples']


class Readout:
    def __init__(self,role):
        self.role=role
        self.cov=np.eye(5)
        self.rhs=np.zeros(5)
        self.updates=0
        self.previous=None
        self.frozen=False

    def predict(self,x,cue,t):
        if self.role=='cue':
            return cue
        if self.role=='blend':
            return .5*(cue+t)
        return float(cue+x@np.linalg.solve(self.cov,self.rhs))

    def teach(self,x,y):
        if self.frozen or self.role in ('cue','blend'):
            return
        if self.role=='mismatch':
            self.previous,y=y,self.previous
            if y is None:
                return
        self.cov+=np.outer(x,x)
        self.rhs+=x*y
        self.updates+=1

    def episode(self,observations):
        prev=None
        issued={}
        pending={}
        result=None
        for now,n,cue,samples in observations:
            if n>1:
                break
            if cue and n==1 and result is None:
                result=dict(at=now,time=cue['time']-.5,used=False,updates=self.updates)
            for p in samples:
                if not p:
                    continue
                prior,prev=prev,p
                if not prior or not cue or p['vz']<=0:
                    continue
                dt=p['t']-prior['t']
                if not 0<dt<=.085:
                    continue
                t=first.crossing(p,dt)
                if n not in issued:
                    issued[n]=now
                    if t is None:
                        continue
                    c=cue['time']-.5
                    age=p['t']-1/30-cue['time']+2*cue['rise']/first.G
                    x=np.array([1.,(t-c)/.1,(age-.03)/.03,(p['z']-.066)/.04,(cue['rise']-1.2)/.3])
                    if self.role=='bias':
                        x[1:]=0
                    pending[n]=(x,c)
                    if n==1 and self.role!='cue':
                        result=dict(at=now,time=self.predict(x,c,t),used=True,updates=self.updates)
                elif n in pending and prior['vz']>0:
                    # Even batched deliveries are processed in timestamp order.
                    x,c=pending.pop(n)
                    if t is not None:
                        self.teach(x,t-c)
        return result


def histories(balanced=False):
    study=first.study
    hashes=json.loads((study.ROOT/'results.json').read_text())['hashes']
    records={}
    for path,h in hashes.items():
        assert sha256(Path(path).read_bytes()).hexdigest()==h
        for r in study.play.read(Path(path)):
            records[r['seed'],r['flex'],r['level']]=r
    assert len(records)==48
    for group in range(4):
        # Exploratory counterbalance only. Each physics level now sees three
        # ordinary and three slow images per history, with both blade types.
        schedule=[(j+2)//4 if balanced else j for j in range(12)]
        yield [records[75901+j,bool((j//2+group//2)%2),study.LEVELS[(s+group)%2]]
               for j,s in enumerate(schedule)]


def evaluate(history,group):
    models={k:Readout(k) for k in ROLES}
    for j,r in enumerate(history):
        models['reset']=Readout('reset')
        models['frozen'].frozen=j>=2
        pred={k:m.episode(stream(r)) for k,m in models.items()}
        actual=r['contacts'][2]['time']
        for p in pred.values():
            assert p is not None
            p['lead']=1000*(actual-p['at'])
            p['error']=1000*(p['time']-actual)
        yield dict(group=group,j=j,seed=r['seed'],level=r['level'],flex=r['flex'],
                   actual=actual,pred=pred,updates={k:m.updates for k,m in models.items()})


def scores(rows,k):
    pred=[r['pred'][k] for r in rows]
    err=[abs(p['error']) for p in pred]
    return dict(mae=mean(err),median=median(err),used=sum(p['used'] for p in pred),
                by100=sum(p['lead']>=100-1.e-7 for p in pred),late=sum(p['lead']<=0 for p in pred))


def report(balanced=False):
    rows=[r for i,h in enumerate(histories(balanced)) for r in evaluate(h,i)]
    assert len({(r['seed'],r['flex'],r['level']) for r in rows})==48
    def subset(f):
        group=[r for r in rows if f(r)]
        return {k:scores(group,k) for k in ROLES}
    all_scores=subset(lambda r:True)
    groups=[subset(lambda r:r['group']==i) for i in range(4)]
    levels={str(x):subset(lambda r:r['level']==x) for x in first.study.LEVELS}
    curves=[subset(lambda r:r['j']//3==i) for i in range(4)]
    x=all_scores['online']
    ref=all_scores['cue']
    advance=(x['by100']>=36 and x['median']<=.85*ref['median'] and x['mae']<=ref['mae']
             and all(x['median']<all_scores[k]['median'] for k in ('bias','reset','frozen','mismatch'))
             and sum(g['online']['mae']<g['cue']['mae'] for g in groups)>=3)
    return dict(advance=advance,scores=all_scores,groups=groups,curves=curves,levels=levels,records=rows)


if __name__=='__main__':
    start=process_time()
    data=report()
    data['counterbalanced']=report(True)
    (ROOT/'results.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(data['advance'],data['scores'])
    for items in [data['groups'],data['curves'],data['levels'].values()]:
        print([[round(r[k]['mae'],2) for k in ('cue','online','bias')] for r in items])
    print('CPU',process_time()-start)
