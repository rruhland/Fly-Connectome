"""CL1685. Prequential calibration of forecast mixtures at two read deadlines."""
from hashlib import sha256
from itertools import product
import json
from math import exp
from pathlib import Path
from statistics import mean

from . import desk_rise_score as score
from .desk_rise_score import obs, ROOT, cpu

PLAN = ROOT/'LEARNING.md'
LOCK = '9ae3cd1dee25277e13e988e94cb398aed4a0e6a881fb05afffb45e1b20654d26'
SETTINGS = list(product(obs.AGES,(16.,20.,24.),(False,True)))


def hypotheses(marks,motion,start):
    table = [obs.predict(marks,motion,start,age=d,scale=s,even=e)[0] for d,s,e in SETTINGS]
    assert all(v is not None for v in table)
    return table


def residual(marks,motion,cfg):
    """Predict vertical position after the low and first rise. Score only on reception."""
    age, scale, even = cfg
    _,lo,p,q = marks
    reads = [(t,z) for t,z in motion if t<=q.read]
    def project(a):
        stamp = q.stamp-(q.slot-a.slot)*obs.PERIOD if even else a.stamp
        return stamp,scale*a.gap+obs.lift_at(stamp-age,reads)
    a,y = project(lo)
    b,z = project(p)
    c,target = project(q)
    v = (z-y)/(b-a)-.5*obs.G*(b-a)
    return z+v*(c-b)-.5*obs.G*(c-b)**2-target


class Bank:
    """Independent log likelihoods over a fixed set of timing/geometry hypotheses."""
    def __init__(self):
        self.log = [0.]*len(SETTINGS)

    def weights(self):
        high = max(self.log)
        w = [exp(x-high) for x in self.log]
        return [p/sum(w) for p in w]

    def predict(self,table,reverse=False):
        if reverse:
            table = table[::-1]
        return sum(w*y for w,y in zip(self.weights(),table,strict=True))

    def learn(self,error,width):
        if width<=0:
            raise ValueError('Nonpositive error scale')
        self.log = [old-.5*(e/width)**2 for old,e in zip(self.log,error,strict=True)]


def decision(marks,motion,start,memory):
    table = hypotheses(marks,motion,start)
    nominal = table[SETTINGS.index((40.,20.,False))]
    returns,arc,offset = memory
    carry,reverse = offset.read(nominal)
    forecasts = dict(fixed=nominal,offset=carry,reverseOffset=reverse,frozen=mean(table),
                     learned=returns.predict(table),reverse=returns.predict(table,True),
                     chord=arc.predict(table),wrongChord=arc.predict(table,True))
    if len(marks)==4:
        arc.learn([residual(marks,motion,cfg) for cfg in SETTINGS],5.)
        forecasts.update(current=arc.predict(table),wrongCurrent=arc.predict(table,True))
    return dict(values=forecasts,read=marks[-1].read,table=table)


def replay(cases,original):
    returns,arc = Bank(),Bank()
    first,later = obs.Correction(),obs.Correction()
    rows = []
    for (i,frames,motion,_), saved in zip(cases,original,strict=True):
        assert saved['id']==i and saved['history']==first.n==later.n
        start = obs.activated(frames)[-1]
        initial = returns.weights()
        previous = arc.weights()
        picks = obs.cues(frames)
        one = decision(next(picks),motion,start,(returns,arc,first))
        two = decision(next(picks),motion,start,(returns,arc,later))
        assert one['values']['fixed']==saved['forecasts']['one']
        assert two['values']['offset']==saved['forecasts']['carry']
        truth = obs.labels(frames,False)[1][0]
        accepted = obs.labels(frames,True)
        rows.append(dict(id=i,one=one,two=two,truth=truth,initial=initial,arc=previous,
                         arcCurrent=arc.weights()))
        first.finish(one['values']['fixed'],accepted,motion[-1][0])
        later.finish(two['values']['fixed'],accepted,motion[-1][0])
        if len(accepted)==2:
            assert accepted[1][1]<=motion[-1][0]
            returns.learn([x-accepted[1][0] for x in two['table']],obs.TICK)
    return rows


def classify(rows,stage,key,age):
    def flags(item):
        sample = item[stage]
        cutoff = sample['read']+age+100.
        return sample['values'][key]>=cutoff, item['truth']>=cutoff
    pairs = [(r['id'],*flags(r)) for r in rows]
    return dict(long=[i for i,p,y in pairs if p and y],
                shortfall=[i for i,p,y in pairs if p and not y],
                missed=[i for i,p,y in pairs if not p and y])


def report(rows,stage):
    def errors(k):
        return [abs(r[stage]['values'][k]-r['truth']) for r in rows]
    out = {}
    for key in rows[0][stage]['values']:
        e = errors(key)
        scores = dict(mae=mean(e),first=e[0],later=mean(e[1:]),
                      budget={a:classify(rows,stage,key,a) for a in (40,70)})
        for b in ('fixed','frozen'):
            delta = [x-y for x,y in zip(errors(b)[1:],e[1:],strict=True)]
            scores[b] = dict(wins=sum(t>1.e-8 for t in delta),losses=sum(t< -1.e-8 for t in delta),
                             worst_omit=(sum(delta)-max(delta))/(len(delta)-1))
        out[key] = scores
    return out


def main():
    assert sha256(PLAN.read_bytes()).hexdigest()==LOCK
    archive,_,cases = score.records()
    record = ROOT/'results.json'
    orig = json.loads(record.read_bytes())
    assert all(sha256(Path(k).read_bytes()).hexdigest()==v for k,v in orig['pins'].items())
    assert orig['archive']==archive
    rows = replay(cases,orig['rows'])
    summary = {stage:report(rows,stage) for stage in ('one','two')}
    for stage,table in summary.items():
        print(stage)
        for k,v in table.items():
            print(k,round(v['later'],1),[v['fixed'][z] for z in ('wins','losses')],
                  round(v['fixed']['worst_omit'],2),
                  [[len(t['long']),t['shortfall'],t['missed']] for t in v['budget'].values()])
    files = [record,PLAN,Path(__file__),Path(score.__file__),Path(obs.__file__)]
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files}
    data = dict(pins=pins,rows=rows,summary=summary,settings=SETTINGS,cpu=cpu())
    with (ROOT/'learning.json').open('x') as f:
        json.dump(data,f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
