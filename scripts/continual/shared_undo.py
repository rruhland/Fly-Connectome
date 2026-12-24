"""CL978. Forecast correction propensity across skills using public commands alone."""
import copy
import json
import math
from pathlib import Path
from statistics import mean
from time import process_time
import numpy as np

from . import turn_replay as source, phase_transfer as table
from .turn_replay import scene,pilot,sim,score,paired

ROOT = Path('artifacts/cl978_shared_undo')
ROLES = ('mix','cold','fixed','pooled','restore','constant','zero','desk')
WINDOWS = dict(first=slice(1),early=slice(30),later=slice(30,None),all=slice(None))


def events(increments,eligible=None):
    previous = np.zeros(3)
    for i,(u,v) in enumerate(zip(increments,increments[1:])):
        keys = [(i+1,int(abs(x)>4),int(x*previous[i]<0),int(any(u*x<0)))
                for i,x in enumerate(u) if x!=0]
        if keys and (eligible is None or eligible(i)):
            yield [(key,source.fraction(0.,x,x+v[key[0]-1])) for key in keys if (x:=u[key[0]-1])!=0]
        previous = u


def game_rows(games):
    for game in games:
        assert game['complete']
        for point in game['points']:
            increments = np.rint(table.point_rows(point).x[:,:,:2].mean(axis=-1)*table.RATIO/table.TICK)
            assert np.abs(increments).max()<=8
            yield from events(increments)


def desk_rows(root,role,g):
    for r in sim.play.read(root/f'part-{g}.json.gz'):
        if r['role']!=role or r['level'] is None:
            continue
        frames = paired.extract(r)
        if not frames:
            continue
        increments = np.diff([t['issued'][1:4] for t in frames],axis=0)/table.TICK
        assert np.abs(increments).max()<=8
        yield from events(increments)


def update(bins,frame):
    for k,target in frame:
        pair = bins.setdefault(k,[0.,0])
        pair[0] += float(target)
        pair[1] += 1


def fit(rows):
    bins = {}
    for frame in rows:
        update(bins,frame)
    return bins


def predict(bins,k):
    s,n = bins.get(k,(0,0))
    return s/(n+2)


class History:
    def __init__(self,prior,desk):
        self.prior = prior
        self.desk = desk
        self.pool = copy.deepcopy(prior)
        self.local = {}
        self.constant = sum(s for s,n in prior.values())/sum(n for s,n in prior.values())
        self.difference = 0.

    def apply(self,rows):
        # Only this assisted comparator gets a signal at the task boundary.
        restored = copy.deepcopy(self.prior)
        out = []
        for frame in rows:
            share = 1/(1+math.exp(min(600,max(-600,self.difference))))
            err = {k:[] for k in ROLES}
            for key,y in frame:
                fixed = predict(self.prior,key)
                cold = predict(self.local,key)
                predictions = dict(fixed=fixed,cold=cold,mix=share*fixed+(1-share)*cold,
                                   pooled=predict(self.pool,key),constant=self.constant,zero=0.,
                                   restore=predict(restored,key),desk=predict(self.desk,key))
                for k,v in predictions.items():
                    err[k].append(float((y-v)**2))
            loss = {k:mean(v) for k,v in err.items()}
            out.append(dict(loss,share=share))
            self.difference += loss['fixed']-loss['cold']
            for b in (self.pool,self.local,restored):
                update(b,frame)
        return {w:dict(n=len(out[s]),**{k:mean(r[k] for r in out[s]) for k in (*ROLES,'share')})
                for w,s in WINDOWS.items()}


def grade(rows):
    def summary(key,group):
        return {w:{k:mean(r[key][w][k] for r in group) for k in (*ROLES,'share')} for w in WINDOWS}
    bounce = summary('bounce',rows)
    back = summary('back',rows)
    omit = [summary('bounce',rows[:g]+rows[g+1:])['early'] for g in range(len(rows))]
    a,b = bounce['early'],back['all']
    checks = {k:a['mix']<=.9*a[k] and all(v['mix']<v[k] for v in omit) for k in ('cold','fixed','constant')}
    checks['retention'] = b['mix']<=1.05*b['restore']
    return dict(bounce=bounce,back=back,omit=omit,checks=checks)


def compare_models(desk,prior,files):
    # The CL976 estimator requires an optical context and previous increment.
    path = source.ROOT/'results.json'
    files.add(path)
    archive = json.loads(path.read_text())
    expert = archive['model']
    errors = {k:[] for k in ('context','desk','table')}
    for g in range(4):
        for r in sim.play.read(scene.path(g)):
            if r['role']!='combined' or r['level'] is None:
                continue
            frames = paired.extract(r)
            if not frames:
                continue
            u = np.diff([t['issued'][1:4] for t in frames],axis=0)/table.TICK
            shared = events(u,lambda i:i>=1 and frames[i+1]['effect']['n']>=2)
            generic = (v for row in shared for v in row)
            for (key,y),(k,label,size) in zip(generic,source.samples(frames),strict=True):
                assert y==label and key[0]==int(k[0])
                errors['context'].append((source.forecast(expert,k)-y)**2)
                errors['desk'].append((predict(desk,key)-y)**2)
                errors['table'].append((predict(prior,key)-y)**2)
    assert len(errors['context'])==archive['n']
    return dict(n=len(errors['context']),**{k:float(mean(v)) for k,v in errors.items()})


def main():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(table.__file__),Path(source.__file__),
             Path(paired.__file__),table.DONOR,table.RETURN}
    for root in (pilot.ROOT,scene.ROOT):
        archive = root/'results.json'
        files.add(archive)
        pins = json.loads(archive.read_text())['pins']
        for g in range(4):
            path = root/f'part-{g}.json.gz'
            assert score.base.digest(path)==pins[str(path)]
            files.add(path)
    train,held = [sim.play.read(path)['games'] for path in (table.DONOR,table.RETURN)]
    assert len(train)==24 and len(held)==8
    prior = fit(game_rows(train))
    desk = fit(frame for g in range(4) for frame in desk_rows(pilot.ROOT,'broad',g))
    rows = []
    for g in range(4):
        history = History(prior,desk)
        a = history.apply(desk_rows(scene.ROOT,'combined',g))
        b = history.apply(game_rows(held[2*g:2*g+2]))
        rows.append(dict(bounce=a,back=b))
    result = grade(rows)
    result.update(matched=compare_models(desk,prior,files),rows=rows,table=[[*k,*v] for k,v in prior.items()],desk=[[*k,*v] for k,v in desk.items()],
                  cpu=process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['checks'],result['cpu'])
    for stage in ('bounce','back'):
        for w,a in result[stage].items():
            print(stage,w,{k:round(v,5) for k,v in a.items()})


if __name__=='__main__':
    main()
