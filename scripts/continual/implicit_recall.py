"""CL979. Infer which experience to consult from current public joint activity."""
from collections import Counter
from copy import deepcopy
import json
import math
from pathlib import Path
from statistics import mean
from time import process_time

from . import shared_undo as base,undo_play
from .shared_undo import table,sim,score,scene,pilot,fit,predict,update,game_rows,desk_rows

ROOT = Path('artifacts/cl979_implicit_recall')
RETURN = Path('artifacts/cl930_pace_games/carry/live-0.json.gz')
BLOCKS = ('bounce','table','bounceAgain','tableAgain')
HAZARD = 1/90


def symbol(keys):
    # One base-three digit per axis, plus an opposite-direction flag.
    return sum((1+k[1])*3**(k[0]-1) for k in keys)+27*int(any(k[3] for k in keys))


def transition(p):
    return HAZARD+(1-2*HAZARD)*p


def bayes(p,a,b):
    return p*a/(p*a+(1-p)*b)


def activity(counts,x):
    return (1+counts[x])/(54+counts.total())


class Recall:
    def __init__(self,prior,histogram):
        self.prior = prior
        self.histogram = histogram
        self.local = {}
        self.current = Counter()
        self.p = .5

    def forecast(self,keys):
        x = symbol(keys)
        last = self.p
        self.p = bayes(transition(last),activity(self.histogram,x),activity(self.current,x))
        def blend(k,w):
            return w*predict(self.prior,k)+(1-w)*predict(self.local,k)
        return [(blend(k,self.p),blend(k,last)) for k in keys]

    def observe(self,frame):
        if self.p<.5:
            update(self.local,frame)
            self.current[symbol([k for k,v in frame])] += 1


def history(prior,histogram,blocks):
    recall = Recall(prior,histogram)
    pool,cold = deepcopy(prior),{}
    assisted = [deepcopy(prior),{}]
    difference,switch = 0.,.5
    result = {}
    for block,rows in zip(BLOCKS,blocks,strict=True):
        named = assisted[int(block.startswith('bounce'))]
        scratch = {}
        logs = []
        for frame in rows:
            weights = 1/(1+math.exp(min(600,max(-600,difference))))
            outputs = recall.forecast([k for k,y in frame])
            errors = Counter()
            for (k,y),(v,lag) in zip(frame,outputs,strict=True):
                a,b = predict(prior,k),predict(cold,k)
                pred = dict(recall=v,lag=lag,fixed=a,cold=b,zero=0.,assisted=predict(named,k),
                            scratch=predict(scratch,k),pooled=predict(pool,k),
                            cumulative=weights*a+(1-weights)*b,switch=switch*a+(1-switch)*b)
                for role,value in pred.items():
                    errors[role] += float((value-y)**2)/len(frame)
            logs.append(dict(errors,share=recall.p,loss_share=switch))
            difference += errors['fixed']-errors['cold']
            switch = transition(bayes(switch,math.exp(-errors['fixed']),math.exp(-errors['cold'])))
            recall.observe(frame)
            for bins in (cold,pool,named,scratch):
                update(bins,frame)
        result[block] = {w:dict(n=len(logs[s]),**{k:mean(r[k] for r in logs[s]) for k in logs[0]})
                         for w,s in base.WINDOWS.items()}
    return result


def grade(rows):
    scores = {b:{w:{k:mean(r[b][w][k] for r in rows) for k in rows[0][b][w] if k!='n'}
                 for w in base.WINDOWS} for b in BLOCKS}
    checks = {}
    for b in BLOCKS:
        a = scores[b]['all']
        checks[b] = a['recall']<=1.1*a['assisted'] and (b.startswith('bounce') or a['recall']<a['cumulative'])
    early = scores['bounceAgain']['early']
    checks['reuse'] = early['recall']<early['scratch']
    return dict(scores=scores,checks=checks)


def main():
    t = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(base.__file__),Path(table.__file__),table.DONOR,RETURN}
    for root in (pilot.panel.ROOT,undo_play.ROOT):
        archive = root/'results.json'
        files.add(archive)
        pins = json.loads(archive.read_text())['pins']
        for g in range(4):
            path = root/f'part-{g}.json.gz'
            assert score.base.digest(path)==pins[str(path)]
            files.add(path)
    train = list(game_rows(sim.play.read(table.DONOR)['games']))
    prior = fit(train)
    hist = Counter(symbol([k for k,v in frame]) for frame in train)
    games = sim.play.read(RETURN)['games']
    assert len(games)==24
    rows = []
    for g in range(4):
        idx = 6*g
        blocks = (desk_rows(pilot.panel.ROOT,'broad',g),game_rows(games[idx:idx+3]),
                  desk_rows(undo_play.ROOT,'constant',g),game_rows(games[idx+3:idx+6]))
        rows.append(history(prior,hist,blocks))
    result = grade(rows)
    result.update(rows=rows,histogram={str(k):n for k,n in hist.items()},cpu=process_time()-t,
                  pins={str(p.resolve().relative_to(Path.cwd())):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['checks'],result['cpu'])
    for b in BLOCKS:
        for w in ('early','all'):
            print(b,w,{k:round(v,5) for k,v in result['scores'][b][w].items()})


if __name__=='__main__':
    main()
