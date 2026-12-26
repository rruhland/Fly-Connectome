"""CL1307. Compare camera lessons on the same recorded joint commands."""
from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np
from . import blade_learning as learn,contact_motion as old,relative_flex as trial

ROOT = Path('artifacts/cl1307_relative_flex')
SOURCE = ROOT.parent/'cl1305_lens_memory'


def impair(frames,rng):
    damaged = deepcopy(frames)
    for i,f in enumerate(damaged):
        if i%3==0 or not f[3]:
            f[3] = None
        else:
            f[3] = (np.array(f[3])+rng.normal(0,.65,2)).tolist()
            if i%7==0:
                f[3][0] += 24
                f[3][1] -= 15
    return damaged


def evaluate(method):
    rows,log = [],[]
    for g in range(4):
        rng = np.random.default_rng(130700+g)
        with gzip.open(SOURCE/method/f'part-{g}.json.gz') as f:
            session = json.load(f)
        a = session[0]
        lag = a['startup_ms']
        start = learn.setup(a['warm'],a['calibration'],lag)
        follow = deepcopy(start)
        adjusted = deepcopy(start)
        models = {name:trial.Flex(start.weights()) for name in ('paired','face','impaired','fixed','latent')}
        for j,r in enumerate(session[:8]):
            trace = r['trace']
            pred = dict(startup=start.model(),follow=follow.model(),adjusted=adjusted.model(),
                        **{k:v.model() for k,v in models.items()})
            for i,c in enumerate(r['contacts'][1:],2):
                good = c['speed']>.05 and c['rise']>=.045
                e = dict(seed=r['seed'],offer=j,room=g,index=i,speed=1000*c['speed'],powered=good)
                choices = [(k,30*(c['time']-t['obs']['now'])) for k,t in enumerate(trace) if t['readout']]
                k,h = min(choices,key=lambda x:abs(x[1]-3),default=(-1,0))
                if 2-1.e-9<=h<=4+1.e-9 and k+int(np.ceil(h+.5))<len(trace):
                    dq = old.foretell(trace,k,h)[2]
                    e.update(lead=h,scores={name:old.vibration(dq,k+h,v) for name,v in pred.items()})
                rows.append(e)
                if not good:
                    break
            ticks = [[t['obs']['now'],t['encoder'],t['started']] for t in trace]
            frames = r['lens_frames']
            paired,age = trial.clock(ticks,frames)
            missing,delayed = trial.clock(ticks,impair(frames,rng))
            learn.follow(follow,trace,lag)
            if age is not None:
                learn.follow(adjusted,trace,age)
            for name in ('face','paired'):
                models[name].learn(ticks,paired,age,name=='paired')
            models['impaired'].learn(ticks,missing,delayed)
            blade = [[stamp,now,b,None] for stamp,now,b,_ in frames if b]
            hidden = trial.latent_age(ticks,blade,pred['latent'])
            models['fixed'].learn(ticks,blade,lag,False)
            models['latent'].learn(ticks,blade,hidden,False)
            log.append(dict(seed=r['seed'],age=age,impaired=delayed,hidden=hidden,models=pred,
                            lessons={k:m.lessons for k,m in models.items()}))
    def score(part):
        use = [r for r in part if 'scores' in r]
        return dict(scored=len(use),n=len(part),mae={k:float(np.mean([abs(r['speed']-r['scores'][k]) for r in use]))
                                                  for k in pred})
    later = [r for r in rows if r['offer']]
    return dict(rows=rows,log=log,all=score(rows),later=score(later),second=score([r for r in later if r['index']==2]),
                first=score([r for r in rows if not r['offer']]),
                omitted=[score([r for r in later if r['room']!=g]) for g in range(4)])


def main():
    start = process_time()
    src = SOURCE/'results.json'
    old_src = ROOT.parent/'cl1275_blade_learning/results.json'
    files = {src,old_src,Path(__file__),Path(trial.__file__),Path(learn.__file__),Path(old.__file__),
             ROOT/'PROTOCOL.md',*map(Path,json.loads(src.read_text())['pins']),*map(Path,json.loads(old_src.read_text())['pins'])}
    stats = {}
    for name in ('online','startup'):
        d = stats[name] = evaluate(name)
        print(name,d['later'],d['second'])
        print('lessons',[r['lessons'] for r in d['log'][7::8]])
    data = dict(stats=stats,cpu=process_time()-start,
                pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(data,allow_nan=False)+'\n')
    print(data['cpu'])


if __name__=='__main__':
    main()
