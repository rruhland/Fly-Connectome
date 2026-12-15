"""CL269. Cross-launch evaluation on public observations logged by a fixed policy."""
from itertools import groupby
from pathlib import Path
from time import process_time
import numpy as np
from . import stroke_feedback as source,reach_memory as learner
from .stroke_feedback import trial,cap,capture,motor,_read,_write,digest

ROOT = Path('artifacts/cl269_reach_memory')


def load(files):
    path = source.ROOT/'results.json'
    files.add(path)
    public = _read(path)
    assert all(digest(p)==v for p,v in public['pins'].items())
    player = motor.Motor(False)
    data = []
    panels = [[],[]]
    for i in range(2):
        archive = trial.ROOT/f'trial-{i}.npz'
        with np.load(archive) as d:
            assert public['pins'][str(archive)]==digest(archive)
            data.append({k:d[k][d['mode']==0] for k in d.files})
    for a,_,game in capture.games(files):
        for p in game['points']:
            for k in range(1,len(p['windows'])):
                i = len(panels[a])
                d = data[a]
                prior = public['rows'][a][i]
                assert (prior['launch'],prior['leg'])==(p['card']['id'],k)==(d['launch'][i],d['leg'][i])
                _,h = cap.index(p,k)
                _,_,f = player.choose(h['x'],h['q'],h['ref'])
                j,point,z,x = learner.cue(player.params,f,h)
                assert j==d['source'][i]
                v = prior['public']['estimate'][1]
                actual = None if v is None else learner.reach(point,v)
                y = d['award'][i,[0,trial.ctrl.ROLES.index('rate')]]
                assert prior['legal']==y[0,0]
                panels[a].append(dict(launch=prior['launch'],entry=(x,z,actual,prior['legal']),award=y))
    assert not {r['launch'] for r in panels[0]}&{r['launch'] for r in panels[1]}
    return panels


def sequence(role,train,test):
    model = learner.Memory(role)
    if role!='cold':
        for r in train:
            model.record(*r['entry'])
    for _,block in groupby(test,key=lambda r:r['launch']):
        batch = list(block)
        for r in batch:
            decision,prediction = model.choose(*r['entry'][:2])
            yield dict(drive=decision,depth=prediction,n=model.n)
        if role!='frozen':
            for r in batch:
                model.record(*r['entry'])


def measure(role,train,test):
    steps = list(sequence(role,train,test))
    y = np.stack([r['award'] for r in test])
    used = np.array([s['drive'] for s in steps])
    chosen = y[np.arange(len(y)),used.astype(int)]
    err = [abs(s['depth']-r['entry'][2]) for s,r in zip(steps,test,strict=True)
           if s['depth'] is not None and r['entry'][2] is not None]
    def compare(a,b):
        return dict(wins=int(a.sum()),early=int(a[:5].sum()),saved=int((a&~b).sum()),lost=int((~a&b).sum()))
    return dict(steps=steps,active=int(used.sum()),mae=float(np.mean(err)) if err else None,
                legal=compare(chosen[:,0],y[:,0,0]),stable=compare(chosen.all(1),y[:,0].all(1)))


def evaluate(train,test):
    s = {k:measure(k,train,test) for k in learner.ROLES}
    def beats(roles):
        return s['linear']['legal']['wins']>max(s[k]['legal']['wins'] for k in roles)
    return dict(scores=s,advance=beats(('global','original')) and
               s['linear']['stable']['wins']>=s['original']['stable']['wins'],
               learning=beats(('frozen','cold','wins','faults')))


def report():
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(learner.__file__),Path(source.__file__)}
    a,b = load(files)
    panels = [evaluate(b,a),evaluate(a,b)]
    advance = all(s['advance'] for s in panels)
    return dict(panels=panels,advance=advance,learning=advance and all(s['learning'] for s in panels),
                pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})


if __name__=='__main__':
    start = process_time()
    r = report()
    _write(ROOT/'results.json',dict(r,cpu=process_time()-start))
    print(r['advance'],r['learning'])
    for p in r['panels']:
        for k,v in p['scores'].items():
            print(k,v['active'],round(v['mae'] or 0,3),*v['legal'].values(),*v['stable'].values())
