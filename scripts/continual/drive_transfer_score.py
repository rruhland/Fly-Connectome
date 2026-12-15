"""CL236. Validate current-cue movement generation, classify each prefix independently."""
from pathlib import Path
from time import process_time
import numpy as np
from . import drive_transfer as trial
from .drive_transfer import ROOT,job,observer,native,motor,digest,_read,_write
from .drive_observer_score import skill


def load(files):
    pieces = []
    cpu = 0.
    for k in range(4):
        path = ROOT/f'trial-{k}.npz'
        d = native.checked(path,files)
        cpu += _read(path.with_suffix('.json'))['cpu']
        lim = d.pop('limits')
        if pieces:
            np.testing.assert_array_equal(lim,limits)
        limits = lim
        pieces.append(d)
    order = np.argsort(np.concatenate([p['index'] for p in pieces]))
    data = {k:np.concatenate([p[k] for p in pieces])[order] for k in pieces[0]}
    b,m,r,_ = trial.load(files)
    np.testing.assert_array_equal(data['index'],np.arange(103,155))
    np.testing.assert_array_equal(data['outcome'][:,0,0],r['outcome'][:,5])
    np.testing.assert_array_equal(data['q'][:,:,:,:7],np.repeat(data['q'][:,:,:1,:7],4,axis=2))
    paths = native.bank(files,motor.Motor())
    for j,i in enumerate(data['index']):
        for h in range(6):
            assert data['body'][j,h]==h
            u,k = trial.movement(paths,limits,r['frozen'][j],data['initial'][j,h])
            np.testing.assert_array_equal(data['u'][j,h],u[[0,4,5,6]])
            assert k==data['source'][j,h]
            np.testing.assert_array_equal(data['q'][j,h,0,0],data['initial'][j,h,:5])
            np.testing.assert_array_equal(data['u'][j,h,:,:6],np.repeat(u[:1,:6],4,axis=0))
    return data,b,limits,cpu


def classify(models,d,lim):
    prefix = d['q'][:,:,0,:6].reshape(-1,6,5)
    initial = d['initial'][:,:,5:].reshape(-1,5)
    moves = d['u'][:,:,0,:5].reshape(-1,5,5)
    err = skill.errors(models,prefix,initial,moves,lim)
    return skill.choose(err).reshape(-1,6),err.reshape(-1,6,4)


def compare(d,b,choices,bodies):
    y = d['outcome'][:,bodies]
    # Keep the action indices of CL235. Entries 1 to 3 are never available.
    padded = np.zeros((len(y),4,7,3),bool)
    padded[:,:,[0,4,5,6]] = y
    z = dict(launch=b['launch'][103:])
    panels = []
    for g in (0,1):
        ix = b['group'][103:]==g
        results = {}
        for name,(acts,costs) in choices.items():
            assert np.isin(acts,[0,4,5,6]).all()
            err = None if costs is None else costs[:,bodies]
            results[name] = observer.stats(dict(outcome=padded),z,ix,acts[:,bodies],err)
        panels.append(results)
    totals = {k:sum(p[k]['total'] for p in panels) for k in choices}
    ok = (all(p['full']['cases'][k]['legal']['net']>=2 for p in panels for k in (1,3))
          and all(len(p['full']['cases'][0]['legal']['lost'])<=1 for p in panels)
          and totals['full']>max(totals[k] for k in ('unchanged','lead1','lead2','lead3','simple')))
    return dict(panels=panels,totals=totals,advance=ok)


def report():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',observer.ROOT/'results.json',motor.BANK}
    files.update(Path(o.__file__) for o in (trial,observer,observer.source,native,job,skill,skill.dynamics,
                                            native.history,native.history.trial,motor,motor.path))
    data,_ = observer.load(files)
    d,b,lim,cpu = load(files)
    assert not set(data['launch'])&set(b['launch'][103:])
    choices = {k:(np.full((52,6),v),None) for k,v in dict(unchanged=0,lead1=4,lead2=5,lead3=6).items()}
    for k,model in dict(simple=None,**observer.fit(data)).items():
        choices[k] = classify(model,d,lim)
    y = d['outcome'][...,0]
    return dict(replication=compare(d,b,choices,[0,1,2,3]),unseen=compare(d,b,choices,[0,4,2,5]),
                launch=b['launch'][103:].tolist(),branches=int(y.size+2*y.sum()+3*(b['lead'][103:]+b['start_pad'][103:]<14).sum()),
                cpu=cpu+process_time()-start,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['branches'],r['cpu'])
    for h in ('replication','unseen'):
        s = r[h]
        print(h,s['advance'],s['totals'])
        for p in s['panels']:
            for k in ('unchanged','full','eight','simple'):
                print(k,p[k]['total'],p[k]['stable'],[j['legal']['total'] for j in p[k]['cases']],
                       [j['stable']['total'] for j in p[k]['cases']])
            for j in p['full']['cases']:
                print(j['inferred'],j['first5'],j['legal'])
