"""CL251. Check disjointness by launch and report opening choice and opportunity."""
from pathlib import Path
from time import process_time
import numpy as np
from . import serve_transfer as job, tool_contrast_score as archive, wrist_grid_score as prior
from .serve_transfer import ROOT,NAMES,digest,_read,_write


def load(files):
    parts = []
    cpu = 0.
    for i in range(4):
        for stem in ('cuts','trial'):
            path = ROOT/f'{stem}-{i}.npz'
            group = job.trial.native.checked(path,files)
            cpu += _read(path.with_suffix('.json'))['cpu']
        parts.append(group)
    order = np.argsort(np.concatenate([p['index'] for p in parts]))
    d = {k:np.concatenate([p[k] for p in parts])[order] for k in parts[0]}
    np.testing.assert_array_equal(d['index'],np.arange(32))
    np.testing.assert_array_equal(d['award']!=0,d['outcome'][:,:,0])
    assert len(set(d['launch']))==32
    train = job.trial.native.checked(archive.ROOT/'trial-3.npz',files)
    old,_,src = prior.load()
    files.update(src)
    earlier = set(old['launch'][old['first']])
    assert len(earlier)==80 and len(earlier&set(train['launch']))==62
    assert not set(d['launch'])&(earlier|set(train['launch']))
    player = job.motor.Motor(False)
    for i,p,w,lead in job.cap.entries(files):
        assert d['launch'][i]==p['card']['id'] and d['lead'][i]==lead
        h = w['pre'][-lead]
        u,k,f = player.choose(h['x'],h['q'],h['ref'])
        assert d['source'][i,0]==k
        assert len(set(player.params['source'][d['source'][i]]))==4
        np.testing.assert_array_equal(f,d['early'][i])
        np.testing.assert_array_equal(u[:lead+32],d['u'][i,5,:lead+32])
        np.testing.assert_allclose(d['u'][i,:4,:lead],np.tile(np.array(p['actions'][w['t']-lead:w['t']])[:,:5],
                                  (4,1,1)),rtol=0.,atol=1.e-10)
    return d,cpu


def summarize(d,ix):
    result = {}
    labels = d['outcome'][ix]
    stock = labels[:,0,0]
    launch = d['launch'][ix]
    for j,k in enumerate((*NAMES,'any')):
        ids = slice(j,j+1) if k!='any' else slice(5,None)
        legal = labels[:,ids,0].any(1)
        stable = labels[:,ids].all(2).any(1)
        touch = (d['approach'][ix][:,ids,18]==1).any(1)
        result[k] = dict(legal=int(sum(legal)),stable=int(sum(stable)),hit=int(sum(touch)),
                         saved=launch[legal&~stock].tolist(),lost=launch[stock&~legal].tolist())
    return result


def report():
    start = process_time()
    files = {Path(__file__),Path(job.__file__),Path(archive.__file__),ROOT/'PROTOCOL.md'}
    data,cpu = load(files)
    panels = [summarize(data,data['index']//16==i) for i in (0,1)]
    def candidate(k):
        return all(p[k]['saved'] for p in panels) and sum(
            p[k]['stable']-p['stock']['stable'] for p in panels)>=0
    def ranges(x):
        return np.percentile(x,[0,50,100]).tolist()
    return dict(panels=panels,lead=ranges(data['lead']),contact_ticks=ranges(60*data['approach'][:,0,0]),
                early=candidate('early') and not any(p['early']['lost'] for p in panels),
                opportunity=candidate('any'),branches=int(data['branches'].sum()),
                cpu=cpu+process_time()-start,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    result = report()
    _write(ROOT/'results.json',result)
    print({k:v for k,v in result.items() if k not in ('pins','panels')})
    for p in result['panels']:
        for k,v in p.items():
            print(k,v['hit'],v['legal'],v['stable'],v['saved'],v['lost'])
