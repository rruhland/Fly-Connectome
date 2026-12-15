"""CL156. Score choices on launches disjoint from the CL154 practice bank."""
from pathlib import Path
from time import process_time
import numpy as np
from . import cue_memory_score as review, unseen_choices as job
from .unseen_choices import ROOT,_read,_write,digest


def load():
    files = {Path(__file__),Path(job.__file__),Path(review.__file__),Path(review.agent.__file__)}
    for ref in (review,review.trials):
        path = ref.ROOT/'results.json'
        assert all(digest(f)==h for f,h in _read(path)['pins'].items())
        files.add(path)
    rows = []
    seconds = {'cuts':0.,'trial':0.}
    for s in range(4):
        for stem in seconds:
            path = ROOT/f'{stem}-{s}.json'
            r = _read(path)
            assert all(digest(f)==h for f,h in r['pins'].items())
            seconds[stem] += r['cpu']
            files.update([path,path.with_suffix('.npz')])
        with np.load(ROOT/f'trial-{s}.npz') as f:
            rows.append(dict(f))
    a = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    d = {k:v[np.argsort(a['index'])] for k,v in a.items()}
    np.testing.assert_array_equal(d['index'],np.arange(52))
    p,_,_ = review.trials.load()
    assert set(d['launch']).isdisjoint(p['launch'])
    assert set(d['launch'][:23]).isdisjoint(d['launch'][23:])
    return p,d,seconds,files


def panel(train,d,g):
    test = review.table(d,g)
    forced = np.full(len(test[0]),-1)
    forced[::8] = np.random.default_rng(155+g).integers(9,size=len(forced[::8]))
    roles = {k:review.run(train,test,k,forced) for k in review.MODES}
    y = test[1]
    i = np.arange(len(y))
    def won(role):
        return y[i,roles[role]['action']]
    for name,r in roles.items():
        r['vs_frozen'] = review.diff(won(name),won('frozen'))
        r['vs_nearest'] = review.diff(won(name),won('nearest'))
    ix = d['group']==g
    ids = d['index'][ix]
    return dict(roles=roles,opportunity=review.trials.group(d,ix),
                saved=ids[won('online')&~won('fixed')].tolist(),lost=ids[~won('online')&won('fixed')].tolist())


def report():
    t = process_time()
    p,d,cpu,files = load()
    train = tuple(np.concatenate(parts) for parts in zip(review.table(p,0),review.table(p,1)))
    panels = [panel(train,d,g) for g in (0,1)]
    roles = [g['roles']['online'] for g in panels]
    def net(r):
        return r['gain']-r['loss']
    usable = all(net(r['nominal'])>=1 and net(r['stable'])>=0 for r in roles)
    writes = (all(net(r['vs_frozen'])>0 for r in roles) and sum(net(r['retention']) for r in roles)>=0
              and all(sum(net(r['effects'][s]) for r in roles)>0 for s in ('win','loss')))
    cpu['score'] = process_time()-t
    return dict(panels=panels,usable=usable,writes=writes,cpu=cpu,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    out = report()
    _write(ROOT/'results.json',out)
    print(out['usable'],out['writes'],out['cpu'])
    for g in out['panels']:
        print('opportunity',g['opportunity']['legal']['full'],g['opportunity']['stable']['full'],g['saved'],g['lost'])
        for k,r in g['roles'].items():
            print(k,*r['nominal'].values(),r['stable']['won'],r['practice_before'],r['retention']['won'])
        print(g['roles']['online']['effects'])
