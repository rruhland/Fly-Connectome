"""CL096. Recount all returns, displacement and high-shot decisions."""
from pathlib import Path
import numpy as np
from . import blade_router as r
from .blade_router import DATA,ROOT,ROLES,g,_read,_write,digest


def score():
    files = {DATA,Path(__file__)}
    decisions = _read(DATA)
    assert all(digest(k)==h for k,h in decisions['pins'].items())
    earlier,_,_ = g.prior.load()
    main = np.flatnonzero(earlier['original'])
    old = _read(g.ROOT/'results.json')['rows'][41:]
    cpu = decisions['cpu']
    packets = {}
    for panel in range(2):
        for slot in range(4):
            path = ROOT/f'shots-{panel}-{slot}.json'
            files.add(path)
            meta = _read(path)
            cpu += meta['cpu']
            assert all(digest(k)==h for k,h in meta['pins'].items())
            with np.load(path.with_suffix('.npz')) as stream:
                blob = dict(stream)
            for n,index,ok,app in zip(blob['n'],blob['index'],blob['survived'],blob['approach'],strict=True):
                assert n not in packets
                h = main[n]
                np.testing.assert_array_equal(index,earlier['index'][h])
                np.testing.assert_array_equal(ok[0],earlier['survived'][h])
                np.testing.assert_allclose(app[0],earlier['approach'][h],atol=1.e-10)
                packets[n] = (ok,app[:,18]==1)
    nn = np.array([z['n'] for z in old])
    assert len(packets)==len(nn)==42
    plain = np.stack([packets[i][0][0] for i in nn])
    gap = np.array([z['gap'][-1] for z in old])
    paddle = np.array([z['seen'][1] for z in old])-gap/1000
    masks = dict(all=nn>=0,cl087=nn<23,cl088=nn>=23,excluding=nn!=13)
    scores = {}
    def changes(a,obs,ref):
        return dict(n=int(obs[a].sum()),gains=nn[a&obs&~ref].tolist(),losses=nn[a&~obs&ref].tolist())
    for j,key in enumerate(ROLES):
        row = decisions['decisions'][key]
        np.testing.assert_array_equal(nn,[z['n'] for z in row])
        take = np.array([z['high'] for z in row])
        switch = j*take.astype(int)
        win = np.stack([packets[i][0][k] for i,k in zip(nn,switch)])
        touch = np.array([packets[i][1][k] for i,k in zip(nn,switch)])
        error = 1000*abs(np.array([z['estimate'] for z in row])-paddle)
        scores[key] = {k:dict(used=int(take[a].sum()),blade_mae=float(error[a].mean()),
                              above=int((a&take&(gap>76)).sum()),contact=int(touch[a].sum()),
                              legal=changes(a,win[:,4],plain[:,4]),nine=changes(a,win.all(1),plain.all(1)))
                       for k,a in masks.items()}
    return dict(scores=scores,cpu=cpu,pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})


if __name__=='__main__':
    result = score()
    _write(ROOT/'results.json',result)
    print(result['cpu'])
    for key,v in result['scores'].items():
        x = v['all']
        print(key,x['used'],round(x['blade_mae'],1),x['above'],x['contact'],
              x['legal'],x['nine'],[v[k]['nine']['n'] for k in ('cl087','cl088','excluding')])
