"""CL1775. Attribute the difference between original frozen and trained active."""
from math import comb
import json
from pathlib import Path

import numpy as np

from . import landing_gain as exp
from .landing_gain import common, pair, fit
from .paired_departure import old,trial

ROOT = Path('artifacts/cl1775_landing_terms')
TERMS = ('bias','origin','side','response','last_rate','learn')
READOUT = exp.ROOT/'score.json'
FILMS = exp.ROOT/'results.json.gz'


def contribution(y):
    v = np.asarray(y,dtype=float)
    if v.shape[-1]!=64:
        raise ValueError('Need all 64 combinations')
    terms = []
    for k in range(6):
        bit = 1<<k
        term = sum((v[...,i+bit]-v[...,i])/(6*comb(5,i.bit_count()))
                   for i in range(64) if not i&bit)
        terms.append(term)
    x = np.stack(terms,axis=-1)
    np.testing.assert_allclose(x.sum(-1),v[...,63]-v[...,0],atol=1.e-10,rtol=0)
    return x


def samples(files):
    files.append(FILMS)
    previous = pair.read(FILMS)
    for sample,ref in zip(exp.cases(files,False),previous['rows'],strict=True):
        e,state,tape,_,_ = sample
        yield e,state,tape,ref,None
    for start in range(0,24,4):
        path = trial.ROOT/f'check-{start}.json.gz'
        files.append(path)
        block = pair.read(path)
        assert old.src.pins(list(map(Path,block['pins'])))==block['pins']
        for item in block['rows']:
            i = item['seed']-trial.FIRST
            path = trial.path(i,'prior')
            files.append(path)
            r, = pair.read(path)
            f = item['prior']['film']
            bank = old.audit.initial(r)
            e = pair.example(i,r,np.array(f['params']))
            yield e,bank['table'],f['tape'],item['prior'],bank


def measure(e,state,tape,ref,bank,play,sim,w):
    p, = e['p']
    mask = (np.arange(32)[:,None]>>np.arange(5))&1
    features = exp.apply(e,fit.baseline(e),exp.basis(e),exp.projection(e['frames']),w*mask[:,None,None,:])
    m = np.repeat(state[None],32,axis=0)
    a,b = play(p,e,features,m.copy(),learning='fixed')
    if bank:
        for label in ('cold','prior'):
            m = np.vstack((m,bank[label],bank[label]))
        features = np.concatenate((features,features[[0,31,0,31]]))
    c,d = play(p,e,features,m)
    u,q = np.vstack((a,c)),np.vstack((b,d))
    np.testing.assert_array_equal(u[32],tape)
    out = pair.metrics(e,p,u,q,sim)
    if bank:
        for k in ('phases','high_phases'):
            np.testing.assert_array_equal(out['across'][int(k=='high_phases'),:,32],
                                          np.asarray(ref[k])[[6,0,12]])
    else:
        for j,k in ((32,0),(63,2),(59,4),(0,7),(31,9)):
            np.testing.assert_array_equal(u[j,:,1:4],ref['pitch'][k])
            for ix,key in enumerate(('phases','high_phases')):
                np.testing.assert_array_equal(out['across'][ix,:,j],np.asarray(ref[key])[[6,0,12],k])
    return dict(seed=e['r']['seed'],hits=out['hits'],high=out['high'],floor=out['floor'],
                strong=out['strong'],turns=out['turns'],issued=out['issued'],
                opening=out['hits']>0,pairs=out['hits']>=2,
                start_speed=out['contact'][:,0,0],start_rise=out['contact'][:,0,1])


def summary(rows):
    data = {}
    for k in ('hits','high','floor','strong','turns','issued','opening','pairs'):
        y = np.array([r[k] for r in rows],dtype=int)
        t = contribution(y[:,:64])
        data[k] = dict(total=y.sum(0),contributions=t.sum(0),omit=t.sum(0)-t.max(0))
    return data


def main():
    files = [*exp.inputs(),Path(__file__),ROOT/'PROTOCOL.md',READOUT]
    w = np.array(json.loads(READOUT.read_bytes())['w'])
    with pair.runtime() as (play,sim):
        rows = [measure(*sample,play,sim,w) for sample in samples(files)]
    assert len(rows)==112
    stats = {'development':summary(rows[:88]),'second':summary(rows[88:])}
    common.write(ROOT,dict(rows=rows,stats=stats,terms=TERMS),files)


if __name__=='__main__':
    main()
