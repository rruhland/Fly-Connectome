"""CL1764. Preserve small readout changes across quantized writes."""
from contextlib import contextmanager
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from . import strike_revision as common, shape_trial as new
from .strike_revision import base

run = base.run
ROOT = Path('artifacts/cl1764_rate_residue')
HEADER = Path(__file__).with_suffix('.hpp')
LATEST = new.ROOT/'results.json.gz'
SOURCE = common.ROOT/'results.json.gz'
MODES = ('active','held','separate','residue','whole')


def expansion():
    source = run.CPP.read_text()
    name = 'struct Controller {'
    slot = 'd[i]=clamp(delta,lo,hi);'
    assert source.count(name) == source.count(slot) == 1
    source = source.replace(name,HEADER.read_text()+'\n'+name+'\n    Residue revisions;')
    return source.replace(slot,slot+"""
            if(policy>=3){
                double live=raw+.32*v[i]-.10*u[i];
                double fixed=live+a[1]*(clamp((static_body[i]-.45)/.32,-1.5,1.5)-z);
                d[i]=revisions.increment(i,policy,live,fixed,lo,hi);
            }""")


@contextmanager
def runtime():
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/'readout.cpp'
        path.write_text(expansion())
        with patch.multiple(run,CPP=path,POLICIES=run.POLICIES+MODES[2:]),base.fit.runtime() as pair:
            yield pair


def fresh(files):
    d = json.loads(gzip.decompress(LATEST.read_bytes()))
    assert base.src.pins(list(map(Path,d['pins']))) == d['pins']
    w = np.asarray(json.loads(run.BASE.read_bytes())['models']['free']['w'])
    for i,r in enumerate(d['attempts']):
        path = new.path(i,'frozen')
        files.append(path)
        row, = json.loads(gzip.decompress(path.read_bytes()))
        f = r['actual']['frozen']['film']
        m = new.state(row,'frozen')
        np.testing.assert_array_equal(m[:24],r['initial']['frozen'])
        p = np.asarray(f['params'])
        e = base.films.film.example(f,row,'recent',w)
        e.update(p=[p],setup=base.fit.law.calibration('constant',p[109],2.,0.))
        yield e,m[None]


def inputs(e, w, x, cmd, detail):
    """Recompute the continuous intent and permissible changes independently."""
    start,stop = e['r']['start'],e['stop']
    if start is None:
        return None,None
    previous = cmd[:,start-1:stop-1,1:4]
    v = previous-cmd[:,start-2:stop-2,1:4]
    u = previous-e['origin']
    cap = np.where(x[:,:,1:2] > .120-1/30,4.,8.)
    def room(a):
        return np.minimum(a,np.floor((a+4)/2))
    lo = np.maximum(np.maximum(-cap,v-x[:,:,:1]),-room(34+u+np.minimum(0.,e['origin'])))
    hi = np.minimum(np.minimum(cap,v+x[:,:,:1]),room(34-u-np.maximum(0.,e['origin'])))
    entry = w[:,:24].reshape(len(w),3,8)[:,:,:3].sum(2)
    live = detail[:,start:stop,3:6]
    def intent(body):
        z = np.clip((body-.45)/.32,-1.5,1.5)
        return np.clip(x[:,:,2::11]+x[:,:,3::11]*z+.32*v-.1*u,lo,hi)
    a,b = intent(entry[:,None,:]),intent(live)
    actual = cmd[:,start:stop,1:4]-previous
    desired = b-a
    delivered = actual-np.floor(a+.5)
    expected = np.empty_like(actual)
    rem = np.zeros_like(actual[:,0])
    units = len(w)//len(MODES)
    for j in range(stop-start):
        z = np.floor(a[:,j]+.5)
        for m in range(len(MODES)):
            ids = slice(m*units,(m+1)*units)
            if m<2:
                v0 = b[ids,j] if not m else a[ids,j]
            elif m==4:
                v0 = b[ids,j]+rem[ids]
            else:
                v0 = z[ids]+desired[ids,j]+rem[ids]
            v0 = np.clip(v0,lo[ids,j],hi[ids,j])
            expected[ids,j] = np.floor(v0+.5)
            if m>=3:
                rem[ids] = v0-expected[ids,j]
    np.testing.assert_array_equal(actual,expected,err_msg=str(e['r']['seed']))
    # On held controls the stored detail is the fixed readout.
    error = abs(np.cumsum(desired-delivered,axis=1))
    return error.mean(axis=(1,2)),error.max(axis=(1,2))


def replay(play,sim,e,bank,old):
    count = len(bank)
    p, = e['p']
    x = np.repeat(base.fit.baseline(e)[None],count,axis=0)
    outputs = [play(p,e,x,bank.copy(),policy='cap' if mode in ('held','active') else mode,
                    learning='snapshot' if mode=='held' else 'carry',detail=True) for mode in MODES]
    u, detail = (np.concatenate(group) for group in zip(*outputs,strict=True))
    common.validate(e,u)
    error, peak = inputs(e,np.tile(bank,(len(MODES),1)),
                         np.tile(x,(len(MODES),1,1)),u,detail)
    n, high = common.grade(sim,e,u)
    k, end = e['r']['start'], e['stop']
    if old:
        np.testing.assert_array_equal(u[:4,:,1:4],old['pitch'][:4])
        for values,name in ((n,'phases'),(high,'high_phases')):
            np.testing.assert_array_equal(values[:,:4],np.asarray(old[name])[:,:4])
    else:
        np.testing.assert_array_equal(u[1],e['tape'])
    if k is None:
        turn, issued, tail = [np.zeros(len(u),int)]*3
    else:
        turn, issued, tail = base.motion.motion(e,detail[:,:,:3],u)[1:]
    changes = [next((j-k for j,x in enumerate(cmd) if not np.array_equal(u[i%count,j],x)),None)
               for i,cmd in enumerate(u)]
    return dict(seed=e['r']['seed'],panel=old['panel'] if old else 1758,start=k,stop=end,
                pitch=u[:,:,1:4].astype(int), hits=n[6],high=high[6],phases=n,high_phases=high,
                floor=n.min(0),strong=high.min(0),turns=turn,issued=issued,tail=tail,
                error=error,peak=peak,first=changes)


def stats(rows,count):
    n = np.array([r['hits'] for r in rows])
    a = n[:,np.arange(n.shape[1])%count]
    return dict(n=len(rows),openings=(n>0).sum(0),lost=((n==0)&(a>0)).sum(0),
                error=np.mean([r['error'] for r in rows if r['error'] is not None],0),
                max_travel=np.max([r['tail'] for r in rows],0),
                **{k:np.sum([r[k] for r in rows],0)
                   for k in ('hits','high','floor','strong','turns','issued')})


def main():
    files = [*common.inputs(),ROOT/'PROTOCOL.md',Path(__file__),HEADER,LATEST,SOURCE,
             Path(new.__file__),Path(new.active.__file__),Path(new.boundary.__file__)]
    existing = json.loads(gzip.decompress(SOURCE.read_bytes()))
    assert base.src.pins(list(map(Path,existing['pins']))) == existing['pins']
    rows,extra = [],[]
    with runtime() as (play,sim):
        for (e,data,_),old in zip(common.episodes(files),existing['rows'],strict=True):
            assert old['seed'] == data['seed']
            bank = run.start(2)
            bank[:,:24] = np.asarray(data['initial'])[[0,3]]
            rows.append(replay(play,sim,e,bank,old))
        for e,bank in fresh(files):
            extra.append(replay(play,sim,e,bank,None))
    stats_main = stats(rows,2)
    stats_main['error'] = stats_main['error'].tolist()
    stats_main['error'][2:4] = [None,None]
    additional = stats([r for r in extra if r['seed']!=175806],1)
    additional['error'] = additional['error'].tolist()
    additional['error'][1] = None
    common.write(ROOT,dict(modes=MODES,rows=rows,extra=extra,
                 stats=stats_main,other=additional),files)


if __name__ == '__main__':
    main()
