"""CL1667. Replay learned opening and continuation on unchanged optical streams."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import motor_recourse as study, gap_transfer as gap, delayed_reach as reach
from .motor_recourse import ROOT, MODES, run, motor, train, ref, src, law, fork


def model(files):
    path = ROOT/'fit.json.gz'
    fit = json.loads(gzip.decompress(path.read_bytes()))
    files.append(path)
    assert src.pins(list(map(Path,fit['pins'])))==fit['pins']
    return {k:np.array(fit[k]) for k in ('early','late','start','revision','credit','backed')}


def choose(fit,t,r,mode):
    if mode=='carrier' or t is None:
        return 0,0
    w = study.kernel(fit['start'],t)
    if mode=='commit':
        v = np.einsum('i,ijk->jk',w,fit['credit'])
        i,j = np.unravel_index(v.argmax(),v.shape)
    else:
        i = 0 if mode=='late' else int((w@fit['backed']).argmax())
        j = 0
        if r is not None and mode!='early':
            q = study.kernel(fit['revision'],r)
            j = int((q@fit['credit'][:,i]).argmax())
    return int(i),int(j) if r is not None else 0


def switch(files):
    path = reach.ROOT/'results.json.gz'
    files.extend((path,Path(reach.__file__),Path(gap.__file__)))
    rows = json.loads(gzip.decompress(path.read_bytes()))['rows']
    w = np.array(json.loads(run.BASE.read_bytes())['models']['free']['w'])
    for g in range(4):
        source = gap.path(g,'carry')
        files.append(source)
        records = json.loads(gzip.decompress(source.read_bytes()))[:-1]
        out = []
        for r,z in zip(rows[g*6:g*6+6],records,strict=True):
            r = dict(r,group=g,offer=z['offer'])
            e = run.example(r,z,'switch',True,w)
            p = np.array(r['params'])
            e.update(p=[p],setup=law.calibration('constant',p[109],2.,0.))
            out.append(e)
        yield out


def replay(play,sim,fit,history,i):
    base = run.start(len(MODES))
    state = base.copy()
    for e in history:
        r = e['r']
        state[-2:] = base[-2:]
        pairs = [choose(fit,*study.cues(e,m[:24].reshape(3,8)[:,:3].sum(1)),mode)
                 for mode,m in zip(MODES,state,strict=True)]
        a,b = np.array(pairs).T
        x = study.rates(e,fit['early'][a],fit['late'][b])
        p = e['p'][i]
        u,_ = play(p,e,x,state)
        state[-1:] = base[-1:]
        u[-1:],_ = play(p,e,x[-1:],state[-1:],learning='fixed')
        motor.check_commands(e,u)
        y = sim(p,u,e['setup'])
        hits = [run.fit.prev.count(y,e['deadline'],mm).tolist() for mm in (40,45,50)]
        if r['offer']==0:
            np.testing.assert_array_equal(u[1],u[-2])
        yield dict(seed=r['seed'],offer=r['offer'],group=r['group'],panel=e['panel'],arm=i,
           level=p[109],choices=pairs,hits=hits[1],lo=hits[0],hi=hits[2],
           changed=(u!=u[1]).any(axis=(1,2)).tolist(),active=e['r']['start'] is not None,
           revised=e['cut']!=e['stop'],lifts=y[:,1:3,:4].tolist())


def summary(rows):
    stats = {}
    n = np.array([r['hits'] for r in rows])
    for i,mode in enumerate(MODES):
        delta = n[:,i]-n[:,0]
        stats[mode] = dict(hits=int(n[:,i].sum()),gain=int(delta.clip(min=0).sum()),
            lost=int((-delta).clip(min=0).sum()),reached=[int((n[:,i]>=k).sum()) for k in (1,2,3,4,8)],
            first=sum(r['hits'][i] for r in rows if r['offer']==0),
            groups=[sum(r['hits'][i] for r in rows if r['group']==g) for g in range(4)],
            lo=sum(r['lo'][i] for r in rows),hi=sum(r['hi'][i] for r in rows),
            changed=sum(r['changed'][i] for r in rows))
    return stats


def main():
    files = [Path(__file__),*run.sources()]
    fit = model(files)
    rows = []
    with run.runtime() as play,law.runtime(fork) as sim:
        for history in train.histories(files,True):
            for i in range(2):
                rows.extend(replay(play,sim,fit,history,i))
        assert len(rows)==96
        for history in switch(files):
            rows.extend(replay(play,sim,fit,history,0))
    assert len(rows)==120
    stats = dict(screen=summary(rows[:96]),switch=summary(rows[96:]))
    for panel in ('constant','both'):
        for i in range(2):
            stats[f'{panel}-{i}'] = summary([r for r in rows if r['panel']==panel and r['arm']==i])
    for key,s in stats.items():
        print(key,{k:v['hits'] for k,v in s.items()})
    with (ROOT/'screen.json').open('x') as f:
        json.dump(dict(rows=rows,stats=stats,cpu=ref.job.cpu(),pins=src.pins(files)),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
