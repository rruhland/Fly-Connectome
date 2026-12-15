"""CL196. Select one complete game per start and update only from its opening."""
from pathlib import Path
import numpy as np
from . import mapping_games as trial
from .mapping_games import ROOT,DATA,POLICIES,OFFSETS,GAIN,games,fresh,_read,_write,digest


def issue(mode,prob,view):
    x,raw,geometry = view
    offset = .06*(prob@GAIN)*(raw if mode=='raw' else x)
    if mode=='reverse':
        offset *= -1
    if mode=='geometry':
        offset[:] = geometry
    if mode=='zero':
        offset[:] = 0.
    return abs(np.clip(offset,-.24,.24)[:,None]-OFFSETS).argmin(1)


def update(prob,x,reading):
    error = (reading[:,None]-.06*GAIN*x)/.035
    logp = np.log(np.maximum(prob,1.e-300))-.5*error**2
    w = np.exp(logp-logp.max(1,keepdims=True))
    return w/w.sum(1,keepdims=True)


def play(mode,banks,views,read):
    prob = banks.get(mode,banks['six']).copy()
    if mode=='cold':
        prob[:] = 1./7
    choices = []
    for i,view in enumerate(views):
        a = issue(mode,prob,view)
        choices.append(a)
        if mode in ('cold','continue'):
            reading = read(i,a)
            keep = np.isfinite(reading)
            prob[keep] = update(prob[keep],view[0],reading[keep])
    return np.stack(choices),prob


def describe(table,a):
    rows = table[np.arange(len(table))[:,None],a]
    hit = rows[:,:,0].astype(bool)
    ref = table[:,0,0,None].astype(bool)
    mean = lambda x:float(x.sum(0).mean())
    return dict(openings=mean(hit),early=mean(hit[:4]),immediate=mean(~hit),total=mean(rows[:,:,1]),
                median=float(np.median(rows[:,:,1],axis=0).mean()),misses=mean(rows[:,:,2]),
                gains=mean(hit&~ref),losses=mean(ref&~hit),read=mean(np.isfinite(rows[:,:,3])))


def evaluate(banks,images,table):
    scores = {}
    for mode in POLICIES:
        a,post = play(mode,banks,images[:,1],lambda i,a:table[i,a,3])
        nominal = np.stack([issue(mode,post,v) for v in images[:,0]])
        scores[mode] = dict(**describe(table,a),nominal=describe(table,nominal))
    return scores


def report():
    meta = ROOT/'checks.json'
    log = _read(meta)
    assert all(digest(k)==v for k,v in log['pins'].items())
    files = {meta,DATA,Path(__file__),Path(trial.__file__)}
    with np.load(DATA) as f:
        data = dict(f)
    banks = {k:data[k] for k in ('one','six','wins','faults')}
    assert all(v.shape==(256,7) for v in banks.values())
    results = []
    for i,root in enumerate([games.ROOT,fresh.ROOT]):
        path = root/'results.json'
        files.add(path)
        panels = []
        for view,check in enumerate(_read(path)['panels'],1):
            p = evaluate(banks,data['images'][i][:,[0,view]],data['table'][i])
            for k in ('zero','geometry'):
                for field in ('openings','total'):
                    assert p[k][field]==check['scores'][k][field],(i,k,p[k][field],check['scores'][k][field])
            panels.append(p)
        def mean(k):
            return np.mean([p[k]['openings'] for p in panels])
        transfer = all(p['six']['openings']>=p['zero']['openings']+1 and
                       p['six']['openings']>p['reverse']['openings'] and
                       p['six']['total']>p['zero']['total'] for p in panels) and mean('six')>mean('one')
        online = mean('continue')>max(mean('six'),mean('cold')) and all(
            p['continue']['nominal']['openings']>=p['six']['nominal']['openings'] for p in panels)
        results.append(dict(transfer=bool(transfer),online=bool(online),panels=panels))
    return dict(results=results,cpu=log['cpu'],commands=data['commands'].tolist(),
              transfer=all(r['transfer'] for r in results),online=all(r['online'] for r in results),
              pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['cpu'],r['commands'],r['transfer'],r['online'])
    for s in r['results']:
        print(s['transfer'],s['online'])
        for k in POLICIES:
            print(k,np.round([[p[k]['openings'],p[k]['total'],p[k]['nominal']['openings']] for p in s['panels']],2).ravel())
