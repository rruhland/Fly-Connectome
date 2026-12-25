"""CL1027. Replay the opening-only observer, compare to both complete histories."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import process_time

from . import session_clock_score as parent
from .opening_clock import ROOT,variant,run
from .session_clock_score import sim,base,load,paired,source,full


def verify(g):
    with variant():
        return parent.verify(g)


def divergence(r,s):
    if r['prefix']['origin']!=s['prefix']['origin']:
        return 'ready'
    for a,b in zip(r['trace'],s['trace'],strict=True):
        if a['issued']!=b['issued']:
            return dict(tick=a['i'],pitch=a['issued'][1:4]!=b['issued'][1:4],roll=a['issued'][4]!=b['issued'][4])
    return None


def grade(groups,waits,motion,previous):
    scores = {k:full.summary(v) for k,v in groups.items()}
    flags = {k:[r['seed'] for r in v+waits[k] if r['recovery']['blade']['flag']] for k,v in groups.items()}
    a,b = groups.values()
    changes = full.compare(a,b,full.strongest(a+b))
    fourth = changes['triple']
    held = [r['seed'] for v in waits.values() for r in v if r['allowed'] or r['wrote']]
    new = [r['seed'] for r,s in zip(a,b,strict=True) if r['gate'] is None and s['gate'] is not None]
    early = [r['seed'] for r in a if r['write'] is not None and r['write']<0]
    x,y = motion.values()
    assert x['seconds']==y['seconds']
    checks = dict(play=fourth['net']>=3 and fourth['drop_best_group']>0,
                  retain=changes['pair']['net']>=0 and changes['active']['net']>=0,
                  permission=not (held or new or early),flags=len(flags['opening'])<=len(flags['fixed']),
                  motion=all(x[f]<=1.1*y[f] for f in ('turns','jerk','fast')))
    return dict(scores=scores,flags=flags,changes=changes,checks=checks,held=held,new=new,early=early,
                explained=set(previous)<=set(fourth['gains']),motion=motion)


def main():
    begin = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(parent.__file__),Path(__file__).with_name('opening_clock.cjs'),
             Path(__file__).with_name('opening_clock.py')}
    old = load(run.ROOT/'results.json',files)
    files.update(map(Path,old['pins']))
    groups,waits = (dict(opening=[],fixed=old[k]['fixed']) for k in ('groups','waits'))
    holds,differences,cpu = [],[],0.
    windows = {k:[] for k in groups}
    with ProcessPoolExecutor(4) as pool:
        for g,(records,clockrow,elapsed) in enumerate(pool.map(verify,range(4))):
            assert clockrow==old['clocks'][g]
            cpu += elapsed
            for k,m,h in records:
                (groups if h is not None else waits)['opening'].append(m)
                if h is not None:
                    holds.append(h)
            with variant():
                files.add(run.path(g))
                rows = sim.play.read(run.path(g))
            fixed = [r for r in sim.play.read(source.path(g)) if r['role']=='nearest']
            same = sim.play.read(run.path(g))
            assert all(rows[0][f]==same[0][f] for f in ('warm','idle','prefix','x','cue','calibration'))
            for r,s,u in zip(rows,fixed,same,strict=True):
                assert r['seed']==s['seed']==u['seed']
                if r['level'] is None:
                    continue
                differences.append(dict(seed=r['seed'],fixed=divergence(r,s),calibrated=divergence(r,u)))
                blocks = [paired.extract(t) for t in (r,s)]
                n = min(map(len,blocks))
                if n:
                    for dst,block in zip(windows.values(),blocks,strict=True):
                        dst.append(paired.measure(block[:n],'measured'))
    movement = {k:paired.totals(v) for k,v in windows.items()}
    result = grade(groups,waits,movement,old['changes']['triple']['gains'])
    result.update(differences=differences)
    base.save(ROOT,files,result,groups,waits,holds,cpu+process_time()-begin)
    print(result['scores'],result['checks'],result['changes']['triple'],result['cpu'])


if __name__=='__main__':
    main()
