"""CL1299. Replay the revised motor observations, including timing and full history."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
from . import rise_play as run, rise_update_score as update, sliding_switch_score as parent
from .sliding_switch_score import skill,report,sim,base
from .rise_play import ROOT,ROLES

check = skill.check


def revise(r,fit,g):
    trace = []
    new = None
    changes = dict(update.model.samples(r))
    for i,t in enumerate(r['trace']):
        if i in changes:
            o = t['opening']
            ratio = update.model.predict(fit,o['ratio'],changes[i])[1]
            speed = o['rise']/o['ratio']
            new = dict(o,ratio=ratio,rise=speed*ratio,time=o['time']+2*speed*(ratio-o['ratio'])/g)
        trace.append(dict(t,opening=new) if new and t['opening'] else t)
    return dict(r,trace=trace)


def commands(rows,g,policy):
    fit = json.loads(update.BANK.read_text())
    gravity = -json.loads(update.G.read_text())['symmetric'][0][3]
    check([revise(r,fit,gravity) for r in rows],g,policy)


def verify(g):
    with (patch.multiple(parent,run=run,ROLES=ROLES),patch.object(skill,'check',commands)):
        return parent.verify(g)


def first(traces,g):
    for j in range(8):
        seed = run.FIRST+g*9+j
        a,b = [traces[k,seed] for k in ('online','carried')]
        assert a['prefix']==b['prefix']
        for i,(t,u) in enumerate(zip(a['trace'],b['trace'],strict=True)):
            assert t['obs']==u['obs'] and t['encoder']==u['encoder']
            if t['issued']!=u['issued']:
                earlier = [n for n,x in update.model.samples(a) if n<=i]
                assert earlier
                return dict(seed=seed,i=i,reads=earlier)


def main():
    earlier = report.earlier
    src,train = run.prior.ROOT/'results.json',update.ROOT/'results.json'
    old = json.loads(src.read_text())
    files = {Path(__file__),Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),src,train,
             ROOT/'PROTOCOL.md',*map(Path,old['pins']),*map(Path,json.loads(train.read_text())['pins']),
             *[run.path(g) for g in range(4)]}
    with ProcessPoolExecutor(4) as pool:
        groups,waits,holds,d,cpu = earlier.panel.panel.collect(pool.map(verify,range(4)),ROLES)
    start = process_time()
    traces = {('online',r['seed']):r for g in range(4) for r in sim.play.read(run.path(g))}
    for name in ('carried','constant'):
        k = 'online' if name=='carried' else name
        groups[name] = [dict(r,role=name) for r in old['groups'][k]]
        waits[name] = old['waits'][k]
        traces.update({(name,r['seed']):r for g in range(4) for r in sim.play.read(run.prior.path(g)) if r['role']==k})
    d['first'] = [first(traces,g) for g in range(4)]
    with patch.object(earlier.study.panel.run,'LEVEL',run.LEVEL):
        d['statistics'] = earlier.study.panel.summarize(groups,waits,traces)
    for name,s in d['statistics'].items():
        rows = groups[name]
        s['tracking'] = [report.inspect(traces[name,r['seed']],'clean') for r in rows]
        s['rooms'] = [base.count([r for r in rows if r['group']==g]) for g in range(4)]
        s['phases'] = {k:base.count([r for r in rows if r['offer'] in when]) for k,when in
                       dict(first=[0],turn=[2,5],later=[1,3,4,6,7],restored=[6,7]).items()}
        s['second'] = [r['seed'] for r in rows if r['active'][1:2]==[True]]
        print(name,s['all'],s['sustained'],flush=True)
    d['contrasts'] = {k:earlier.study.prior.audit.matched.contrast('online',k,groups,traces,waits)
                      for k in ('constant','carried')}
    earlier.base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)


if __name__=='__main__':
    main()
