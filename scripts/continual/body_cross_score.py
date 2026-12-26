"""CL1244. Audit the exchanged histories and contrast matched installations."""
from pathlib import Path
import json
from time import process_time
from unittest.mock import patch

import numpy as np

from . import body_cross as run, separate_start_score as prior
from .body_cross import ROOT, ROLES
from .personal_start_score import original,linear,paired,sim,earlier,blend


def first(a,b):
    for r,s in zip(a,b,strict=True):
        assert r['prefix']==s['prefix']
        for t,u in zip(r['trace'],s['trace'],strict=True):
            assert t['encoder']==u['encoder'] and t['obs']==u['obs']
            if t['issued']!=u['issued']:
                assert t['readout']['weights']!=u['readout']['weights']
                return dict(seed=r['seed'],i=t['i'],a=t['issued'],b=u['issued'])
    raise AssertionError('No differing command')


def verify(g):
    start = process_time()
    assert run.alternate(g)!=run.play.job.run.alternate(g)
    source = prior.independently()['mean'].reshape(3,8)
    old = original.panel.continuous.dense
    def dense(history,arms):
        role = history[0]['role']
        if role!='reference':
            w = source[[1,2,0]] if role=='wrong' else source
            arms = dict(arms,broad=dict(arms['broad'],mean=w.ravel()))
        return old(history,arms)
    with (patch.object(run.play.job.run,'alternate',run.alternate),
          patch.multiple(original,run=run,ROLES=ROLES),
          patch.object(original.panel.continuous,'dense',dense),
          patch.multiple(linear,linearize=paired.combined,verify=paired.check)):
        result = original.verify(g)
    current = sim.play.read(run.path(g))
    old_rows = sim.play.read(run.prior.path(g))[:9]
    for k in ROLES:
        history = [r for r in current if r['role']==k]
        blend.check([dict(r,role='fresh') for r in history])
        for j,(a,b) in enumerate(zip(history,old_rows,strict=True)):
            assert all(a[f]==b[f] for f in ('seed','mode','sign','angle','level','release_z','framing'))
            assert a['offer']==j and a['level']==run.level(g,j)
            if not j:
                assert [t['issued'] for t in a['warm']]==[t['issued'] for t in b['warm']]
                assert [t['encoder'] for t in a['warm']]!=[t['encoder'] for t in b['warm']]
        if k!='mean':
            first(current[:9],history)
    return (*result[:-1],process_time()-start)


def count(rows):
    def n(h):
        return sum(len(r['active'])>h and all(r['active'][1:h+1]) for r in rows)
    return dict(n=len(rows),second=n(1),pair=n(2),triple=n(3),
                hits=sum(sum(r['active']) for r in rows),
                first=n_first(rows),restored=sum(len(r['active'])>=3 and all(r['active'][1:3])
                                                for r in rows if r['offer']>=6),
                misses=sum(r['gate'] is None for r in rows))


def n_first(rows):
    return sum(len(r['active'])>=3 and all(r['active'][1:3]) for r in rows if r['offer']==0)


def contrast():
    current = ROOT/'results.json'
    new,old = [json.loads((root/'results.json').read_text()) for root in (ROOT,run.prior.ROOT)]
    orders = {}
    for flag in (0,1):
        data = {}
        for k in ROLES:
            rows = [r for g in range(4) for r in (new if flag==run.alternate(g) else old)['groups'][k]
                    if r['group']==g]
            assert len(rows)==32
            data[k] = dict(**count(rows),rooms=[count([r for r in rows if r['group']==g]) for g in range(4)])
        orders[flag] = data
    for k in ROLES:
        for d in (old,new):
            check = count(d['groups'][k])
            observed = d['statistics'][k]['all']
            assert all(check[v]==observed[v] for v in ('second','pair','triple','misses'))
            assert check['hits']==observed['all_active']
    interaction = {}
    for metric in ('hits','pair'):
        values = [sum(sign*(order['wrong']['rooms'][g][metric]-order['mean']['rooms'][g][metric])
                      for order,sign in ((orders[1],1),(orders[0],-1))) for g in range(4)]
        interaction[metric] = dict(by_room=values,outside=sum(values)-max(values),
                                   consistent=sum(v>0 for v in values)>=3 and sum(values)>max(values))
    commands = []
    for g in range(4):
        for src in (run.prior,run):
            rows = sim.play.read(src.path(g))
            commands.append(dict(g=g,alternate=run.alternate(g) if src==run else not run.alternate(g),
                                 **first(rows[:9],rows[9:18])))
    new.update(orders=orders,interaction=interaction,first_difference=commands)
    current.write_text(json.dumps(new,allow_nan=False)+'\n')
    print(interaction)


def main():
    saved = run.prior.ROOT/'results.json'
    files = {Path(__file__),Path(run.__file__),Path(prior.__file__),ROOT/'PROTOCOL.md',
             saved,*map(Path,json.loads(saved.read_text())['pins']),*[run.path(g) for g in range(4)]}
    summary = earlier.study.summarize
    def summarize(*args):
        with patch.object(earlier.study.panel.run,'LEVEL',run.LEVEL):
            return summary(*args)
    with patch.object(earlier.study,'summarize',summarize):
        earlier.report(run,ROLES,verify,files,{},'blend')
    contrast()


if __name__=='__main__':
    main()
