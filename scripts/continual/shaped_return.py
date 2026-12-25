"""CL1051. Check residual motion after an individually shaped empty return."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
from statistics import mean,median
import subprocess
from time import process_time

import numpy as np

from . import empty_response as prior,paired_turns as motion,continuous_ready_score as audit
from .empty_response import base,hold,sim,score,load

ROOT = Path('artifacts/cl1051_shaped_return')
SCRIPT = Path(__file__).with_suffix('.cjs')
ROLES = ('original','own','rotated','average')


def session(args):
    g,models,paths = args
    start = process_time()
    rows = [r for r in sim.play.read(base.path(g)) if r['role']=='startup']
    tape,cuts = [],[]
    for r in rows:
        tape.extend(hold.old.chain(r))
        cuts.append(dict(index=len(tape)-len(r['trace'])-30,origin=r['prefix']['origin']))
    packet = dict(commands=[t['issued'] for t in tape],sign=rows[0]['sign'],g=g,
                  models=models,cuts=cuts,alternate=base.play.job.run.alternate(g))
    data = json.loads(subprocess.check_output(['node',str(SCRIPT)],input=json.dumps(packet)+'\n',text=True))
    with sim.play.engine(base.play.SCRIPT) as engine:
        steps = engine(dict(pause=True,commands=packet['commands'],sign=packet['sign'],
                            mechanics=packet['alternate']),None)['warm']
    out = []
    cursor = 0
    for r,item,cut,branches in zip(rows,base.offers(g),cuts,data,strict=True):
        (key,level,angle,j),place,wrist,offset = item
        with base.play.view(g,key,place,wrist,offset),base.play.previous.ready.panel.mount(angle,level):
            rig,_ = sim.motor.prior.rig_for(key['mode'],key['flex'])
            def create():
                return sim.play.desk.World(rig,key['seed'],'empty')
            if not cursor:
                world = create()
                world.times[0] = 0.
            while cursor<cut['index']:
                world.advance(cursor,steps[cursor]['steps'])
                cursor += 1
            vals = {}
            for name,seq in branches.items():
                w = create()
                base.play.transfer(world,w,-1.5)
                w.flex = deepcopy(world.flex)
                for i,t in enumerate(seq):
                    if name=='original':
                        assert all(t[k]==steps[cursor+i][k] for k in ('issued','measured','steps'))
                    w.advance(i-45,t['steps'])
                cmd = np.array([packet['commands'][cursor-1],*[v['issued'] for v in seq]])
                assert abs(cmd).max()<=3 and abs(np.diff(cmd,axis=0)).max()<=2*360/4096
                assert seq[29]['issued']==cut['origin']
                stat = audit.blade(w)
                if name=='original' and r['seed'] in paths:
                    assert abs(stat['path']-paths[r['seed']])<1.e-6
                reached = next(i for i in range(30) if all(t['issued']==cut['origin'] for t in seq[i:]))
                vals[name] = dict(blade=stat,reached=reached,measured=motion.measure(seq,'measured'))
            out.append(dict(seed=r['seed'],flex=key['flex'],vals=vals))
    return out,process_time()-start


def totals(rows):
    seconds = sum(v['seconds'] for v in rows)
    turns = {k:sum(v['counts']['arm'][k] for v in rows)/seconds for k in ('turns','fast')}
    valid = [v['jerk'] for v in rows if v['jerk'] is not None]
    return dict(seconds=seconds,jerk=median(valid),moving=len(valid),**turns)


def summary(rows):
    def metrics(k):
        records = [r['vals'][k] for r in rows]
        return dict(flags=[r['seed'] for r in rows if r['vals'][k]['blade']['flag']],
                    path=mean(v['blade']['path'] for v in records),
                    peak=max(v['blade']['speed'] for v in records),last=mean(v['reached'] for v in records),
                    motion=totals([v['measured'] for v in records]))
    return {k:metrics(k) for k in ROLES}


def grade(rows):
    f,r,s = [summary(v) for v in ([x for x in rows if x['flex']],[x for x in rows if not x['flex']],rows)]
    checks = dict(path=f['own']['path']<=.8*f['original']['path'],
                  controls=f['own']['path']<min(f[k]['path'] for k in ('rotated','average')),
                  flags=len(s['own']['flags'])<len(s['original']['flags']),
                  rigid=not set(r['own']['flags'])-set(r['original']['flags']),
                  motion=all(s['own']['motion'][k]<=1.1*s['original']['motion'][k] for k in ('fast','turns','jerk')))
    return dict(flex=f,rigid=r,all=s,checks=checks,passed=all(checks.values()))


def main():
    start = process_time()
    files = {Path(__file__),SCRIPT,ROOT/'PROTOCOL.md',Path(motion.__file__),Path(audit.__file__)}
    ref = load(prior.ROOT/'results.json',files)
    files.update(map(Path,ref['pins']))
    old = load(base.ROOT/'results.json',files)
    paths = {r['seed']:r['recovery']['blade']['path'] for k in ('groups','waits') for r in old[k]['startup']}
    with ProcessPoolExecutor(4) as pool:
        groups,cpu = zip(*pool.map(session,[(g,ref['models'],paths) for g in range(4)]))
    rows = sum(groups,[])
    result = dict(grade(rows),rows=rows,cpu=sum(cpu)+process_time()-start,
                  pins={str(p):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    for k in ('flex','rigid','all'):
        print(k,[(name,v['path'],v['flags']) for name,v in result[k].items()])
    print(result['checks'],result['cpu'])


if __name__=='__main__':
    main()
