"""CL1224. Offline physics forks at the same real decision in each simulated history."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import subprocess

from . import cycle_reach as base, response_return as run
from .cycle_reach import play,sim,old,space,digest

ROOT = Path('artifacts/cl1224_paired_reach')
LEVELS = (.57,.66,.76)


def prefix(g):
    rows = [r for r in sim.play.read(run.ROOT/'switch'/run.path(g).name)
            if r['role']=='carry' and r['level'] is not None]
    commands,starts = [],[]
    for r in rows:
        commands.extend(r['warm']+r['idle']+r['prefix']['prep'])
        starts.append(len(commands))
        commands.extend(r['trace'])
    packet = dict(commands=[t['issued'] for t in commands],sign=rows[0]['sign'],alternate=play.job.run.alternate(g))
    msg = dict(packet,cuts=[],patterns=[])
    response = json.loads(subprocess.check_output(['node',space.SCRIPT],input=json.dumps(msg),text=True))
    assert response['measured']==[t['measured'] for t in commands]
    tape = response['steps']
    records,worlds,inputs = [],[],[]
    previous = None
    with patch.object(sim.play.desk.optics,'Flex',lambda *_:old.Response(old.TOOLS[g])):
        for r,item,start in zip(rows,list(run.offers(g,False))[:8],starts,strict=True):
            (key,level,angle,j),place,wrist,offset = item
            assert key['seed']==r['seed'] and level==r['level'] and angle==r['angle']
            with play.view(g,key,place,wrist,offset),play.previous.ready.panel.mount(angle,level):
                rig,_ = sim.motor.prior.rig_for(key['mode'],key['flex'])
                world = sim.play.desk.World(rig,key['seed'],'drop')
                world.kind = 'empty'
                before = len(r['warm'])+len(r['idle'])+len(r['prefix']['prep'])
                if previous is None:
                    world.times[0] = (-15-before)/30
                else:
                    play.transfer(previous,world,(-15-before)/30)
                for i in range(-before,0):
                    world.advance(i-15,tape[start+i])
                w = sim.play.desk.World(rig,key['seed'],'drop')
                play.transfer(world,w,-.5)
                found = False
                result = dict(seed=r['seed'],original=level,g=g,reference=base.values(r['contacts']))
                for i,t in enumerate(r['trace']):
                    if t['readout'] and not found:
                        assert t['obs']['allowed'] and t['started'] and not t['stopped']
                        assert i>=16 and all(u['issued']==r['prefix']['origin'] for u in r['trace'][:i])
                        found = True
                        for law in LEVELS:
                            b = space.fork(w)
                            b.elasticity = law
                            records.append(dict(result,at=t['i'],level=law,prior=len(b.hits)))
                            worlds.append(b)
                            inputs.append(base.pack(b,dict(r,level=law),t,start+i))
                    w.advance(t['i'],tape[start+i])
                assert w.hits==r['contacts'] and w.end==r['end'],r['seed']
                previous = w
                if not found:
                    records.extend(dict(result,level=law) for law in LEVELS)
    return records,worlds,dict(packet,rows=inputs)


def probe(g):
    with run.setup(g,False),patch.object(base,'prefix',prefix):
        return base.probe(g)


def grade(rows,labels):
    def report(v):
        def tally(smooth):
            return [sum(any(smooth is None or labels[i][-1]==smooth for i in r['choices'][k])
                        for r in v if 'at' in r) for k in range(4)]
        return dict(n=len(v),starts=sum('at' in r for r in v),any=tally(None),smooth=tally(True),
                    abrupt=tally(False),common_pair=max(sum(i in r['choices'][1] for r in v if 'at' in r)
                                                        for i in range(len(labels))),
                    options=[len(r['choices'][1]) if 'at' in r else 0 for r in v])
    scores = {}
    for law in LEVELS:
        v = [r for r in rows if r['level']==law]
        earlier = [r for r in v if r['original']==.57 and base.events(r['reference'])[0]]
        scores[str(law)] = dict(all=report(v),weak_seconds=report(earlier))
    common = {}
    for r in rows:
        if 'at' not in r:
            continue
        ids = set(r['choices'][1])
        common.setdefault(r['seed'],ids).intersection_update(ids)
    return dict(scores=scores,shared={k:sorted(v) for k,v in common.items()})


def main():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md'}
    for p in (base.ROOT/'results.json',run.ROOT/'switch/results.json'):
        files.update([p,*map(Path,json.loads(p.read_text())['pins'])])
    with ProcessPoolExecutor(4) as pool:
        groups,cpu = zip(*pool.map(probe,range(4)))
    rows = sum(groups,[])
    labels = base.patterns()[1]
    d = dict(grade(rows,labels),rows=rows,patterns=labels,cpu=sum(cpu)+process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['scores'],d['cpu'])


if __name__=='__main__':
    main()
