"""CL1090. Conditional reach from whole movements on recorded desk histories."""
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import resource
import subprocess
from time import process_time
from unittest.mock import patch
import numpy as np
from . import third_space as last, unseen_mount
from .third_space import sim,old,play,trial,run,space
from .position_response import digest

ROOT = Path('artifacts/cl1090_cycle_reach')
SCRIPT = Path(__file__).with_suffix('.cjs')


def patterns():
    seq = {}
    for prep in ('','d','dd','ddd','s','ss','u','ud','udd'):
        for up in range(2,8):
            for down in range(2,8):
                x = [dict(d=8,s=0,u=-8)[c] for c in prep]+[-8]*up+[8]*down+[-8]*30
                # Remove repeated inputs before the first drive.
                for smooth in (False,True):
                    values = [(a+b)//2 for a,b in zip([0]+x,x)] if smooth else x
                    seq.setdefault(tuple(values[:30]),(prep,up,down,smooth))
    return list(seq),list(seq.values())


def pack(w,r,t,cut):
    R = w.frames[-1].rotation@unseen_mount.rotation(r['angle'])
    f = w.frames[-1]
    face = f.base+w.rig.blade_gain*f.flex*R[:,2]
    modes = [[m.omega,m.decay,g*w.rig.blade_gain/.65,m.offset,m.speed] for m,g in w.flex.modes]
    assert abs(w.times[-1]-t['i']/30)<1.e-10 and len(w.hits)<=1 and w.end is None
    return dict(at=t['i'],cut=cut,seed=r['seed'],angle=math.radians(r['angle']),level=r['level'],
                origin=r['prefix']['origin'],hits=w.hits,ball=w.ball.tolist(),velocity=w.velocity.tolist(),
                normal=R[:,2].tolist(),face=face.tolist(),z=f.base[2],modes=modes)


def values(hits):
    return [[h[k] for k in ('speed','rise','radius','time')] for h in hits]


def prefix(g):
    rows = [r for r in sim.play.read(trial.path(g)) if r['role']=='early' and r['level'] is not None]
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
        for r,item,start in zip(rows,list(run.offers(g))[:8],starts,strict=True):
            (key,level,angle,j),place,wrist,offset = item
            assert key['seed']==r['seed'] and level==r['level'] and angle==r['angle']
            with play.view(g,key,place,wrist,offset),play.previous.ready.panel.mount(angle,level):
                rig,_ = sim.motor.prior.rig_for(key['mode'],key['flex'])
                world = sim.play.desk.World(rig,key['seed'],'drop')
                world.kind = 'empty'
                before = len(r['warm'])+40
                if previous is None:
                    world.times[0] = (-15-before)/30
                else:
                    play.transfer(previous,world,-55/30)
                for i in range(-before,0):
                    world.advance(i-15,tape[start+i])
                w = sim.play.desk.World(rig,key['seed'],'drop')
                play.transfer(world,w,-.5)
                result = dict(seed=r['seed'],level=level,g=g,reference=values(r['contacts']))
                for i,t in enumerate(r['trace']):
                    if t['readout'] and 'at' not in result:
                        assert t['obs']['allowed'] and t['started'] and not t['stopped']
                        assert i>=16 and all(u['issued']==r['prefix']['origin'] for u in r['trace'][:i])
                        result.update(at=t['i'])
                        worlds.append(space.fork(w))
                        inputs.append(pack(worlds[-1],r,t,start+i))
                    w.advance(t['i'],tape[start+i])
                assert w.hits==r['contacts'] and w.end==r['end']
                previous = w
                records.append(result)
    return records,worlds,dict(packet,rows=inputs)


def events(v):
    def hit(j):
        return j<len(v) and v[j][0]>.05 and v[j][1]>=.045
    a,b,c = hit(1),hit(2),hit(3)
    return [a,a and b,a and b and len(v)>=4,a and b and c]


def probe(g):
    begin = process_time()
    records,worlds,packet = prefix(g)
    packet['patterns'] = patterns()[0]
    response = json.loads(subprocess.check_output(['node',SCRIPT],input=json.dumps(packet),text=True))
    live = [r for r in records if 'at' in r]
    for r,w,options,verify in zip(live,worlds,response['results'],response['verified'],strict=True):
        flags = np.array(list(map(events,options)))
        r.update(choices=[np.flatnonzero(col).tolist() for col in flags.T],verified={})
        for key,tape in verify.items():
            b = space.fork(w)
            for i,steps in enumerate(tape):
                b.advance(r['at']+i,steps)
                if b.end or len(b.hits)>=5:
                    break
            data = values(b.hits)[:4]
            np.testing.assert_allclose(data,options[int(key)][:4],atol=1.e-8,rtol=0.)
            r['verified'][key] = data
        for k,ids in enumerate(r['choices']):
            assert not ids or any(events(v)[k] for v in r['verified'].values())
    use = resource.getrusage(resource.RUSAGE_CHILDREN)
    return records,process_time()-begin+use.ru_utime+use.ru_stime


def grade(rows,n):
    def summary(sub):
        live = [r for r in sub if 'at' in r]
        reference = np.array([events(r['reference']) for r in sub]).sum(axis=0)
        success = [np.bincount([j for r in live for j in r['choices'][i]],minlength=n) for i in range(4)]
        return dict(n=len(sub),starts=len(live),reference=reference.tolist(),
                    possible=[sum(bool(r['choices'][i]) for r in live) for i in range(4)],
                    common=[int(v.max()) for v in success],index=[int(v.argmax()) for v in success])
    return dict(all=summary(rows),levels={str(e):summary([r for r in rows if r['level']==e])
                                          for e in (.45,.53,.61,.69)})


def main():
    start = process_time()
    old_result = trial.ROOT/'results.json'
    files = {Path(__file__),SCRIPT,ROOT/'PROTOCOL.md',old_result,space.SCRIPT,
             *[Path(m.__file__) for m in (last,space,unseen_mount)],*map(Path,json.loads(old_result.read_text())['pins'])}
    with ProcessPoolExecutor(4) as pool:
        groups,cpu = zip(*pool.map(probe,range(4)))
    rows = sum(groups,[])
    _,labels = patterns()
    result = dict(grade(rows,len(labels)),rows=rows,patterns=labels,cpu=sum(cpu)+process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'],len(labels),result['all'],result['levels'])


if __name__=='__main__':
    main()
