"""CL1085. Fork a recorded body and evaluate reach at an actual collision."""
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from pathlib import Path
import json
from statistics import median
from time import process_time
import subprocess
import resource
from unittest.mock import patch
from . import short_desk as run, blade_sessions as old, exposure_score as score
from .short_desk import play
from .position_response import digest

ROOT = Path('artifacts/cl1085_stroke_space')
SCRIPT = Path(__file__).with_suffix('.cjs')
sim = old.sim


def patterns():
    out = {}
    for k in range(5):
        out[f'hold{k}'] = [0]*k+[-8]*(26-k)
        if k:
            out[f'down{k}'] = [8]*k+[-8]*(26-k)
            out[f'smooth{k}'] = [8]*(k-1)+[4,-4]+[-8]*(25-k)
    return out


def fork(w):
    b = copy(w)
    b.flex = copy(w.flex)
    b.frames,b.times = w.frames[-1:],w.times[-1:]
    b.ball,b.velocity = w.ball.copy(),w.velocity.copy()
    b.hits = [h.copy() for h in w.hits]
    return b


def measure(hits):
    if len(hits)<2:
        return dict(second=False,third=False,active=False)
    b = hits[1]
    return dict(second=True,third=len(hits)>=3,active=bool(score.active(b)),speed=b['speed']*1000,
                rise=b['rise']*1000,radius=b['radius']*1000,time=b['time'])


def probe(g):
    begin = process_time()
    rows = [r for r in sim.play.read(run.path(g)) if r['role']=='local' and r['level'] is not None]
    commands,cuts,starts = [],{},[]
    for r in rows:
        commands.extend(r['warm']+r['idle']+r['prefix']['prep'])
        starts.append(len(commands))
        for t in r['trace']:
            if t['started'] and not t['stopped'] and t['readout']:
                cuts.setdefault(r['seed'],len(commands))
            commands.append(t)
    seq = patterns()
    packet = dict(commands=[t['issued'] for t in commands],sign=rows[0]['sign'],
                  alternate=play.job.run.alternate(g),cuts=list(cuts.values()),patterns=list(seq.values()))
    response = json.loads(subprocess.check_output(['node',SCRIPT],input=json.dumps(packet),text=True))
    assert response['measured']==[t['measured'] for t in commands]
    variants = dict(zip(cuts,response['variants'],strict=True))
    tape = response['steps']
    records = []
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
                result = dict(seed=r['seed'],level=level,g=g,reference=measure(r['contacts']),choices={})
                for i,t in enumerate(r['trace']):
                    if start+i==cuts.get(r['seed']):
                        result.update(at=t['i'],lead_ms=1000*(r['contacts'][1]['time']-t['i']/30))
                        assert len(w.hits)<=1 and t['obs']['allowed']
                        for name,steps in zip(seq,variants[r['seed']],strict=True):
                            b = fork(w)
                            for l,m in enumerate(steps):
                                b.advance(t['i']+l,m)
                                if b.end or len(b.hits)>=3:
                                    break
                            result['choices'][name] = measure(b.hits)
                    w.advance(t['i'],tape[start+i])
                assert w.hits==r['contacts'] and w.end==r['end']
                previous = w
                records.append(result)
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return records,process_time()-begin+usage.ru_utime+usage.ru_stime


def grade(rows):
    def summarize(sub):
        live = [v for v in sub if v['choices']]
        d = dict(n=len(sub),live=len(live),reference=sum(v['reference']['active'] for v in live),
                 lead=median(v['lead_ms'] for v in live),pulse={})
        for k in ('any',*patterns()):
            variants = [v['choices'].values() if k=='any' else [v['choices'][k]] for v in live]
            d['pulse'][k] = dict(active=sum(any(t['active'] for t in opts) for opts in variants),
                                third=sum(any(t['third'] for t in opts) for opts in variants),
                                kept=sum(any(t['active'] and t['third'] for t in opts) for opts in variants))
        return d
    return dict(all=summarize(rows),levels=[summarize([r for r in rows if r['level']==v])
                                            for v in (.45,.53,.61,.69)])


def main():
    begin = process_time()
    old_result = run.ROOT/'results.json'
    files = {Path(__file__),SCRIPT,ROOT/'PROTOCOL.md',old_result,Path(score.__file__),
             *map(Path,json.loads(old_result.read_text())['pins'])}
    with ProcessPoolExecutor(4) as pool:
        groups,cpu = zip(*pool.map(probe,range(4)))
    rows = sum(groups,[])
    result = dict(grade(rows),rows=rows,patterns=patterns(),cpu=sum(cpu)+process_time()-begin,
                  pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])
    for d in [result['all'],*result['levels']]:
        print(d['live'],d['reference'],d['lead'],d['pulse']['any'],
              [(k,v['active'],v['kept']) for k,v in d['pulse'].items() if v['active']])


if __name__=='__main__':
    main()
