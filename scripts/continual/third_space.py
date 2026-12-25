"""CL1089. Test when motion to prepare another strike is still useful."""
from concurrent.futures import ProcessPoolExecutor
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
from . import early_request as trial,stroke_space as space
from .stroke_space import patterns,fork

ROOT = Path('artifacts/cl1089_third_space')
SCRIPT = Path(__file__).with_suffix('.cjs')
sim = old.sim


def measure(hits):
    def active(i):
        return len(hits)>i and bool(score.active(hits[i]))
    d = dict(second=active(1),third=len(hits)>2,pair=active(1) and active(2),fourth=len(hits)>3)
    if d['third']:
        d.update(rise=1000*hits[2]['rise'],speed=1000*hits[2]['speed'],radius=1000*hits[2]['radius'])
    return d


def cuts_for(r):
    if not measure(r['contacts'])['second']:
        return {}
    out = {}
    for i,t in enumerate(r['trace']):
        e = t['effect']
        if t['started'] and not t['stopped'] and e['n']==1:
            if e['cue']:
                out['late'] = i
                break
            if t['readout'] and t['readout']['h']<=2:
                out.setdefault('early',i)
    return out


def probe(g):
    begin = process_time()
    rows = [r for r in sim.play.read(trial.path(g)) if r['role']=='early' and r['level'] is not None]
    commands,cuts,origins,starts = [],{},[],[]
    for r in rows:
        commands.extend(r['warm']+r['idle']+r['prefix']['prep'])
        starts.append(len(commands))
        for k,i in cuts_for(r).items():
            cuts[r['seed'],k] = len(commands)+i
            origins.append(r['prefix']['origin'])
        commands.extend(r['trace'])
    seq = patterns()
    packet = dict(commands=[t['issued'] for t in commands],sign=rows[0]['sign'],
                  alternate=play.job.run.alternate(g),origins=origins,cuts=list(cuts.values()),patterns=list(seq.values()))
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
                    for k in ('early','late'):
                        key = r['seed'],k
                        if start+i!=cuts.get(key):
                            continue
                        prev = commands[start+i-1]['issued'][1:4]
                        o = r['prefix']['origin'][1:4]
                        remaining = [(x-max(0,y))*4096/360+34 for x,y in zip(prev,o)]
                        assert min(remaining)>=0 and t['obs']['allowed']
                        branch = dict(at=t['i'],headroom=remaining,alternatives={},
                                      lead_ms=1000*(r['contacts'][1]['time']-t['i']/30))
                        result['choices'][k] = branch
                        for name,steps in zip(seq,variants[key],strict=True):
                            b = fork(w)
                            for l,m in enumerate(steps):
                                b.advance(t['i']+l,m)
                                if b.end or len(b.hits)>=4:
                                    break
                            branch['alternatives'][name] = measure(b.hits)
                    w.advance(t['i'],tape[start+i])
                assert w.hits==r['contacts'] and w.end==r['end']
                previous = w
                records.append(result)
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return records,process_time()-begin+usage.ru_utime+usage.ru_stime


def grade(rows):
    out = dict(offers=len(rows),seconds=sum(r['reference']['second'] for r in rows),
               pairs=sum(r['reference']['pair'] for r in rows))
    for k in ('early','late'):
        active = [r for r in rows if k in r['choices']]
        choices = [r['choices'][k] for r in active]
        report = dict(n=len(choices),lead=median(b['lead_ms'] for b in choices),
                      remaining=median(sum(b['headroom']) for b in choices))
        for name in ('any',*patterns()):
            sets = [[v for j,v in r['choices'][k]['alternatives'].items() if name in ('any',j)] for r in active]
            def seeds(test):
                return [r['seed'] for r,v in zip(active,sets,strict=True) if any(map(test,v))]
            report[name] = dict(second=seeds(lambda v:v['second']),third=seeds(lambda v:v['second'] and v['third']),
                                pair=seeds(lambda v:v['pair']),fourth=seeds(lambda v:v['pair'] and v['fourth']))
        out[k] = report
    return out


def main():
    begin = process_time()
    old_result = trial.ROOT/'results.json'
    files = {Path(__file__),Path(space.__file__),SCRIPT,ROOT/'PROTOCOL.md',old_result,Path(score.__file__),
             *map(Path,json.loads(old_result.read_text())['pins'])}
    with ProcessPoolExecutor(4) as pool:
        groups,cpu = zip(*pool.map(probe,range(4)))
    rows = sum(groups,[])
    result = dict(grade(rows),rows=rows,patterns=patterns(),cpu=sum(cpu)+process_time()-begin,
                  pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])
    for k in ('early','late'):
        r = result[k]
        print(k,r['n'],r['lead'],r['remaining'],r['any'])
        print([(j,len(r[j]['second']),len(r[j]['pair'])) for j in patterns()])


if __name__=='__main__':
    main()
