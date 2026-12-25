"""CL1114. Change only the starting reference on each simulated drop."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import gzip
import json
import subprocess
import resource
from time import process_time
import numpy as np
from . import joint_rhythm as study
from .joint_rhythm import desk,base,digest

ROOT = Path('artifacts/cl1114_desk_stance')
SCRIPT = Path(__file__).with_suffix('.cjs')
ROLES = ('aligned','neutral')


def call(packet):
    return json.loads(subprocess.check_output(['node',SCRIPT],input=json.dumps(packet,default=lambda x:x.item(),allow_nan=False),text=True))


def histories(g):
    # Replay the untouched player continuously through previous episodes.
    play = base.play
    rows = [r for r in base.sim.play.read(base.trial.path(g)) if r['role']=='early' and r['level'] is not None]
    commands,entries = [],[]
    for r in rows:
        commands.extend(r['warm']+r['idle'])
        start = len(commands)
        commands.extend(r['prefix']['prep'])
        i = next((i for i,t in enumerate(r['trace']) if t['readout']),None)
        if i is not None:
            entries.append(dict(start=start,cut=len(commands)+i,origin=r['prefix']['origin']))
        commands.extend(r['trace'])
    packet = dict(commands=[r['issued'] for r in commands],sign=rows[0]['sign'],alternate=play.job.run.alternate(g))
    orig = json.loads(subprocess.check_output(['node',base.space.SCRIPT],
        input=json.dumps(dict(packet,cuts=[],patterns=[])),text=True))
    assert orig['measured']==[t['measured'] for t in commands]
    prefix = {k:call(dict(packet,rows=[dict(r,origin=r['origin'] if k=='aligned' else [0]*5)
                                     for r in entries])) for k in ROLES}
    plans,worlds = ({k:[] for k in ROLES} for _ in range(2))
    previous = None
    at = 0
    with patch.object(base.sim.play.desk.optics,'Flex',lambda *_:base.old.Response(base.old.TOOLS[g])):
        for r,item in zip(rows,list(base.run.offers(g))[:8],strict=True):
            (key,level,angle,j),place,wrist,offset = item
            assert (r['seed'],r['level'],r['angle'])==(key['seed'],level,angle)
            with play.view(g,key,place,wrist,offset),play.previous.ready.panel.mount(angle,level):
                rig,_ = base.sim.motor.prior.rig_for(key['mode'],key['flex'])
                world = base.sim.play.desk.World(rig,key['seed'],'drop')
                world.kind = 'empty'
                length = len(r['warm'])+10
                if previous is None:
                    world.times[0] = (-45-length)/30.
                else:
                    play.transfer(previous,world,-55/30)
                for i in range(length):
                    world.advance(i-length-45,orig['steps'][at+i])
                at += length
                t = next((t for t in r['trace'] if t['readout']),None)
                if t is not None:
                    n = len(plans['aligned'])
                    entry = entries[n]
                    assert entry['start']==at
                    for name in ROLES:
                        series = prefix[name][n]
                        prep = [x[0] for x in series]
                        if name=='aligned':
                            assert prep==packet['commands'][at:entry['cut']]
                        start = base.space.fork(world)
                        for i,(_,steps) in enumerate(series[:30],-45):
                            start.advance(i,steps)
                        b = base.sim.play.desk.World(rig,key['seed'],'drop')
                        play.transfer(start,b,-.5)
                        for i,(_,steps) in enumerate(series[30:],-15):
                            b.advance(i,steps)
                        data = base.pack(b,r,t,entry['cut'])
                        data['z'] = float(data['z'])
                        data.update(start=at,origin=prep[-1],prep=prep)
                        plans[name].append(data)
                        worlds[name].append(b)
                for i in range(30):
                    world.advance(i-45,orig['steps'][at+i])
                at += 30
                previous = base.sim.play.desk.World(rig,key['seed'],'drop')
                play.transfer(world,previous,-.5)
                for t in r['trace']:
                    previous.advance(t['i'],orig['steps'][at])
                    at += 1
                assert previous.hits==r['contacts'] and previous.end==r['end']
    return packet,plans,worlds


def probe(g):
    start = process_time()
    old = json.loads(gzip.decompress((study.ROOT/f'case-{g}.json.gz').read_bytes()))
    policy = old['training']['individual']
    chosen = policy['chosen']
    rows = [dict(seed=r['seed'],offer=j,g=g) for j,r in enumerate(old['rows'])]
    live = [r for r,b in zip(rows,old['rows']) if 'at' in b]
    with desk.setup(g):
        packet,plans,worlds = histories(g)
        for name in ROLES:
            results = call(dict(packet,patterns=policy['patterns'],chosen=chosen,rows=plans[name]))
            for r,w,z,p in zip(live,worlds[name],results,plans[name],strict=True):
                assert p['seed']==r['seed']
                hits = z['results']
                verified = {}
                for k,tape in z['verified'].items():
                    b = base.space.fork(w)
                    for i,steps in enumerate(tape):
                        b.advance(p['at']+i,steps)
                        if b.end or len(b.hits)>=5:
                            break
                    actual = base.values(b.hits)[:4]
                    np.testing.assert_allclose(actual,hits[int(k)][:4],atol=1.e-8,rtol=0.)
                    verified[k] = actual
                choices = np.array(list(map(base.events,hits)))
                assert choices.any(0).tolist()==np.any([base.events(h) for h in verified.values()],axis=0).tolist()
                r[name] = dict(selected=hits[chosen],counts=choices.sum(0).tolist(),verified=verified,
                               origin=p['origin'],at=p['at'])
                if name=='aligned':
                    prev = old['rows'][r['offer']]['individual']
                    assert r[name]['counts']==prev['counts']
                    np.testing.assert_allclose(hits[chosen],prev['selected'],atol=1.e-8,rtol=0.)
    used = resource.getrusage(resource.RUSAGE_CHILDREN)
    return rows,process_time()-start+used.ru_utime+used.ru_stime


def summary(rows):
    live = [r for r in rows if 'aligned' in r]
    d = dict(n=len(rows),starts=len(live))
    for k in ROLES:
        d[k] = dict(available=np.sum([np.array(r[k]['counts'])>0 for r in live],axis=0).tolist(),
                    actual=np.sum([base.events(r[k]['selected']) for r in live],axis=0).tolist())
    for a,b in (('aligned','neutral'),('neutral','aligned')):
        d[b]['new'] = [r['seed'] for r in live if r[b]['counts'][1] and not r[a]['counts'][1]]
    return d


def main():
    start = process_time()
    path = study.ROOT/'results.json'
    files = {Path(__file__),SCRIPT,ROOT/'PROTOCOL.md',path,SCRIPT.with_name('return_motion.cjs')}
    files.update(map(Path,json.loads(path.read_text())['pins']))
    with ProcessPoolExecutor(4) as pool:
        groups,cpu = zip(*pool.map(probe,range(4)))
    rows = sum(groups,[])
    stats = dict(all=summary(rows),panels=list(map(summary,groups)),later=summary([r for r in rows if r['offer']>=4]))
    result = dict(stats=stats,rows=rows,cpu=sum(cpu)+process_time()-start,
                  pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(stats,result['cpu'])


if __name__=='__main__':
    main()
