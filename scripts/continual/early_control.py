"""CL1264. Diagnose the timing of small command edits under actual simulation dynamics."""
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import resource
import subprocess
from time import process_time
from unittest.mock import patch

import numpy as np
from . import drop_start as run, blade_sessions as blades, edge_track
from .stroke_space import fork
from .ready_span import advance

ROOT = Path('artifacts/cl1264_early_control')
SCRIPT = Path(__file__).with_suffix('.cjs')
STEP = 360/4096
DIRECTIONS = list(product([-1,1],repeat=3))
ENVELOPE = [2,4,6,6,4,2]
play = run.play
sim = play.sim


def active(h):
    return h['speed']>.05 and h['rise']>=.045


def length(hits):
    return next((j for j,h in enumerate(hits[1:]) if not active(h)),len(hits)-1)


def edit(u,origin,cut,direction,stop):
    offset = np.zeros(3,dtype=int)
    delta = np.asarray(direction)
    out = u[cut:].copy()
    old = u[cut-1,1:4]
    for j,row in enumerate(out):
        x = row[1:4].copy()
        goal = delta*(ENVELOPE[j] if j<len(ENVELOPE) else 0)
        lo = np.maximum(np.maximum(old-8,-34),origin[1:4]-34)
        hi = np.minimum(np.minimum(old+8,34),origin[1:4]+34)
        # Do not move an expiry or alter its issued position.
        if stop<len(u):
            distance = max(stop-cut-j,0)
            endpoint = u[max(stop,cut+j),1:4]
            lo = np.maximum(lo,endpoint-8*distance)
            hi = np.minimum(hi,endpoint+8*distance)
        assert np.all(lo<=hi)
        row[1:4] = np.clip(x+np.clip(goal,offset-2,offset+2),lo,hi)
        offset = row[1:4]-x
        old = row[1:4]
    return (out*STEP).tolist()


def design(r,record):
    hits = r['contacts']
    n = length(hits)
    fail = n+1
    track = edge_track.Track(r['delay_ms']*.001)
    eyes = [track.observe(t['obs']).get('track') for t in r['trace']]
    start = next((j for j,t in enumerate(r['trace']) if t['started']),None)
    assert record['seed']==r['seed'] and hits
    edge = record['recovery']['blade']['edge']
    issue = 'denied' if start is None else 'weak' if fail<len(hits) else 'edge'
    lost = hits[fail]['time'] if fail<len(hits) else edge['t']
    prior = hits[n]['time']
    info = dict(seed=r['seed'],n=n,issue=issue,prior=prior,lost=lost,ended=r['end'],cuts=[])
    cmds = [t['issued'] for t in r['trace']]
    origin = r['prefix']['origin']
    packet = dict(commands=cmds,origin=origin,edits=[],
                  before=[t['issued'] for t in r['warm']+r['idle']+r['prefix']['prep']])
    if start is None:
        return info,packet
    u = np.rint(np.array(cmds)/STEP).astype(int)
    base = np.rint(np.array(origin)/STEP).astype(int)
    np.testing.assert_array_equal(u*STEP,cmds)
    stop = next((j for j,t in enumerate(r['trace']) if t['stopped']),len(u))
    labels = {start:['start']}
    for name,when in [('prior',prior),('lost',lost)]:
        for lead in (2,4,6,8):
            cut = 15+round(when*30)-lead
            if cut>=start and not r['trace'][cut]['stopped']:
                labels.setdefault(cut,[]).append(name+str(lead))
    for cut,tags in sorted(labels.items()):
        t = r['trace'][cut]
        assert t['started'] and t['obs']['allowed']
        h = t['readout']['h'] if t['readout'] else None
        info['cuts'].append(dict(cut=cut,tags=tags,h=h,y=eyes[cut],observed=t['effect']['n'],
                                 lead=30*lost-t['i'],before=30*prior-t['i']))
        packet['edits'].append(dict(cut=cut,options=[edit(u,base,cut,d,stop) for d in DIRECTIONS]))
    return info,packet


def evaluate(w,at,tape,n):
    b = fork(w)
    for j,steps in enumerate(tape):
        b.advance(at+j,steps)
        if b.end or len(b.hits)>=n+3 or (len(b.hits)>n+1 and b.hits[n+1]['rise']>=.045):
            break
    assert at+len(tape)==60
    last = b.hits[n+1] if len(b.hits)>n+1 else None
    return dict(retained=length(b.hits)>=n,touch=last is not None,win=length(b.hits)>n,
                speed=last['speed'] if last else None,rise=last['rise'] if last else None,
                radius=last['radius'] if last else None,edge=b.end=='edge')


def build(g,rows,records):
    batch = [design(r,rec) for r,rec in zip(rows,records,strict=True)]
    msg = dict(alternate=play.job.run.alternate(g),sign=rows[0]['sign'],rows=[p for _,p in batch])
    data = json.loads(gzip.decompress(subprocess.check_output(['node',SCRIPT],input=json.dumps(msg).encode())))
    previous = None
    with run.setup(g),patch.object(sim.play.desk.optics,'Flex',lambda *_:blades.Response('abcd'[g])):
        for r,(info,_),item,payload in zip(rows,batch,list(run.offers(g))[:8],data,strict=True):
            (key,level,angle,j),place,wrist,offset = item
            tape = payload['tape']
            full = r['warm']+r['idle']+r['prefix']['prep']+r['trace']
            assert [v['measured'] for v in tape]==[v['measured'] for v in full]
            with play.view(g,key,place,wrist,offset),play.previous.ready.panel.mount(angle,level):
                rig,_ = sim.motor.prior.rig_for(key['mode'],key['flex'])
                world = sim.play.desk.World(rig,key['seed'],'drop')
                world.kind = 'empty'
                before = len(r['warm'])+10
                if previous is None:
                    world.times[0] = (-45-before)/30
                else:
                    play.transfer(previous,world,-55/30)
                for i,t in enumerate(tape[:before],-45-before):
                    world.advance(i,t['steps'])
                advance(world,tape[before:before+30])
                for i,t in enumerate(tape[before+30:before+60],-45):
                    world.advance(i,t['steps'])
                w = sim.play.desk.World(rig,key['seed'],'drop')
                play.transfer(world,w,-.5)
                cuts = {c['cut']:(c,v) for c,v in zip(info['cuts'],payload['variants'],strict=True)}
                for i,t in enumerate(tape[before+60:]):
                    if i in cuts:
                        c,options = cuts[i]
                        c['results'] = [evaluate(w,i-15,v,info['n']) for v in options]
                    w.advance(i-15,t['steps'])
                assert w.hits==r['contacts'] and w.end==r['end'],(key,w.hits[:2],r['contacts'][:2])
                previous = w
                info['g'] = g
    return [info for info,_ in batch]


def probe(g):
    t = process_time()
    rows = [r for r in sim.play.read(run.path(g)) if r['role']=='balanced' and r['offer']<8]
    records = json.loads((run.ROOT/'results.json').read_text())['groups']['balanced'][g*8:g*8+8]
    out = build(g,rows,records)
    cpu = resource.getrusage(resource.RUSAGE_CHILDREN)
    return out,process_time()-t+cpu.ru_utime+cpu.ru_stime


def summary(rows):
    def found(c):
        return any(x['win'] for x in c['results'])
    stats = {}
    for tag in ['any','start','prior','lost','pre','post','online']+[f'{k}{j}' for k in ('prior','lost') for j in (8,6,4,2)]:
        def use(c):
            if tag=='online':
                return c['h'] is not None and 2<=c['h']<=6 and c['y'] is not None and abs(c['y'])>.03
            if tag in ('pre','post'):
                return (c['before']>0)==(tag=='pre')
            return tag=='any' or any(t.startswith(tag) for t in c['tags'])
        cuts = [[c for c in r['cuts'] if use(c)] for r in rows]
        ids = [r['seed'] for r,cs in zip(rows,cuts) if any(map(found,cs))]
        stats[tag] = dict(available=sum(map(bool,cuts)),rescued=len(ids),seeds=ids,
            touch=sum(any(x['touch'] and x['retained'] for c in cs for x in c['results']) for cs in cuts),
            coverage=sum(any(c['y'] is not None for c in cs) for cs in cuts),
            readout=sum(any(c['h'] is not None for c in cs) for cs in cuts),
            directions=[sum(any(c['results'][i]['win'] for c in cs) for cs in cuts) for i in range(8)])
    return dict(n=len(rows),cuts=sum(len(r['cuts']) for r in rows),stats=stats)


def main():
    start = process_time()
    with ProcessPoolExecutor(4) as pool:
        groups,cpu = zip(*pool.map(probe,range(4)),strict=True)
    rows = sum(groups,[])
    sets = dict(all=rows,**{k:[r for r in rows if r['issue']==k] for k in ('denied','weak','edge')})
    sets.update({str(g):group for g,group in enumerate(groups)})
    source = run.ROOT/'results.json'
    files = {Path(__file__),SCRIPT,ROOT/'PROTOCOL.md',source,Path(edge_track.__file__),
             Path(__file__).with_name('stroke_space.py'),*map(Path,json.loads(source.read_text())['pins'])}
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
    out = dict(rows=rows,statistics={k:summary(v) for k,v in sets.items()},directions=DIRECTIONS,
               cpu=sum(cpu)+process_time()-start,pins=pins)
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False)+'\n')
    print(out['cpu'],[(k,v['n'],v['stats']['any']['rescued']) for k,v in out['statistics'].items()])


if __name__=='__main__':
    main()
