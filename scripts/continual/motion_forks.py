"""CL723. Bounded matched action forks. Only the evaluator sees physical contacts."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import desk_memory as previous, exposure_play as play, exposure_score as score

ROOT = Path('artifacts/cl723_motion_forks')
LEADS = (4,2,0,-2,-4)


def choose(trace, lead):
    deadline = None
    for j,t in enumerate(trace):
        if t['effect']['n']==1:
            deadline = t['estimate']
        if t['started'] and not t['stopped'] and deadline is not None and 30*deadline-j<=lead:
            return j
    return None


def fork(step,row,index=None,delta=0):
    trace = row['trace']
    targets = [t['issued'] for t in trace]
    stop = next((j for j,t in enumerate(trace) if t['stopped']),len(trace))
    assert index is None or (index<stop and trace[index]['started'])
    changed = row['mode']=='moved'
    rig,_ = play.rig_for(row['mode'],True)
    world = play.desk.World(rig,row['seed'],'drop')
    world.flex.omega *= 1.27 if changed else 1.
    response = step(None,dict(swap=changed,targets=targets,index=index,delta=delta,stop=stop))
    reads, heights, angles, edits = [],[],[],[]
    for j,(t,p) in enumerate(zip(trace,response,strict=True)):
        assert t['i']==j-15
        if p['u']!=t['issued']:
            assert index is not None and j>=index
            edits.append([j,p['u']])
        if index is None or j<=index:
            assert p['actual']==t['measured']
        reads.append(p['read'])
        heights.append(rig.face(world.frames[-1])[2])
        angles.append(p['actual'])
        world.advance(t['i'],p['steps'])
    if not edits:
        assert world.hits==row['contacts'] and world.end==row['end']
    if index is not None:
        # Only compare physical events already completed by the write. Rise is
        # an outcome of the subsequent flight and may still change.
        def early(hits):
            return [{k:v for k,v in h.items() if k!='rise'} for h in hits if h['time']<=(index-15)/30.]
        assert early(world.hits)==early(row['contacts'])
    clock = np.arange(len(trace))/30
    motion = play.desk.quality.score(clock,angles,play.desk.quality.AXES)['arm']
    normal = [world.sample(h['time']).rotation[:,2].tolist() for h in world.hits]
    breakdown = []
    for h in world.hits:
        k = world.times.index(h['time'])
        a,b = world.frames[k-1:k+1]
        n = b.rotation[:,2]
        dt = world.times[k]-world.times[k-1]
        base = ((b.base-a.base)@n)/dt
        bending = rig.blade_gain*(b.flex-a.flex*(a.rotation[:,2]@n))/dt
        breakdown.append(dict(base=base,flex=bending,angular=h['speed']-base-bending))
    return dict(edits=edits,index=index,delta=delta,hits=world.hits,end=world.end,breakdown=breakdown,
                active=[bool(score.active(h)) for h in world.hits],motion=motion,
                encoder=reads,face=heights,normal=normal)


def run(index):
    start = process_time()
    rows = [r for r in play.read(previous.ROOT/f'case-{index}.json.gz') if r['role']=='reset']
    data = []
    with play.engine('motion_forks') as step:
        for r in rows:
            result = {'base':fork(step,r)}
            for lead in LEADS:
                j = choose(r['trace'],lead)
                for sign, name in ((1,'lift'),(-1,'lower')):
                    result[name+str(lead)] = fork(step,r,j,sign*4) if j is not None else None
            data.append(dict(seed=r['seed'],mode=r['mode'],results=result))
    play.save(ROOT/f'case-{index}.json.gz',data)
    print(index,process_time()-start)


if __name__=='__main__':
    run(int(sys.argv[1]))
