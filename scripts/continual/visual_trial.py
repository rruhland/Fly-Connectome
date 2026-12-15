"""CL194. Match simulated wrist views and public goals on identical archived cuts."""
from pathlib import Path
from time import process_time
import numpy as np
from . import visual_mapping as agent,hidden_grip as old,roll_scale_score as vision
from .visual_mapping import MODES,MOVES
from .hidden_grip import TWIST,PANELS,digest,_read,_write

ROOT = Path('artifacts/cl194_visual_mapping')
DATA = ROOT/'actions.npz'


def passive(files):
    p = vision.rel.p
    x,y = [],[]
    for i in range(3):
        a,b = p.v.ROOT/f'images-{i}.npz',p.ROOT/f'views-{i}.npz'
        files.update((a,b))
        with np.load(a) as f,np.load(b) as g:
            for group,masks in ((x,f['masks'][61:148,0]),(y,g['masks'])):
                group.extend(p.describe(m) for m in np.unpackbits(masks,axis=-1))
    x,y = np.stack(x),np.stack(y)
    assert x.shape==y.shape==(261,8) and np.isfinite([x,y]).all()
    return agent.fit(x,y)


def inputs():
    d,calibrated,models,files = old.inputs()
    assert np.array_equal(old.MOVES,MOVES)
    files.update([Path(__file__),ROOT/'PROTOCOL.md'])
    files.update(Path(m.__file__) for m in (agent,old,vision,vision.rel,vision.rel.p))
    for i in range(5):
        files.update([vision.ROOT/f'trials-{i}.npz',vision.ROOT/f'trials-{i}.json',old.src.ROOT/f'trial-{i}.npz'])
    masks,win,stable,valid,launch,_ = vision.load()
    np.testing.assert_array_equal(launch,d['launch'])
    np.testing.assert_array_equal(valid,d['valid'])
    assert valid.all()
    np.testing.assert_array_equal(win,d['sides'][:,:,0]!=0)
    np.testing.assert_array_equal(stable,(d['sides']!=0).all(2))
    axis = passive(files)
    images = agent.read(axis,vision.features(masks))
    return d,images,calibrated,models[0],files


def schedules(launch):
    for initial in (3,-3):
        for goal in (-1,1):
            for flip in (False,True):
                block,goals,slots = old.schedule(launch,initial,goal,flip)
                probes = np.array([list(TWIST).index(v) for v in (-initial,1,-1,0)])
                yield block,goals,slots,probes


def simulate(mode,models,image,calibrated,ids,schedule,boundary,read,flip):
    block,goals,slots,probes = schedule
    prob = np.full((len(models[0]),7),1./7)
    before = prob.copy()
    choices,skip = [],[]
    def choose(i,slot,g,p):
        view = calibrated[slot,i] if mode=='calibrated' else None
        return agent.decide(mode,p,models[0][:,i],models[1][:,i],image[slot,i],g,view)
    for t,(i,slot,g) in enumerate(zip(ids,slots,goals,strict=True)):
        if mode=='reset' and t and block[t]!=block[t-1]:
            prob = np.full_like(prob,1./7)
        a = choose(i,slot,g,prob)
        choices.append(MOVES[a]+3)
        skip.append(MOVES[choose(i,slot,g,before)]+3 if boundary[t] and mode=='full' else choices[-1])
        paid,target = read(i,slot,choices[-1],g)
        before = prob
        z = image[slot,i]*flip[t] if mode=='random' else image[slot,i]
        prob = agent.update(mode,prob,models[0][:,i],models[1][:,i],z,g,a,paid,target)
        if t==0:
            once = prob
        if block[t]==0:
            trained = prob
    rest = ids[block>0]
    g = goals[block==1][0]
    q = np.stack([[MOVES[choose(i,s,g,trained)]+3 for i in rest] for s in probes])
    next_launch = ids[np.flatnonzero(boundary)[0]]
    first = MOVES[choose(next_launch,probes[0],g,once)]+3
    return dict(action=np.stack(choices),skip=np.stack(skip),probe=q,first=first)


def run():
    start = process_time()
    d,images,calibrated,models,files = inputs()
    init = process_time()-start
    rng = np.random.default_rng(194)
    output = dict(images=images)
    for name,ids in PANELS.items():
        boundary = np.r_[False,np.diff(d['launch'][ids])!=0]
        assert boundary.sum()==22
        def read(i,s,a,g):
            y = d['sides'][s,i,0,a]
            return y!=0,y==g
        results = []
        for sch in schedules(d['launch'][ids]):
            flip = rng.choice([-1,1],size=len(ids))
            row = [simulate(mode,models,images,calibrated,ids,sch,boundary,read,flip) for mode in MODES]
            for mode,role in [('blind','carry'),('calibrated','visual'),('none','frozen')]:
                block,g,slots,_ = sch
                def check(t,a,goal):
                    return read(ids[t],slots[t],a,goal)
                expected = old.process(role,models,ids,g,check,calibrated[slots,ids] if role=='visual' else None)
                np.testing.assert_array_equal(expected,row[MODES.index(mode)]['action'].T)
            results.append(row)
        for k in results[0][0]:
            output[name+'_'+k] = np.array([[r[k] for r in row] for row in results],dtype=np.int8)
    np.savez_compressed(DATA,**output)
    files.add(DATA)
    _write(ROOT/'checks.json',dict(cpu=process_time()-start,init=init,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run()
