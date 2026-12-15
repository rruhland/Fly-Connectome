"""CL195. A single action on one launch and unchanging probes on another roster."""
from pathlib import Path
from time import process_time
import numpy as np
from . import visual_trial as sim
from .visual_trial import old,TWIST,MODES,agent,MOVES,PANELS,digest,_read,_write

ROOT = Path('artifacts/cl195_isolated_writes')
DATA = ROOT/'pairs.npz'
ROLES = ('full','frozen','binary','inverted','calibrated','none')
TESTS = ('opposite','same','positive_small','negative_small','neutral')


def first(launch,ids):
    return ids[np.r_[True,np.diff(launch[ids])!=0]]


def learn(models,images,ids,slot,goal,read):
    base = np.full((len(models[0]),7),1./7)
    selections,signals,updates = [],[],[]
    for i in ids:
        p,q = models[0][:,i],models[1][:,i]
        z = images[slot,i]
        a = agent.decide('full',base,p,q,z,goal)
        cmd = MOVES[a]+3
        paid,target = read(i,slot,cmd,goal)
        after = [agent.update(mode,base,p,q,sign*z,goal,a,paid,target)
                 for mode,sign in [('full',1),('binary',1),('full',-1)]]
        updates.append([after[0],base,after[1],after[2]])
        selections.append(cmd)
        signals.append(np.stack([paid,target],axis=-1))
    return np.stack(selections),np.stack(signals),np.stack(updates)


def probe(models,images,calib,ids,slot,goal,posterior):
    # Dimensions of the output are source, role, practice schedule, test arrival.
    result = []
    for i in ids:
        p,q = models[0][:,i],models[1][:,i]
        z = images[slot,i]
        values = 1.5*p+.5*goal*q
        effective = values[:,:,agent.corrections(z)]
        chosen = np.einsum('naj,srnj->srna',effective,posterior).argmax(-1)
        controls = np.stack([agent.decide(m,None,p,q,z,goal,calib[slot,i])
                             for m in ('calibrated','none')])
        a = np.concatenate([chosen,np.broadcast_to(controls,(len(posterior),*controls.shape))],axis=1)
        result.append(MOVES[a]+3)
    return np.stack(result,axis=-1).astype(np.int8)


def scenario():
    for twist in (3,-3):
        def slot(x):
            return list(TWIST).index(x)
        tests = np.array([slot(k) for k in (-twist,twist,1,-1,0)])
        for goal in (-1,1):
            yield slot(twist),goal,tests


def run():
    start = process_time()
    d,images,calib,models,files = sim.inputs()
    files.remove(sim.ROOT/'PROTOCOL.md')
    files.update([Path(__file__),ROOT/'PROTOCOL.md',sim.DATA,sim.ROOT/'checks.json'])
    assert all(digest(f)==v for f,v in _read(sim.ROOT/'checks.json')['pins'].items())
    with np.load(sim.DATA) as f:
        np.testing.assert_array_equal(images,f['images'])
    init = process_time()-start
    output = {}
    def read(i,s,action,goal):
        y = d['sides'][s,i,0,action]
        return y!=0,y==goal
    for name,rows in PANELS.items():
        src = first(d['launch'],rows)
        dest = first(d['launch'],next(x for k,x in PANELS.items() if k!=name))
        assert len(src)==len(dest)==23 and set(d['launch'][src]).isdisjoint(d['launch'][dest])
        cols = []
        for slot,g,tests in scenario():
            a,y,b = learn(models,images,src,slot,g,read)
            u = np.array([[probe(models,images,calib,dest,s,goal,b) for goal in (g,-g)] for s in tests])
            cols.append((a,y,u))
        for key,values in zip(('actions','signals','probes'),zip(*cols),strict=True):
            output[name+'_'+key] = np.array(values,dtype=np.int8)
    np.savez_compressed(DATA,**output)
    files.add(DATA)
    _write(ROOT/'checks.json',dict(cpu=process_time()-start,init=init,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run()
