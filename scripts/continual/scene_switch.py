"""CL811. Interleaved rooms and independently perturbed joint timing."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
from . import scene_ready as run

learner,ready,sim,study=run.learner,run.ready,run.sim,run.study
ROOT=Path('artifacts/cl811_scene_switch')
ROLES=('reset','bank','oldest','latest','first','quiet','inverse')
ROLLS=(5.,-8.,-2.,9.)
SCRIPT='scene_switch'
lookup=learner.recall


def cases(g):
    for j in range(8):
        k=next(study.cases(g))[0]
        key=dict(k,seed=81101+g*8+j,sign=(-1,0,1)[(g+2*j)%3])
        room=100+g*2+j%2
        camera=(g+(0,1,2,3,0,3,2,1)[j])%4
        tilt=(-2.,0.,2.)[((0,1,2,0,1,2,0,1)[j]+g)%3]
        level=(.69,.78,.84)[(2*g+j)%3]
        pattern=(-1,1)[(g+j//2)%2]
        yield key,level,tilt,j,camera,room,pattern
        if j==3:
            yield dict(key,seed=81133+g),None,tilt,None,camera,room,pattern


def recall(memory,current,angles):
    predictions,best=lookup(memory,current,angles)
    oldest=None
    if best:
        for item in memory:
            oldest=lookup([item],current,angles)[0]['bank']
            if oldest is not None:
                break
    predictions.update(oldest=oldest,quiet=predictions['bank'],inverse=predictions['bank'])
    return predictions,best


def simulation(engine,role,pattern):
    timing=0 if role=='quiet' else -pattern if role=='inverse' else pattern
    def execute(header,obs):
        return engine(dict(header,pattern=timing) if header is not None else None,obs)
    return execute,timing


def path(g):
    return ROOT/f'stream-{g}.json.gz'


def generate(g):
    import cv2
    cv2.setNumThreads(1)
    t=process_time()
    model=sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    memory={k:[] for k in ROLES}
    rows=[]
    with patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(SCRIPT) as engine:
        for key,level,angle,j,camera,room,pattern in cases(g):
            with study.view(camera,room,ROLLS):
                angles,current=learner.observe(key,angle,level)
                cache={}
                trials=[]
                for role in ROLES:
                    mem=memory[role]
                    predictions,best=recall(mem,current,angles)
                    estimate=predictions[role]
                    execute,timing=simulation(engine,role,pattern)
                    prefix=ready.start(execute,key,estimate)
                    choice=(timing,tuple(prefix['origin']))
                    if choice not in cache:
                        with ready.prepared(angle,level,prefix):
                            r=sim.motor.offer(key,role,model,lambda header,obs:execute(None,obs))
                        cache[choice]=len(trials)
                        trials.append(dict(r,prefix=prefix,angle=angle,level=level,offer=j,angles=angles))
                    i=cache[choice]
                    assert prefix==trials[i]['prefix']
                    after=learner.learn(mem,current,trials[i]['trace'])
                    rows.append(dict(role=role,estimate=estimate,best=best,before_hash=learner.digest(mem),
                                     after_hash=learner.digest(after),trial=i))
                    memory[role]=json.loads(json.dumps(after,allow_nan=False))
            print(g,j,key['seed'],len(trials),flush=True)
            rows.append(trials)
    sim.play.save(path(g),rows)
    return process_time()-t


if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        print('CPU',sum(pool.map(generate,range(4))))
