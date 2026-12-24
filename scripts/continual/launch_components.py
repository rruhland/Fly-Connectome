"""CL786. World-only substitution under the original CL783 teacher inputs."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

from . import opening_information as info

ROOT=Path('artifacts/cl786_launch_components')
ROLES=('horizontal','vertical','velocity','response_velocity')
sim,teacher=info.sim,info.teacher


def law(role,donor):
    assert role in ROLES
    axes={'horizontal':(0,1),'vertical':(2,)}.get(role,(0,1,2))
    class Substitute(sim.law('low')):
        def move(self,dt,gravity,previous,current,t):
            k=len(self.hits)
            super().move(dt,gravity,previous,current,t)
            if k==1 and len(self.hits)==2:
                for i in axes:
                    self.velocity[i]=donor[i]
                self.hits[1]['outgoing']=self.velocity.tolist()
    return Substitute


def cases(i):
    path=info.ROOT/f'part-{i}.json.gz'
    assert sha256(path.read_bytes()).hexdigest()==json.loads((info.ROOT/'results.json').read_text())['hashes'][str(path)]
    records=sim.play.read(path)
    for src,(key,_,donor,role,plan) in zip(records,info.cases(i),strict=True):
        assert src['role']==role and src['plan']==plan and all(src[k]==v for k,v in key.items())
        if role in ('aim','response'):
            for condition in (ROLES[:3] if role=='aim' else ROLES[3:]):
                yield key,src,donor,condition


def run(i):
    import cv2
    cv2.setNumThreads(1)
    start=process_time()
    model=sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    rows=[]
    with patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(teacher.SCRIPT) as engine:
        for key,src,donor,condition in cases(i):
            with patch.object(sim.play.desk,'World',law(condition,donor['contacts'][1]['outgoing'])):
                r=sim.motor.offer(key,src['role'],model,teacher.exchange(engine,src['plan']))
                rows.append(dict(r,condition=condition))
                print(r['seed'],r['flex'],condition,len(r['contacts']),flush=True)
    sim.play.save(ROOT/f'part-{i}.json.gz',rows)
    print('Python CPU',process_time()-start)


if __name__=='__main__':
    run(int(sys.argv[1]))
